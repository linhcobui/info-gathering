"""GPU job queue for the rate-annealing runs (docs/RATE_ANNEALING.md, docs/RATE_ANNEALING_GAUSSIAN.md).

Reads the job list from logs/rate/jobs.json on every pass (so jobs can be appended while it runs), launches each
pending job whose `needs` files exist on a GPU with enough free memory, and records every launch / exit in
logs/rate/queue_state.json (also the source of the live status page). One process per job, its log in
logs/rate/<name>.log. A job that fails is retried once with --resume. After a clean exit the run's latest.pt
(optimiser state, ~0.8 GB) is deleted; final.pt and the stage checkpoints stay.

Job: {"name": str, "cmd": [argv...], "needs": [paths], "gpus": [nvidia-smi indices allowed], "prio": int}
(lower prio first; ties in file order). GPUs are addressed in PCI order (CUDA_DEVICE_ORDER=PCI_BUS_ID).

    nohup pixi run python scripts/rate_queue.py > logs/rate/queue.log 2>&1 &
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "logs/rate/jobs.json"
STATE = ROOT / "logs/rate/queue_state.json"
NEED_MB = {0: 8000, 1: 7600}          # free memory needed to start one of our runs (peak ~6.3 GB + margin)
MAX_OURS = {0: 2, 1: 1}               # our concurrent runs per GPU (4090, 3060 Ti)


def gpus():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
                                   "--format=csv,noheader,nounits"], text=True)
    res = {}
    for line in out.strip().splitlines():
        i, tot, used = (int(v) for v in line.split(","))
        res[i] = tot - used
    return res


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


def run_dir(cmd):
    a = dict(zip(cmd, cmd[1:]))
    return ROOT / a.get("--logdir", "logdir/smt_sd3") / a["--run-name"]


def main():
    st = load_state()
    procs = {}
    for name, s in st.items():                     # a restarted queue cannot watch its old children
        if s.get("status") == "running":
            try:
                os.kill(int(s["pid"]), 0)          # still alive: leave it alone, never relaunch it
                s["status"] = "orphan"
            except (OSError, KeyError, ValueError):
                s["status"] = "lost"
    save_state(st)
    while True:
        try:
            jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
        except json.JSONDecodeError:                # caught mid-write: keep the previous list for this pass
            jobs = locals().get("jobs_prev", [])
        jobs_prev = jobs
        changed = False
        for name, p in list(procs.items()):        # reap finished jobs
            rc = p.poll()
            if rc is None:
                continue
            s = st[name]
            s.update(end=time.strftime("%F %T"), rc=rc)
            job = next((j for j in jobs if j["name"] == name), None)
            d = run_dir(job["cmd"]) if job else None
            if rc == 0 and d is not None and (d / "final.pt").exists():
                s["status"] = "done"
                if (d / "latest.pt").exists():
                    (d / "latest.pt").unlink()
            elif s.get("tries", 1) < 2:
                s["status"] = "retry"
            else:
                s["status"] = "failed"
            print(f"[{time.strftime('%T')}] {name} exit {rc} -> {s['status']}", flush=True)
            del procs[name]
            changed = True
        free = gpus()
        ours = {g: sum(1 for n in procs if st[n]["gpu"] == g) for g in free}
        for job in sorted(jobs, key=lambda j: j.get("prio", 100)):
            name = job["name"]
            s = st.get(name, {})
            if s.get("status") in ("running", "done", "failed", "hold", "orphan"):
                continue
            if not all((ROOT / n).exists() for n in job.get("needs", [])):
                continue
            for g in job.get("gpus", [0]):
                if g in free and free[g] >= NEED_MB.get(g, 8000) and ours.get(g, 0) < MAX_OURS.get(g, 1):
                    cmd = list(job["cmd"])
                    tries = s.get("tries", 0) + 1
                    if tries > 1 or s.get("status") == "lost":
                        cmd.append("--resume")
                    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g),
                               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                    log = open(ROOT / f"logs/rate/{name}.log", "a")
                    log.write(f"\n=== {time.strftime('%F %T')} launch on GPU {g} (try {tries}): {' '.join(cmd)}\n")
                    log.flush()
                    procs[name] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    st[name] = dict(status="running", gpu=g, start=time.strftime("%F %T"), tries=tries,
                                    pid=procs[name].pid, run_dir=str(run_dir(cmd).relative_to(ROOT)))
                    print(f"[{time.strftime('%T')}] launch {name} on GPU {g} (try {tries})", flush=True)
                    free[g] -= NEED_MB.get(g, 8000)
                    ours[g] = ours.get(g, 0) + 1
                    changed = True
                    time.sleep(20)                 # let it allocate before the next memory reading
                    free = gpus()
                    break
        if changed:
            save_state(st)
            if not procs and jobs and all(st.get(j["name"], {}).get("status") in ("done", "failed", "hold")
                                          for j in jobs):
                print(f"[{time.strftime('%T')}] all jobs finished (still watching {JOBS.name} for new ones)", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())

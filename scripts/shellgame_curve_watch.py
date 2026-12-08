"""Score every saved checkpoint of the shell-game DreamerV3 runs (eval v2 + fit3, K=16 majority) as it appears,
on GPU 1, and rebuild each run's eval_shellgame/learning_curve/learning_curve.csv. Runs until both runs have a
wm_step0170000.pt that is scored. Usage: CUDA_VISIBLE_DEVICES=1 pixi run python scripts/shellgame_curve_watch.py"""
import csv, json, re, subprocess, sys, time
from pathlib import Path

RUNS = [Path("logdir/world_model/dreamerv3_shellgame/2026-11-05_00-18-31_seed0"),
        Path("logdir/world_model/dreamerv3_shellgame05/2026-11-05_12-29-11_seed0")]
FINAL = 170000


def score(ckpt, out):
    for flag, name in [("--v2", "v2_k16"), ("--fit3", "fit3_k16")]:
        if (out / name / "summary.json").exists():
            continue
        cmd = [sys.executable, "scripts/eval_shellgame.py", flag, "--checkpoint", str(ckpt),
               "--out", str(out / name), "--wandb", "off"]
        subprocess.run(cmd, check=False)


def per_swap_buckets(path):
    rows = {r["bucket"]: r for r in csv.DictReader(open(path / "buckets.csv"))}
    by_n = list(csv.DictReader(open(path / "f1_by_swaps.csv")))
    return rows, by_n


def range_exact(by_n, lo, hi):
    """episode-weighted exact find over swap counts lo..hi (no CI; the 0-5 run's unseen range is 6-30)"""
    sel = [r for r in by_n if lo <= int(r["n_swaps"]) <= hi]
    n = sum(int(r["n_episodes"]) for r in sel)
    return sum(float(r["exact_find"]) * int(r["n_episodes"]) for r in sel) / n


def rebuild(run):
    lc = run / "eval_shellgame" / "learning_curve"
    out = []
    for d in sorted(lc.glob("step*")):
        v2, f3 = d / "v2_k16", d / "fit3_k16"
        if not (v2 / "buckets.csv").exists() or not (f3 / "summary.json").exists():
            continue
        rows, by_n = per_swap_buckets(v2)
        row = {"step": int(d.name[4:])}
        fit = json.load(open(f3 / "summary.json"))["by_start"][0]
        row.update(fit3=fit["exact_find"], fit3_lo=fit["exact_find_lo"], fit3_hi=fit["exact_find_hi"])
        for b in ["0-3", "4-10", "11-20", "21-30", "4-30"]:
            r = rows[b]
            row.update({b: r["exact_find"], f"{b}_lo": r["exact_find_lo"], f"{b}_hi": r["exact_find_hi"]})
        row["f1_4-30"] = rows["4-30"]["f1"]
        row["0-5"], row["6-30"] = range_exact(by_n, 0, 5), range_exact(by_n, 6, 30)
        out.append(row)
    if out:
        with open(lc / "learning_curve.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader(); w.writerows(out)


while True:
    done = True
    for run in RUNS:
        lc = run / "eval_shellgame" / "learning_curve"
        for ckpt in sorted((run / "checkpoints").glob("wm_step*.pt")):
            step = int(re.findall(r"\d+", ckpt.stem)[0])
            if step < 85000 and step % 10000 != 5000:   # before 85k: every 10k (5k, 15k, ...); after: every 5k
                continue
            out = lc / f"step{step:05d}"
            if (out / "fit3_k16" / "summary.json").exists():
                continue
            time.sleep(20)                          # let the checkpoint finish writing
            print(f"=== {time.ctime()} {run.name} step {step}", flush=True)
            score(ckpt, out)
            rebuild(run)
        if not (lc / f"step{FINAL}" / "fit3_k16" / "summary.json").exists():
            done = False
    if done:
        break
    time.sleep(120)
print("all checkpoints scored", flush=True)

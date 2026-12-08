"""Label-free read-out of an annealing run (docs/RATE_ANNEALING_PROTOCOL.md section 5): stage-end table, operating
point lambda*, heat capacity, and the hold / cooling jobs it implies.

For stage k (k = -1 is the warm phase, then 0..n-1), the stage-end validation is the line at step
stage_start + stage_steps * (k + 1). From those lines only (no labels):
    D_k      = decoder + reward                       (fit/decoder + fit/reward)
    Drev_k   = reward BCE on reveal frames            (fit/reward_reveal_bce)
    flag_k   = D_k > 1.05 * D_{-1}  or  Drev_k > 1.10 * Drev_{-1}
    lambda*  = the lambda of the last stage before the first flagged stage (None if stage 0 is already flagged)
    C_k      = (D_k - D_{k-1}) / ln 2                 ("heat capacity": distortion gained per e-fold of lambda)
Holds: lambda*, and the stages on each side of the two largest C_k jumps (5,000 steps each, from the full stage
checkpoint, decoder frozen, no uniformity). Cooling: from the checkpoint two stages above lambda*, lambda halved every
stage_steps for 8 stages, then 3,000 steps at 0.

    pixi run python scripts/rate_select.py --run ra_m1_det_s0 [--write-jobs]
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage_table(run):
    d = ROOT / "logdir/smt_sd3" / run
    cfg = json.loads((d / "config.json").read_text())
    a = cfg["arguments"]
    lams = cfg["schedule"]["lam_values"]
    V = {}
    for line in (d / "validation.jsonl").read_text().splitlines():
        try:
            v = json.loads(line)
        except json.JSONDecodeError:
            continue
        V[v["step"]] = v
    rows = []
    for k in range(-1, a["n_stages"]):
        s = a["stage_start"] + a["stage_steps"] * (k + 1)
        if s not in V:
            break
        v = V[s]
        g = lambda key: v.get(f"fit/{key}", float("nan"))
        rows.append(dict(stage=k, step=s, lam=0.0 if k < 0 else lams[k], D=g("decoder") + g("reward"),
                         decoder=g("decoder"), reward=g("reward"), Drev=g("reward_reveal_bce"),
                         reveal_acc=g("reward_reveal_acc"), reveal_acc_swapz=g("reward_reveal_acc_swapz"),
                         memory_gain=g("memory_gain"), z_spread=g("z_spread"), rate=g("rate"),
                         rate_det_050=g("rate_det_s0.50"), active_dims=g("active_dims"), sigma_med=g("sigma_med")))
    return cfg, rows


def select(rows, tol_d=0.05, tol_rev=0.10):
    if not rows or rows[0]["stage"] != -1:
        return None, None
    D0, R0 = rows[0]["D"], rows[0]["Drev"]
    first_flag = None
    for r in rows[1:]:
        r["dD"] = r["D"] / D0 - 1
        r["dDrev"] = r["Drev"] / R0 - 1
        r["flag"] = bool(r["D"] > (1 + tol_d) * D0 or r["Drev"] > (1 + tol_rev) * R0)
        if r["flag"] and first_flag is None:
            first_flag = r["stage"]
    for prev, r in zip(rows[:-1], rows[1:]):
        r["C"] = (r["D"] - prev["D"]) / math.log(2)
    lam_star = None
    if first_flag is not None and first_flag > 0:
        lam_star = next(r for r in rows if r["stage"] == first_flag - 1)
    elif first_flag is None and len(rows) > 1:
        lam_star = rows[-1]                     # nothing flagged yet: provisional (run unfinished or never breaks)
    return lam_star, first_flag


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--write-jobs", action="store_true", help="append the holds / cooling to logs/rate/jobs.json")
    a = p.parse_args()
    cfg, rows = stage_table(a.run)
    star, first_flag = select(rows)
    print(f"{a.run}: {len(rows)} stage ends")
    print(f"{'k':>3} {'step':>6} {'lambda':>10} {'D':>9} {'dD':>7} {'Drev':>7} {'dDrev':>7} {'C':>9} {'rate':>9} "
          f"{'gain':>8} {'spread':>7} flag")
    for r in rows:
        print(f"{r['stage']:>3} {r['step']:>6} {r['lam']:>10.3e} {r['D']:>9.6f} {r.get('dD', 0):>+7.2%} "
              f"{r['Drev']:>7.4f} {r.get('dDrev', 0):>+7.2%} {r.get('C', float('nan')):>9.2e} {r['rate']:>9.3g} "
              f"{r['memory_gain']:>8.5f} {r['z_spread']:>7.4f} {'*' if r.get('flag') else ''}")
    complete = len(rows) == cfg["arguments"]["n_stages"] + 1
    out = dict(run=a.run, complete=complete, first_flag=first_flag,
               lam_star=None if star is None else dict(stage=star["stage"], lam=star["lam"], step=star["step"]),
               rows=rows)
    d = ROOT / "logdir/smt_sd3" / a.run
    (d / "rate_select.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"lambda* = {out['lam_star']}  (first flagged stage {first_flag}; run complete: {complete})")
    if not a.write_jobs:
        return
    if not complete or star is None:
        raise SystemExit("not writing jobs: the run is unfinished or no lambda* exists")
    jobs_p = ROOT / "logs/rate/jobs.json"
    jobs = json.loads(jobs_p.read_text())
    names = {j["name"] for j in jobs}
    args = cfg["arguments"]
    base = [v for v in json.loads(json.dumps(next(j for j in jobs if j["name"] == a.run)["cmd"]))]

    def strip(cmd, flags):                       # drop flags (with their values) that the new job redefines
        out, skip = [], 0
        for i, tok in enumerate(cmd):
            if skip:
                skip -= 1
                continue
            if tok in flags:
                skip = 0 if tok in ("--adapter", "--adapter-sn", "--val-shuffle") else 1
                continue
            out.append(tok)
        return out
    redefine = {"--run-name", "--init-from", "--coef-unif", "--unif-ramp", "--dec-freeze", "--steps", "--lam-mode",
                "--lam0", "--lam", "--lam-values", "--stage-start", "--stage-steps", "--n-stages", "--save-stages",
                "--validate-every"}
    core = strip(base, redefine)
    ck = lambda k: f"logdir/smt_sd3/{a.run}/stage_{k:02d}.pt"
    by_C = sorted([r for r in rows if r["stage"] >= 1 and r["C"] == r["C"]], key=lambda r: -r["C"])[:2]
    hold_stages = {star["stage"]}
    for r in by_C:
        hold_stages |= {r["stage"] - 1, r["stage"]}
    new = []
    for k in sorted(s for s in hold_stages if s >= 0):
        lam = rows[k + 1]["lam"]
        name = f"{a.run}_hold{k:02d}"
        new.append(dict(name=name, prio=3, gpus=[0], needs=[ck(k)], cmd=core + [
            "--run-name", name, "--init-from", ck(k), "--coef-unif", "0", "--dec-freeze", "0:0", "--steps", "5000",
            "--lam-mode", "fixed", "--lam", f"{lam:.6e}", "--validate-every", "1000", "--save-stages", "none"]))
    k0 = min(star["stage"] + 2, args["n_stages"] - 1)
    top = rows[k0 + 1]["lam"]
    cool = [top / 2 ** i for i in range(1, 9)] + [0.0, 0.0]
    name = f"{a.run}_cool"
    new.append(dict(name=name, prio=3, gpus=[0], needs=[ck(k0)], cmd=core + [
        "--run-name", name, "--init-from", ck(k0), "--coef-unif", "0", "--dec-freeze", "0:0", "--steps", "15000",
        "--lam-mode", "stairs", "--stage-start", "0", "--stage-steps", str(args["stage_steps"]), "--n-stages", "10",
        "--lam-values", ",".join(f"{v:.6e}" for v in cool), "--validate-every", str(args["stage_steps"]),
        "--save-stages", "teacher"]))
    added = [j for j in new if j["name"] not in names]
    tmp = jobs_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs + added, indent=1) + "\n")
    tmp.replace(jobs_p)
    print(f"appended {len(added)} jobs: {[j['name'] for j in added]}")


if __name__ == "__main__":
    main()

"""Report for GCBC v2 (docs/GCBC_MEMORY_PLAN.md): 4 memory arms x 2 training seeds, closed loop on the same 200 fresh
bars (env seeds 3e6 + 0..199), final EMA checkpoints, no checkpoint selection.

    pixi run python scripts/gcbc_v2_report.py

Scores per bar (fixed before the runs):
  inserted <= N   the bar sat in the slot's grooves (touching the slot, not the floor, within 1.5 cm of the slot middle,
                  back stop .. 6 cm out, seat height +- 1 cm, tilt < 5 deg) for 0.5 s, within N steps (20 Hz).
                  PRIMARY: N = 1500 (the longest expert demos are ~1300 steps).
  seated <= N     the env's strict success (only the slot touches the bar, middle within 1 cm, level within 3 deg).
Per arm: rate pooled over its 2 seeds (400 bar-runs) and per seed; Wilson 95 % CI on the pooled rate (approximate: the
two seeds share bars). Paired comparisons: per bar, the arm's success averaged over its seeds (0, 0.5, 1); difference
of means with a paired bootstrap 95 % CI over bars (10,000 resamples) and a sign-flip permutation p-value. Also per
seed pair: McNemar exact test. Split: |CoM| < 4.5 cm (a middle grip hangs level: little information needed) vs >= 4.5.
Mechanism (all bar-runs): lifts per bar, steps to insertion (inserted bar-runs), |first grip - CoM|, and after a
tilted (> 10 deg) lift the next grip moves towards the heavy end (towards / same within 1 cm / wrong way).
Writes outputs/gcbc/v2_report.md (+ .csv).
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

G = Path(__file__).resolve().parents[1] / "outputs/gcbc"
ARMS = [("none", "no memory (b = 0)"), ("dmt", "b: frozen DMT updater"), ("imprint", "b: IMPRINT fine-tuned updater"),
        ("keyframes", "P_key-frames (event log + key frames)"),
        ("kl11", "z: KL stage-11, residual DMT updater (ran away on long episodes)"),
        ("kl11gru", "z: KL stage-11, GRU DMT updater, 3-episode unrolls"),
        ("ctx32", "no memory, 32-frame context window (x_t-155 .. x_t, every 5th frame)"),
        ("vlmkf", "Keyframe baseline of Workspace Models (Qwen3.5-9B in the loop, 1 key frame stacked)"),
        ("priv", "true CoM (privileged)")]
import os
PFX = os.environ.get("GCBC_PREFIX", "v2")      # run-name prefix: v2 (all demos) or v2n200 (first 200 expert demos)
SEEDS = (0, 1)
NB = 200


def load(run, tag="test"):
    R = {}
    for f in glob.glob(str(G / run / f"rollout_{tag}_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["bar"]] = r
    return R


def score(r, kind, n):
    t = r.get(f"{kind}_at")
    return float(t is not None and t < n)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired(x, y):
    d = x - y; rng = np.random.default_rng(0)
    bs = rng.choice(d, (10000, len(d))).mean(1)
    perm = (rng.choice([-1, 1], (10000, len(d))) * d).mean(1)
    p = float((np.abs(perm) >= abs(d.mean()) - 1e-12).mean())
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


runs = {(m, s): load(f"{PFX}_{m}_s{s}") for m, _ in ARMS for s in SEEDS}
frozen = {(m, s): load(f"{PFX}_{m}_s{s}", "frozen") for m in ("dmt", "imprint", "keyframes", "kl11gru") for s in SEEDS}
# bars every COMPLETE run (all 200) has; runs still in progress are left out of the tables until they finish
done_runs = [R for R in runs.values() if len(R) >= NB]
bars = sorted(set.intersection(*[set(R) for R in done_runs])) if done_runs else []
com = {b: next(R[b]["com_offset_cm"] for R in runs.values() if b in R) for b in bars}
out = ["# GCBC v2: memory arms on the info-gathering task" + (" (policies trained on the first 200 expert demos)" if PFX == "v2n200" else ""), "",
       f"Bars: {len(bars)} fresh bars (env seeds 3e6 + i) that every finished run has completed; final EMA checkpoints "
       "(40k steps), 2 training seeds per arm, policy sampling seeded per bar. Missing runs are left out.", ""]
M = [json.loads(l) for l in open(G.parents[1] / "data/ogbar_v5_search_episodes.jsonl")]
ts = [m["t_seat"] for m in M if m["seated"]]
out += [f"Reference, the scripted expert on its own {len(M)} demo bars (same start distribution): seated "
        f"{100 * np.mean([m['seated'] for m in M]):.1f}% (within 1500 steps {100 * np.mean([m['seated'] and m['t_seat'] < 1500 for m in M]):.1f}%), "
        f"median {np.median(ts):.0f} steps to the seat, {np.mean([len(m['search']) for m in M]):.2f} probes per bar.", ""]
rows = []
for kind, n in (("inserted", 1500), ("inserted", 1000), ("seated", 1500)):
    out += [f"## {kind} within {n} steps" + (" (PRIMARY)" if (kind, n) == ("inserted", 1500) else ""), "",
            "| arm | pooled (2 seeds) [95% CI] | seed 0 | seed 1 | \\|c\\| < 4.5 cm | \\|c\\| >= 4.5 cm |", "|---|---|---|---|---|---|"]
    per_bar = {}
    for m, lab in ARMS:
        have = [s for s in SEEDS if runs[(m, s)] and all(b in runs[(m, s)] for b in bars)]
        if not have or not bars:
            continue
        X = np.array([[score(runs[(m, s)][b], kind, n) for b in bars] for s in have])
        per_bar[m] = X.mean(0)
        k, N = int(X.sum()), X.size; lo, hi = wilson(k, N)
        near = np.array([abs(com[b]) < 4.5 for b in bars])
        cells = [f"{100 * X[i].mean():.1f}%" for i in range(len(have))] + ["-"] * (2 - len(have))
        out.append(f"| {lab} | **{100 * k / N:.1f}%** [{100 * lo:.0f}, {100 * hi:.0f}] | {cells[0]} | {cells[1]} | "
                   f"{100 * X[:, near].mean():.0f}% (n {near.sum()}) | {100 * X[:, ~near].mean():.0f}% (n {(~near).sum()}) |")
        rows.append(dict(score=kind, n=n, arm=m, rate=k / N, ci_lo=lo, ci_hi=hi, seeds=len(have)))
    for m, s in frozen:
        R = frozen[(m, s)]
        if R and all(b in R for b in bars):
            x = np.array([score(R[b], kind, n) for b in bars])
            out.append(f"| control: {m} s{s}, " + ("empty event log" if m == "keyframes" else "b frozen at t = 0")
                       + f" | {100 * x.mean():.1f}% | | | | |")
    out += ["", "Paired differences (per bar, averaged over seeds):", "",
            "| comparison | difference | 95% CI (bootstrap over bars) | permutation p | McNemar p per seed (s0, s1) |", "|---|---|---|---|---|"]
    for A, B in (("vlmkf", "none"), ("keyframes", "vlmkf"), ("dmt", "vlmkf"), ("kl11gru", "vlmkf"), ("ctx32", "none"), ("dmt", "ctx32"), ("kl11gru", "ctx32"), ("keyframes", "ctx32"), ("kl11gru", "dmt"), ("kl11gru", "keyframes"), ("kl11gru", "none"), ("imprint", "none"), ("imprint", "dmt"), ("dmt", "none"), ("priv", "none"), ("priv", "imprint"),
                 ("keyframes", "none"), ("dmt", "keyframes")):
        if A in per_bar and B in per_bar:
            d, lo, hi, pp = paired(per_bar[A], per_bar[B])
            mc = []
            for s in SEEDS:
                if runs[(A, s)] and runs[(B, s)]:
                    x = np.array([score(runs[(A, s)][b], kind, n) for b in bars]); y = np.array([score(runs[(B, s)][b], kind, n) for b in bars])
                    n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
                    mc.append(f"{binomtest(n10, n10 + n01).pvalue:.3g} ({n10}/{n01})" if n10 + n01 else "1")
            out.append(f"| {A} - {B} | {100 * d:+.1f} pts | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {pp:.3g} | {', '.join(mc)} |")
    out.append("")

# mechanism
out += ["## Mechanism (all bar-runs of both seeds, first 1500 steps)", "",
        "| arm | lifts per bar | median steps to insertion | \\|first grip - CoM\\| (cm) | corr(first grip, CoM) | "
        "after a tilted lift, next grip: towards / same / wrong |", "|---|---|---|---|---|---|"]
for m, lab in ARMS:
    R = [r for s in SEEDS for r in runs[(m, s)].values() if r["bar"] in com]
    if not R:
        continue
    lifts = np.mean([len([l for l in r["lift_log"] if l["t"] < 1500]) for r in R])
    st = [r["inserted_at"] for r in R if r["inserted_at"] is not None and r["inserted_at"] < 1500]
    fg = [(r["lift_log"][0]["grip_s_cm"], r["com_offset_cm"]) for r in R if r["lift_log"]]
    fg = np.array(fg) if fg else np.zeros((2, 2))
    cat = {"towards": 0, "same": 0, "wrong": 0}
    for r in R:
        L = [l for l in r["lift_log"] if l["t"] < 1500]
        for i in range(len(L) - 1):
            if L[i]["max_tilt_deg"] > 10:
                sh = -np.sign(L[i]["tilt_signed_deg"]) * (L[i + 1]["grip_s_cm"] - L[i]["grip_s_cm"])
                cat["towards" if sh >= 1 else "wrong" if sh <= -1 else "same"] += 1
    out.append(f"| {lab} | {lifts:.2f} | {np.median(st) if st else '-'} | {np.abs(fg[:, 0] - fg[:, 1]).mean():.1f} | "
               f"{np.corrcoef(fg.T)[0, 1]:+.2f} | {cat['towards']} / {cat['same']} / {cat['wrong']} |")
txt = "\n".join(out); print(txt)
(G / f"{PFX}_report.md").write_text(txt + "\n")
with open(G / f"{PFX}_report.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=["score", "n", "arm", "rate", "ci_lo", "ci_hi", "seeds"]); w.writeheader(); w.writerows(rows)

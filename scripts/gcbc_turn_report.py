"""Report for the one-tone rotation test (user 2026-12-05; scripts/og_turn_chain.sh): GCBC arms trained on the v4 turn
expert (scripts/generate_ogbar_turn.py: find the CoM, turn the bar 180 deg once after the first probe, put it down
elsewhere, re-grip, insert), tested on 200 fresh bars (env seeds 3e6 + 0..199, the expert's start distribution).

    pixi run python scripts/gcbc_turn_report.py

SUCCESS (user rule): the bar is inserted (in the grooves 0.5 s, as gcbc_v2_report.py) within N steps AND at that moment
its ends are the other way round from the start (bar long axis . start axis < 0). Inserting without having turned it
is a failure. Primary N = 3000 (the rollout cap); also 2000 and 1500.
Per arm: pooled over 2 seeds (Wilson 95 % CI, approximate), per seed; paired differences per bar (success averaged over
seeds; bootstrap 95 % CI over bars, sign-flip permutation p). Split |c| < 4.5 cm vs >= 4.5.
Behaviour (all bar-runs, first N steps): lifts per bar; turns per bar (a grasp during which the bar turned >= 150 deg);
runs whose first lift is a turn (turned before any probe); inserted but not swapped; steps to success.
Writes outputs/gcbc/turn_report.md.
"""
import glob
import json
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1] / "outputs/gcbc"
ROOT = G.parents[1]
ARMS = [("none", "no memory (b = 0)"), ("dmt", "b: frozen DMT updater (world model, v4)"),
        ("keyframes", "P_key-frames (event log + key frames)"), ("priv", "true CoM (privileged, world frame)")]
SEEDS, NB = (0, 1), 200


def load(run, tag):
    R = {}
    for f in glob.glob(str(G / run / f"rollout_{tag}_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["bar"]] = r
    return R


def ok(r, n):
    return float(r["inserted_at"] is not None and r["inserted_at"] < n and bool(r.get("swapped_at_insert")))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired(d):
    rng = np.random.default_rng(0)
    bs = rng.choice(d, (10000, len(d))).mean(1); perm = (rng.choice([-1, 1], (10000, len(d))) * d).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), float((np.abs(perm) >= abs(d.mean()) - 1e-12).mean())


runs = {(m, s): load(f"t4_{m}_s{s}", "test") for m, _ in ARMS for s in SEEDS}
ctl = {(m, s): load(f"t4_{m}_s{s}", "frozen") for m in ("dmt", "keyframes") for s in SEEDS}
arms = [(m, lab) for m, lab in ARMS if all(len(runs[(m, s)]) >= NB for s in SEEDS)]
bars = list(range(NB))
M = [json.loads(l) for l in open(ROOT / "data/ogbar_v4_turn_episodes.jsonl")]
ts = np.array([m["t_seat"] for m in M if m["seated"]])
out = ["# One-tone rotation test: find the CoM, turn the bar 180 deg, insert", "",
       f"Expert ({len(M)} demos): seated {100 * np.mean([m['seated'] for m in M]):.1f}%, median {np.median(ts):.0f} steps to the "
       f"seat (95th pct {np.percentile(ts, 95):.0f}), {np.mean([len(m['search']) for m in M]):.2f} search lifts, turn mid-search in "
       f"{100 * np.mean([m['turn']['mid'] for m in M]):.0f}%. Arms complete: {', '.join(m for m, _ in arms) or 'none yet'}.", ""]
if arms:
    com = {b: runs[(arms[0][0], 0)][b]["com_offset_cm"] for b in bars}
    far = np.array([abs(com[b]) >= 4.5 for b in bars])
    for n in (3000, 2000, 1500):
        out += [f"## success within {n} steps" + (" (PRIMARY)" if n == 3000 else "") + " = inserted with the ends swapped", "",
                "| arm | pooled [95% CI] | seed 0 / seed 1 | \\|c\\| < 4.5 cm | \\|c\\| >= 4.5 cm |", "|---|---|---|---|---|"]
        PB = {}
        for m, lab in arms:
            X = np.array([[ok(runs[(m, s)][b], n) for b in bars] for s in SEEDS]); PB[m] = X.mean(0)
            lo, hi = wilson(int(X.sum()), X.size)
            out.append(f"| {lab} | **{100 * X.mean():.1f}%** [{100 * lo:.0f}, {100 * hi:.0f}] | {100 * X[0].mean():.1f} / "
                       f"{100 * X[1].mean():.1f} | {100 * X[:, ~far].mean():.0f}% (n {(~far).sum()}) | {100 * X[:, far].mean():.0f}% (n {far.sum()}) |")
        for (m, s), R in ctl.items():
            if len(R) >= NB:
                x = np.array([ok(R[b], n) for b in bars])
                out.append(f"| control: {m} s{s}, " + ("empty event log" if m == "keyframes" else "b frozen at t = 0")
                           + f" | {100 * x.mean():.1f}% | | | |")
        out += ["", "| comparison | difference [95% CI] | permutation p |", "|---|---|---|"]
        for A, B in (("dmt", "keyframes"), ("dmt", "none"), ("keyframes", "none"), ("priv", "dmt"), ("priv", "keyframes")):
            if A in PB and B in PB:
                d, lo, hi, pp = paired(PB[A] - PB[B])
                out.append(f"| {A} - {B} | {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] | {pp:.3g} |")
        out.append("")
    out += ["## Behaviour (all bar-runs of both seeds, first 3000 steps)", "",
            "| arm | lifts per bar | turns per bar | first lift is a turn | inserted, ends NOT swapped | median steps to success |",
            "|---|---|---|---|---|---|"]
    for m, lab in arms:
        R = [runs[(m, s)][b] for s in SEEDS for b in bars]
        L = [[l for l in r["lift_log"] if l["t"] < 3000] for r in R]
        turns = [sum(l.get("turn_deg", 0) >= 150 for l in x) for x in L]
        first_turn = [bool(x) and x[0].get("turn_deg", 0) >= 150 for x in L]
        ns = [r["inserted_at"] is not None and r["inserted_at"] < 3000 and not r.get("swapped_at_insert") for r in R]
        st = [r["inserted_at"] for r in R if ok(r, 3000)]
        out.append(f"| {lab} | {np.mean([len(x) for x in L]):.2f} | {np.mean(turns):.2f} | {100 * np.mean(first_turn):.0f}% | "
                   f"{100 * np.mean(ns):.0f}% | {np.median(st) if st else '-'} |")
txt = "\n".join(out); print(txt)
(G / "turn_report.md").write_text(txt + "\n")

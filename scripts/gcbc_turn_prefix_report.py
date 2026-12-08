"""Report for the scripted-prefix turn test (user 2026-12-05; scripts/og_turn_prefix_chain.sh). One-tone v4 bar; for each
of 200 test bars (env seeds 3e6 + 0..199, the expert's start distribution) the scripted expert does the first probe (grip
at the middle, lift, hold, put down) and the 180 deg spin (grip at the next bisection point, lift, turn, put down at a new
random floor spot, release) while every arm's memory records (b updates / P_key-frames writes events); then the trained
one-tone turn policy (outputs/gcbc/t4bug_<arm>_s<seed>, unchanged) acts for 2000 steps. The prefix is identical for every
arm (computed in a twin env, replayed open-loop; bar pose at the handover reproduced to < 1 mm).

    pixi run python scripts/gcbc_turn_prefix_report.py

SUCCESS: the bar is inserted (in the grooves 0.5 s, as gcbc_v2_report.py) within N steps after the handover; N = 2000
(primary), 1000, 1500. Pooled over 2 seeds (Wilson 95 % CI, approximate); paired differences per bar (success averaged
over seeds; bootstrap 95 % CI over bars, sign-flip permutation p). Split |c| < 4.5 cm vs >= 4.5.
Also: inserted with the ends still swapped (the policy did not spin it back), lifts after the handover, first grip after
the handover: distance to the CoM and whether it is on the CoM's side of the middle (sign(grip) = sign(c), |c| >= 4.5).
Writes outputs/gcbc/turn_prefix_report.md.
"""
import glob
import json
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1] / "outputs/gcbc"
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
    return float(r["inserted_at"] is not None and r["inserted_at"] - r["handover_t"] < n)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired(d):
    rng = np.random.default_rng(0)
    bs = rng.choice(d, (10000, len(d))).mean(1); perm = (rng.choice([-1, 1], (10000, len(d))) * d).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), float((np.abs(perm) >= abs(d.mean()) - 1e-12).mean())


runs = {(m, s): load(f"t4bug_{m}_s{s}", "prefix") for m, _ in ARMS for s in SEEDS}
ctl = {(m, s): load(f"t4bug_{m}_s{s}", "prefix_frozen") for m in ("dmt", "keyframes") for s in SEEDS}
arms = [(m, lab) for m, lab in ARMS if all(len(runs[(m, s)]) >= NB for s in SEEDS)]
bars = list(range(NB))
out = ["# Turn test with a scripted prefix: expert probes + spins, memory records, policy inserts", "",
       f"Arms complete: {', '.join(m for m, _ in arms) or 'none yet'} "
       f"(per run: {', '.join(f'{m} s{s} {len(R)}' for (m, s), R in runs.items())}).", ""]
if arms:
    R0 = runs[(arms[0][0], 0)]
    com = np.array([R0[b]["com_offset_cm"] for b in bars]); far = np.abs(com) >= 4.5
    pok = np.array([R0[b]["prefix_ok"] for b in bars]); err = [R0[b]["handover_bar_err_mm"] for b in bars]
    out += [f"Prefix: spin done with the ends swapped on {pok.sum()} / {NB} bars (the rest are kept and scored the same for "
            f"every arm); replay error of the bar position at the handover: median {np.median(err):.2f} mm, max {max(err):.2f} mm; "
            f"median handover step {np.median([R0[b]['handover_t'] for b in bars]):.0f}.", ""]
    for n in (2000, 1500, 1000):
        out += [f"## inserted within {n} steps after the handover" + (" (PRIMARY)" if n == 2000 else ""), "",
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
                           + f" | {100 * x.mean():.1f}% | | {100 * x[~far].mean():.0f}% | {100 * x[far].mean():.0f}% |")
        out += ["", "| comparison | difference [95% CI] | permutation p | \\|c\\| >= 4.5 only [95% CI], p |", "|---|---|---|---|"]
        for A, B in (("dmt", "keyframes"), ("dmt", "none"), ("keyframes", "none"), ("priv", "dmt"), ("priv", "keyframes")):
            if A in PB and B in PB:
                d, lo, hi, pp = paired(PB[A] - PB[B]); f = paired((PB[A] - PB[B])[far])
                out.append(f"| {A} - {B} | {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] | {pp:.3g} | "
                           f"{100 * f[0]:+.1f} [{100 * f[1]:+.1f}, {100 * f[2]:+.1f}], p {f[3]:.3g} |")
        out.append("")
    out += ["## Behaviour after the handover (all bar-runs of both seeds, 2000 steps)", "",
            "| arm | lifts | first grip: \\|grip - c\\| (cm, median) | first grip on the CoM's side (\\|c\\| >= 4.5) | "
            "inserted with ends still swapped / all inserted | median steps to insert |", "|---|---|---|---|---|---|"]
    for m, lab in arms:
        R = [runs[(m, s)][b] for s in SEEDS for b in bars]
        L = [[l for l in r["lift_log"] if l["t"] >= r["handover_t"]] for r in R]
        g1 = [(x[0]["grip_s_cm"], r["com_offset_cm"]) for x, r in zip(L, R) if x]
        side = [np.sign(g) == np.sign(c) for g, c in g1 if abs(c) >= 4.5 and abs(g) > 1.0]
        ins = [r for r in R if ok(r, 2000)]
        out.append(f"| {lab} | {np.mean([len(x) for x in L]):.2f} | {np.median([abs(g - c) for g, c in g1]):.1f} | "
                   f"{100 * np.mean(side):.0f}% (n {len(side)}) | {sum(bool(r['swapped_at_insert']) for r in ins)} / {len(ins)} | "
                   f"{np.median([r['inserted_at'] - r['handover_t'] for r in ins]) if ins else '-'} |")
    out += ["", "grip_s_cm is measured along the bar's own +x axis, as c, so 'on the CoM's side' does not depend on the spin; "
            "|grip| <= 1 cm (middle grips) are left out of that column."]
txt = "\n".join(out); print(txt)
(G / "turn_prefix_report.md").write_text(txt + "\n")

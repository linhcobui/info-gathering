"""Report for the CoM-flip test (user 2026-12-05): GCBC v2 arms x 2 seeds on the same 200 test bars and 1500-step budget
as outputs/gcbc/v2_report.md, but the two hidden end masses are swapped (c -> -c) 15 frames after the first lift's
put-down (gcbc_v2.py rollout --flip --tag flip). The memory must replace its belief, not just add to it.

    pixi run python scripts/gcbc_flip_report.py

Scores (as in gcbc_v2_report.py): inserted <= 1500 steps per bar-run; pooled over 2 seeds (Wilson 95 % CI, approximate),
paired differences per bar (success averaged over seeds; bootstrap 95 % CI over bars, sign-flip permutation p).
  - all 200 bars (a bar whose first lift goes straight into the slot is never flipped: that is part of the policy);
  - |c| >= 4.5 cm bars (the flip moves the CoM by >= 9 cm; |c| < 4.5 barely changes the task);
  - drop = flip test - normal test on the same bars and checkpoints.
Belief update (flipped bar-runs, |c| >= 4.5): lifts after the flip; after the first tilted (> 10 deg) lift after the
flip, the next grip moves towards the (new) heavy end / same (within 1 cm) / wrong way; the last grip before the end
of the run is closer to the new CoM than to the old one.
Writes outputs/gcbc/flip_report.md.
"""
import glob
import json
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1] / "outputs/gcbc"
ARMS = [("none", "no memory (b = 0)"), ("dmt", "b: frozen DMT updater"), ("imprint", "b: IMPRINT fine-tuned updater"),
        ("keyframes", "P_key-frames (event log + key frames)"), ("priv", "true CoM (privileged, given the new c)")]
SEEDS, NB, N = (0, 1), 200, 1500


def load(run, tag):
    R = {}
    for f in glob.glob(str(G / run / f"rollout_{tag}_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["bar"]] = r
    return R


def ok(r):
    return float(r["inserted_at"] is not None and r["inserted_at"] < N)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired(d):
    rng = np.random.default_rng(0)
    bs = rng.choice(d, (10000, len(d))).mean(1); perm = (rng.choice([-1, 1], (10000, len(d))) * d).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), float((np.abs(perm) >= abs(d.mean()) - 1e-12).mean())


flip = {(m, s): load(f"v2_{m}_s{s}", "flip") for m, _ in ARMS for s in SEEDS}
test = {(m, s): load(f"v2_{m}_s{s}", "test") for m, _ in ARMS for s in SEEDS}
arms = [(m, lab) for m, lab in ARMS if all(len(flip[(m, s)]) >= NB for s in SEEDS)]
bars = list(range(NB))
com = {b: flip[(arms[0][0], 0)][b]["com_offset_cm"] for b in bars} if arms else {}
far = np.array([abs(com[b]) >= 4.5 for b in bars]) if arms else np.zeros(0, bool)
out = ["# CoM-flip test: GCBC v2 arms, c -> -c after the first put-down", "",
       f"Same 200 bars (env seeds 3e6 + 0..199), same final EMA checkpoints and 1500-step budget as v2_report.md; arms "
       f"complete: {', '.join(m for m, _ in arms) or 'none yet'}. |c| >= 4.5 cm: {int(far.sum())} bars.", "",
       "## inserted within 1500 steps", "",
       "| arm | all bars, flip [95% CI] | seed 0 / seed 1 | same bars, no flip | drop [95% CI] | \\|c\\| >= 4.5: flip | "
       "\\|c\\| >= 4.5: no flip | \\|c\\| >= 4.5: bar-runs flipped |", "|---|---|---|---|---|---|---|---|"]
PB, PBF = {}, {}
for m, lab in arms:
    X = np.array([[ok(flip[(m, s)][b]) for b in bars] for s in SEEDS])
    Y = np.array([[ok(test[(m, s)][b]) for b in bars] for s in SEEDS])
    F = np.array([[flip[(m, s)][b]["flip_t"] is not None for b in bars] for s in SEEDS])
    PB[m] = X.mean(0)
    lo, hi = wilson(int(X.sum()), X.size); d, dl, dh, _ = paired(X.mean(0) - Y.mean(0))
    out.append(f"| {lab} | **{100 * X.mean():.1f}%** [{100 * lo:.0f}, {100 * hi:.0f}] | {100 * X[0].mean():.1f} / "
               f"{100 * X[1].mean():.1f} | {100 * Y.mean():.1f}% | {100 * d:+.1f} [{100 * dl:+.1f}, {100 * dh:+.1f}] | "
               f"**{100 * X[:, far].mean():.1f}%** | {100 * Y[:, far].mean():.1f}% | {100 * F[:, far].mean():.0f}% |")
out += ["", "Paired differences under the flip (per bar, averaged over seeds):", "",
        "| comparison | all bars [95% CI], p | \\|c\\| >= 4.5 cm [95% CI], p |", "|---|---|---|"]
for A, B in (("dmt", "keyframes"), ("dmt", "none"), ("keyframes", "none"), ("imprint", "dmt"), ("imprint", "keyframes"),
             ("priv", "dmt")):
    if A in PB and B in PB:
        a = paired(PB[A] - PB[B]); f = paired((PB[A] - PB[B])[far])
        out.append(f"| {A} - {B} | {100 * a[0]:+.1f} [{100 * a[1]:+.1f}, {100 * a[2]:+.1f}], p {a[3]:.3g} | "
                   f"{100 * f[0]:+.1f} [{100 * f[1]:+.1f}, {100 * f[2]:+.1f}], p {f[3]:.3g} |")
out += ["", "## Belief update after the flip (flipped bar-runs with |c| >= 4.5 cm, both seeds)", "",
        "| arm | bar-runs | lifts after the flip | after the first tilted lift post-flip, next grip: towards / same / wrong / "
        "no next lift | last grip closer to new CoM than old |", "|---|---|---|---|---|"]
for m, lab in arms:
    R = [r for s in SEEDS for r in flip[(m, s)].values() if r["flip_t"] is not None and abs(r["com_offset_cm"]) >= 4.5]
    cat = dict(towards=0, same=0, wrong=0, none=0); closer = []; nl = []
    for r in R:
        L = [l for l in r["lift_log"] if l["t"] > r["flip_t"] and l["t"] < N]
        nl.append(len(L))
        if L:
            g = L[-1]["grip_s_cm"]; closer.append(abs(g - r["com_after_cm"]) < abs(g - r["com_offset_cm"]))
        i = next((k for k, l in enumerate(L) if l["max_tilt_deg"] > 10), None)
        if i is None:
            continue
        if i + 1 >= len(L):
            cat["none"] += 1; continue
        sh = -np.sign(L[i]["tilt_signed_deg"]) * (L[i + 1]["grip_s_cm"] - L[i]["grip_s_cm"])
        cat["towards" if sh >= 1 else "wrong" if sh <= -1 else "same"] += 1
    out.append(f"| {lab} | {len(R)} | {np.mean(nl):.2f} | {cat['towards']} / {cat['same']} / {cat['wrong']} / {cat['none']} | "
               f"{100 * np.mean(closer):.0f}% (n {len(closer)}) |")
txt = "\n".join(out); print(txt)
(G / "flip_report.md").write_text(txt + "\n")

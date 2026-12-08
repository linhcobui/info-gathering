"""Insert success rate with a 600-step cap (user 2026-12-07): share of the same 200 fresh test bars inserted within 600
steps (20 Hz, 30 s), arms trained on all 2,670 expert demos, 2 seeds pooled; error bars = 95% Wilson CI over the 400
bar-runs. Also prints the paired ours - P_key-frames difference (bootstrap over bar-runs).

    pixi run python scripts/plot_gcbc_cap600.py   -> figures/gcbc_n200/insert_cap600_2670.{png,pdf}
    pixi run python scripts/plot_gcbc_cap600.py 4.5   -> ..._ends_2670: only bars whose CoM is >= 4.5 cm from the middle
(a grip at the middle of such a bar tilts it, so the CoM must be found and remembered; user 2026-12-07 "CoM at the ends")
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INK, INTERESTING, MUTED, OBVIOUS, apply  # noqa: E402

apply(11)
CAP = 600
MIN_C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
ARMS = [("none", "no memory", OBVIOUS[2]), ("keyframes", "P_key-frames", INTERESTING[3]),
        ("kl11gru", "ours\n(KL z)", HIGHLIGHT), ("priv", "true CoM\n(privileged)", OBVIOUS[1])]


def load(run):
    R = {}
    for f in glob.glob(str(ROOT / "outputs/gcbc" / run / "rollout_test_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["bar"]] = r
    assert len(R) == 200, run
    return R


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


ok = lambda r: float(r["inserted_at"] is not None and r["inserted_at"] < CAP)
D = {k: [load(f"v2_{k}_s{s}") for s in (0, 1)] for k, _, _ in ARMS}
BARS = [b for b, r in D["kl11gru"][0].items() if abs(r["com_offset_cm"]) >= MIN_C]
D = {k: [{b: R[b] for b in BARS} for R in Rs] for k, Rs in D.items()}
fig, ax = plt.subplots(figsize=(6.6, 4.6))
for i, (k, lab, col) in enumerate(ARMS):
    x = [ok(r) for R in D[k] for r in R.values()]; n = len(x); m = 100 * np.mean(x)
    lo, hi = (100 * v for v in wilson(sum(x), n))
    ax.bar(i, m, 0.62, color=col, zorder=2)
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, capsize=4, elinewidth=1.1, zorder=3)
    ax.text(i, hi + 1.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=10.5)
    print(f"{k:10s} {m:5.1f}%  [{lo:.1f}, {hi:.1f}]")
d = np.array([ok(D["kl11gru"][s][b]) - ok(D["keyframes"][s][b]) for s in (0, 1) for b in D["kl11gru"][s]])
bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
print(f"ours - P_key-frames: {100 * d.mean():+.1f} points [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS])
ax.set_ylim(0, 100); ax.set_ylabel(f"inserted within {CAP} steps (%)")
ax.set_title(f"insert success, {CAP}-step cap (2,670 demos)" + (f"\nbars with the CoM ≥ {MIN_C:g} cm from the middle "
             f"({len(BARS)} of 200)" if MIN_C else ""), loc="left", fontsize=13)
CAPTION = (f"Same {len(BARS)} fresh test bars x 2 training seeds per arm; success = bar inserted within {CAP} steps "
           f"(20 Hz, 30 s);\nerror bars = 95% Wilson CI over the {2 * len(BARS)} bar-runs. The scripted expert needs a median "
           "472 steps to seat the bar.")
if MIN_C:
    CAPTION += f"\nA bar gripped within ~4.5 cm of its CoM hangs level, so a middle grip tilts these bars: the CoM must be found and remembered."
fig.text(0.01, 0.005, CAPTION, fontsize=7.5, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.09 if MIN_C else 0.07, 1, 1))
out = ROOT / "figures/gcbc_n200"; out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"insert_cap600{'_ends' if MIN_C else ''}_2670.{ext}", dpi=200)
print(out / f"insert_cap600{'_ends' if MIN_C else ''}_2670.png")

"""Insert rate vs time budget (user 2026-12-07): share of the 200 fresh test bars inserted within T steps, T = 0 .. 1000
(the expert's median time to seat is 472). Left: arms trained on all 2,670 expert demos (95% Wilson CI bars over test
episodes, 2 seeds pooled); right: ours - P_key-frames, paired per (bar, seed), 95% bootstrap CI over bars.

    pixi run python scripts/plot_gcbc_time_budget.py
-> figures/gcbc_n200/insert_vs_budget_2670.{png,pdf}
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INK, INTERESTING, MUTED, OBVIOUS, RIVAL, apply  # noqa: E402

apply(11)
CAPS = np.arange(0, 1001, 100)            # user 2026-12-07: 0 .. 1000, 2,670 demos only, curves only


def load(run):
    R = {}
    for f in glob.glob(str(ROOT / "outputs/gcbc" / run / "rollout_test_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["bar"]] = r
    assert len(R) == 200, (run, len(R))
    return R


def ok(r, cap):
    return float(r["inserted_at"] is not None and r["inserted_at"] < cap)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def curves(ax, arms, title):
    ends = []
    for j, (lab, pfx, key, seeds, col, lw) in enumerate(arms):
        Rs = [load(f"{pfx}_{key}_s{s}") for s in seeds]
        n = 200 * len(Rs); y, lo, hi = [], [], []
        for cap in CAPS:
            k = sum(ok(r, cap) for R in Rs for r in R.values()); a, b = wilson(k, n)
            y.append(100 * k / n); lo.append(100 * a); hi.append(100 * b)
        y, lo, hi = map(np.array, (y, lo, hi)); dx = (j - (len(arms) - 1) / 2) * 7
        ax.errorbar(CAPS + dx, y, yerr=[y - lo, hi - y], color=col, lw=lw, marker="o", ms=4.5 if lw > 2 else 3.5,
                    capsize=2.5, elinewidth=0.9, label=lab + (" (1 seed)" if len(seeds) == 1 else ""), zorder=3 if lw > 2 else 2)
        ends.append([y[-1], col])
    ends.sort(key=lambda e: e[0]); pos = [e[0] for e in ends]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + 3.5)
    for (v, col), p in zip(ends, pos):
        ax.text(CAPS[-1] + 25, p, f"{v:.0f}%", color=col, va="center", fontsize=9)
    ax.set_xticks(CAPS); ax.set_xlim(-30, 1080); ax.set_ylim(0, 100)
    ax.set_xlabel("time budget: steps from the start of the episode (20 Hz)"); ax.set_ylabel("inserted within the budget (%)")
    ax.set_title(title, loc="left", fontsize=13); ax.legend(loc="lower right", fontsize=9)


A2670 = [("no memory", "v2", "none", (0, 1), OBVIOUS[2], 1.4), ("P_key-frames", "v2", "keyframes", (0, 1), INTERESTING[3], 1.6),
         ("ours (KL z)", "v2", "kl11gru", (0, 1), HIGHLIGHT, 2.6), ("true CoM (privileged)", "v2", "priv", (0, 1), OBVIOUS[1], 1.4)]
A200 = [("no memory", "v2n200", "none", (1,), OBVIOUS[2], 1.4), ("Workspace key frames (VLM, stacked)", "v2n200", "vlmkf", (0, 1), RIVAL, 1.6),
        ("ours (KL z)", "v2n200", "kl11gru", (0, 1), HIGHLIGHT, 2.6), ("true CoM (privileged)", "v2n200", "priv", (0,), OBVIOUS[1], 1.4)]
CAP_TXT = ("Same 200 fresh test bars for every arm; points = share inserted within the budget, error bars = 95% Wilson CI over "
           "test episodes (2 seeds pooled unless marked).\nThe scripted expert needs a median 472 steps to seat the bar.")
out = ROOT / "figures/gcbc_n200"; out.mkdir(parents=True, exist_ok=True)

fig, a1 = plt.subplots(figsize=(8.6, 5.4))
curves(a1, A2670, "trained on 2,670 expert demos")
fig.text(0.01, 0.005, CAP_TXT, fontsize=7.5, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(out / f"insert_vs_budget_2670.{ext}", dpi=200)

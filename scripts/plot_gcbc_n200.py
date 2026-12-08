"""Insert task (OGBar v5), policies trained on the first 200 expert demos vs all 2,670 (user 2026-12-07): columns with 95%
Wilson CIs over test bars; dashed outline = the same arm trained on 2,670 demos (what more demos buys = manipulation).
Reads outputs/gcbc/v2n200_report.csv and v2_report.csv (score inserted, n 1500).

    pixi run python scripts/plot_gcbc_n200.py   -> figures/gcbc_n200/insert_200_vs_2670.{png,pdf}
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INK, MUTED, OBVIOUS, RIVAL, apply  # noqa: E402

apply(11)


def rows(name):
    out = {}
    for r in csv.DictReader(open(ROOT / "outputs/gcbc" / name)):
        if r["score"] == "inserted" and r["n"] == "1500":
            out[r["arm"]] = (100 * float(r["rate"]), 100 * float(r["ci_lo"]), 100 * float(r["ci_hi"]), int(r["seeds"]))
    return out


small, full = rows("v2n200_report.csv"), rows("v2_report.csv")
ARMS = [("none", "no memory", OBVIOUS[2]), ("vlmkf", "Workspace key frames\n(Qwen in the loop)", RIVAL),
        ("kl11gru", "ours\n(512-d z, GRU updater)", HIGHLIGHT), ("priv", "true CoM\n(privileged)", OBVIOUS[1])]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
x = np.arange(len(ARMS)); w = 0.6
for i, (k, lab, col) in enumerate(ARMS):
    if k in full:                                                     # 2,670 demos: dashed outline behind
        r, lo, hi, _ = full[k]
        ax.bar(i, r, w, facecolor="none", edgecolor=col if col != OBVIOUS[2] else MUTED, linestyle="--", linewidth=1.3, zorder=1)
        ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=MUTED, elinewidth=0.9, capsize=3, zorder=2, alpha=0.7)
        ax.text(i + w / 2 - 0.02, r + 1.0, f"{r:.0f}%", ha="right", va="bottom", color=MUTED, fontsize=9, style="italic")
    r, lo, hi, s = small[k]
    ax.bar(i, r, w * 0.62, color=col, zorder=3)
    ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=4, zorder=4)
    ax.text(i, hi + 1.2, f"{r:.1f}%", ha="center", va="bottom", color=INK, fontsize=10, zorder=5)
    if s == 1:
        lab += "\n— 1 seed —"
    ARMS[i] = (k, lab, col)
ax.set_xticks(x, [a[1] for a in ARMS])
ax.set_ylim(0, 100); ax.set_ylabel("inserted within 1,500 steps (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=MUTED, label="trained on 200 expert demos"),
                   Patch(facecolor="none", edgecolor=MUTED, linestyle="--", label="same arm, 2,670 demos")],
          loc="upper left", fontsize=9)
fig.text(0.01, 0.005, "Same 200 fresh test bars per arm; 2 training seeds pooled unless marked; error bars = 95% Wilson CI "
         "over test episodes.\nDashed: the same arm trained on all 2,670 seated expert demos (Workspace key frames not run "
         "there).\nWith 200 demos most failures are manipulation (right grip point, bar still not inserted).",
         fontsize=7.5, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = ROOT / "figures/gcbc_n200"; out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"insert_200_vs_2670.{ext}", dpi=200)
print(out / "insert_200_vs_2670.png")

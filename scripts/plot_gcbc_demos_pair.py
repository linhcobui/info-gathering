"""Insert task (OGBar v5), two comparable column charts (user 2026-12-07): policies trained on all 2,670 expert demos vs on
the first 200. Same arms, order, colours and y-axis in both; arms without a run at that size are an empty slot marked
"not run". Bars = inserted within 1,500 steps on the same 200 fresh test bars, 95% Wilson CI over test episodes.

    pixi run python scripts/plot_gcbc_demos_pair.py
-> figures/gcbc_n200/insert_2670demos.{png,pdf}, insert_200demos.{png,pdf}, insert_2670_vs_200.{png,pdf}
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import FAINT, HIGHLIGHT, INK, INTERESTING, MUTED, OBVIOUS, RIVAL, apply  # noqa: E402

apply(11)


def rows(name):
    out = {}
    for r in csv.DictReader(open(ROOT / "outputs/gcbc" / name)):
        if r["score"] == "inserted" and r["n"] == "1500":
            out[r["arm"]] = (100 * float(r["rate"]), 100 * float(r["ci_lo"]), 100 * float(r["ci_hi"]), int(r["seeds"]))
    return out


DATA = {"2,670": rows("v2_report.csv"), "200": rows("v2n200_report.csv")}
ARMS = [("none", "no memory", OBVIOUS[2]),
        ("vlmkf", "Workspace\nkey frames\n(VLM, stacked)", RIVAL),
        ("keyframes", "P_key-frames\n(student,\nencoded)", INTERESTING[3]),
        ("kl11gru", "ours\n(512-d z)", HIGHLIGHT),
        ("priv", "true CoM\n(privileged)", OBVIOUS[1])]


def panel(ax, n):
    D = DATA[n]
    for i, (k, lab, col) in enumerate(ARMS):
        if k not in D:
            ax.bar(i, 100, 0.62, facecolor="none", edgecolor=FAINT, linestyle=":", linewidth=1.0)
            ax.text(i, 50, "not run", ha="center", va="center", color=MUTED, fontsize=10, rotation=90)
            continue
        r, lo, hi, s = D[k]
        ax.bar(i, r, 0.62, color=col, zorder=2)
        ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=4, zorder=3)
        ax.text(i, hi + 1.2, f"{r:.1f}%" + ("\n(1 seed)" if s == 1 else ""), ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], fontsize=9.5)
    ax.set_ylim(0, 105); ax.set_ylabel("inserted within 1,500 steps (%)")
    ax.set_title(f"trained on {n} expert demos", loc="left", fontsize=14)


CAP = ("Same 200 fresh test bars for every arm and both demo counts; 2 training seeds pooled unless marked; error bars = "
       "95% Wilson CI over test episodes.\n2,670 = all seated expert demos; 200 = the first 200 of them. "
       "Empty dotted slot = no run at that demo count.")
out = ROOT / "figures/gcbc_n200"; out.mkdir(parents=True, exist_ok=True)
for n, fn in (("2,670", "insert_2670demos"), ("200", "insert_200demos")):
    fig, ax = plt.subplots(figsize=(7.4, 4.8)); panel(ax, n)
    fig.text(0.01, 0.005, CAP, fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fn}.{ext}", dpi=200)
    plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.9), sharey=True)
panel(axs[0], "2,670"); panel(axs[1], "200"); axs[1].set_ylabel("")
fig.text(0.01, 0.005, CAP, fontsize=8, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(out / f"insert_2670_vs_200.{ext}", dpi=200)
print(out)

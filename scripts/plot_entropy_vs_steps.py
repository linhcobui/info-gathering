"""Plot H(P_ctx at drawer open) vs number of denoising steps, red+yellow-on-table episodes (dcv3_sd3fm_h8f16_s0).

    pixi run python scripts/plot_entropy_vs_steps.py

Reads figures/sd3fm_dcv3_imagination/entropy_by_outside{,_s<N>}.json (scripts/sd3fm_entropy_by_outside.py).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import FAINT, HIGHLIGHT, INTERESTING, MUTED, apply  # noqa: E402

D = ROOT / "figures/sd3fm_dcv3_imagination"
STEPS = [16, 32, 64, 128, 256, 1024]
G = "red+yellow"


def main():
    apply(10)
    res = {s: json.load(open(D / ("entropy_by_outside.json" if s == 16 else f"entropy_by_outside_s{s}.json")))[G]
           for s in STEPS}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    mean = [np.mean([max(e["H"], 0) for e in res[s]["episodes"]]) for s in STEPS]
    med = [np.median([max(e["H"], 0) for e in res[s]["episodes"]]) for s in STEPS]
    ax.plot(STEPS, mean, color=HIGHLIGHT, lw=2.2, marker="o", ms=5, zorder=3, label="mean")
    ax.plot(STEPS, med, color=INTERESTING[0], lw=1.8, marker="s", ms=4, zorder=2, label="median")
    for x, y in zip(STEPS, mean):
        ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", color=HIGHLIGHT, fontsize=9)
    for x, y in zip(STEPS, med):
        ax.annotate(f"{y:.2f}", (x, y), xytext=(0, -13), textcoords="offset points", ha="center",
                    color=INTERESTING[0], fontsize=9)
    ax.legend(loc="upper left", fontsize=9)
    ht = res[16]["H_truth"]
    ax.text(0.98, 0.95, f"over 9 held-out episodes, 100 samples each\ndata: {ht:.2f} bits (off the top of this axis)",
            transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(STEPS, [str(s) for s in STEPS])
    ax.minorticks_off()
    ax.set_ylim(-0.02, 0.22)
    ax.set_xlabel("denoising steps")
    ax.set_ylabel(r"$H(P_\mathrm{ctx}$ at drawer open$)$  (bits)")
    ax.set_title("Red + yellow cube on the table: more denoising steps do not open up other modes", fontsize=10)
    fig.tight_layout()
    fig.savefig(D / "entropy_vs_steps_redyellow.png")
    print("wrote", D / "entropy_vs_steps_redyellow.png")


if __name__ == "__main__":
    main()

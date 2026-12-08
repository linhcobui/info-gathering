"""Rate–distortion paths of the fixed-weight Gaussian runs trained from scratch (docs/RATE_ANNEALING_PROTOCOL.md §4, §6).

One line per run through its validations in training order; colour goes from light (early) to dark (late).
Every point: one validation on the same 2,048 anchors (monitor episodes 6700:7200, shuffled, micro-batches of 128).
    x  R_mc: leave-one-out Monte Carlo estimate of I(history; z) [nats], the same estimator for every run
    y  D: future-head latent MSE (per standardised SD3 number) + reward BCE;  D_rev: reward BCE on reveal frames
Runs: B1-G′ = Monte Carlo rate at fixed weight λ₀·2^k, B1-G = KL-to-N(0,I) upper bound at fixed weight β₀·2^k,
B0-G = weight 0. All from scratch, no uniformity, decoder trainable, 50k steps or stopped once collapsed.

    pixi run python scripts/rate_rd_fixed.py   -> figures/rate_annealing/rd_fixed.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import INTERESTING, RIVAL, apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"


def ramp(hex_):
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(hex_))
    return LinearSegmentedColormap.from_list("r", [1 - 0.18 * (1 - c), c, 0.55 * c])      # tint -> hue -> darker hue


RUNS = [("ra_b0_gmc_s0", "B0-G: weight 0", ramp("#6b6b6b"), "o")]
for k, mk in (("00", "o"), ("07", "s"), ("15", "D")):
    RUNS.append((f"ra_b1_gmc_k{k}_s0", f"B1-G′ Monte Carlo, λ₀·2^{int(k)}", ramp(INTERESTING[2]), mk))
    RUNS.append((f"ra_b1_gkl_k{k}_s0", f"B1-G KL bound, β₀·2^{int(k)}", ramp(RIVAL), mk))


def vals(run):
    f = L / run / "validation.jsonl"
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def draw(ax, ykey, ylabel):
    for run, lab, cmap, mk in RUNS:
        V = vals(run)
        if len(V) < 2:
            continue
        x = np.array([v.get("fit/rate_mc", np.nan) for v in V])
        y = np.array([ykey(v) for v in V])
        s = np.array([v["step"] for v in V], float)
        c = 0.25 + 0.75 * (s - s.min()) / max(1.0, s.max() - s.min())       # light -> dark with step
        pts = np.stack([x, y], 1)
        seg = np.stack([pts[:-1], pts[1:]], 1)
        ax.add_collection(LineCollection(seg, colors=cmap(c[1:]), lw=2.2))
        ax.scatter(x, y, c=cmap(c), s=18, marker=mk, zorder=3, edgecolors="none")
        ax.scatter(x[-1:], y[-1:], color=cmap(1.0), s=60, marker=mk, zorder=4, label=f"{lab} (ends at {int(s[-1]):,})")
        ax.annotate(f"{int(s[0]):,}", (x[0], y[0]), textcoords="offset points", xytext=(4, 3), fontsize=6.5,
                    color=cmap(0.4))
        ax.annotate(f"{int(s[-1]):,}", (x[-1], y[-1]), textcoords="offset points", xytext=(4, -9), fontsize=6.5,
                    color=cmap(1.0))
    ax.set_xscale("symlog", linthresh=0.1)
    ax.autoscale()
    ax.set_xlabel("rate R_mc: Monte Carlo I(history; z) [nats; trustworthy below ~2.4, an over-estimate above]")
    ax.set_ylabel(ylabel)


def main():
    apply(8.5)
    fig, ax = plt.subplots(1, 1, figsize=(8, 5.6))
    draw(ax, lambda v: v.get("fit/decoder", np.nan) + v.get("fit/reward", np.nan),
         "distortion D: latent MSE + reward BCE")
    ax.set_title("distortion vs information kept", loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Fixed-weight Gaussian runs from scratch: path through the rate–distortion plane during training "
                 "(light = early, dark = late; numbers = optimiser step).\nEach point: one validation on N = 2,048 anchors "
                 "of monitor episodes 6700–7199 (every 2,000 steps).", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = ROOT / "figures/rate_annealing/rd_fixed"
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"{out}.png")


if __name__ == "__main__":
    main()

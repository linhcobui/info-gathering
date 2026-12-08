"""Rate–distortion paths of the annealed Gaussian runs (docs/RATE_ANNEALING_PROTOCOL.md §4, §6): companion of
scripts/rate_rd_fixed.py (same axes, same style).

One line per run through its validations, light (start / cold) to dark (end / hot). Validations every 1,500 steps =
every stage end: stage −1 ends at step 6,000 (uniformity off, decoder frozen, rate weight 0), then stage k holds the
rate weight w₀·2^k for 1,500 steps, so each step of the line doubles the temperature. Numbers = stage k.
    x  R_mc: leave-one-out Monte Carlo estimate of I(history; z) [nats] — the same estimator for every run
    y  D: future-head latent MSE (per standardised SD3 number) + reward BCE
Every point: one validation on the same 2,048 anchors (monitor episodes 6700:7200, shuffled, micro-batches of 128).

    pixi run python scripts/rate_rd_anneal.py   -> figures/rate_annealing/rd_anneal.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INTERESTING, apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"


def ramp(hex_):
    c = np.array(to_rgb(hex_))
    return LinearSegmentedColormap.from_list("r", [1 - 0.18 * (1 - c), c, 0.55 * c])


RUNS = [("ra_m1_gmc_s0", "M1-G: anneal from R0, Monte Carlo rate", ramp(HIGHLIGHT), "o"),
        ("ra_m1_gkl_s0", "M1-G-KL: anneal from R0, KL bound", ramp(INTERESTING[0]), "s"),
        ("ra_b2_gkl_s0", "B2-G: KL annealing from a memory that never had uniformity", ramp(INTERESTING[1]), "D"),
        ("ra_m1ctl_gmc_s0", "control: same protocol, weight 0", ramp("#6b6b6b"), "o")]


def stage_ends(run):
    cfg = json.loads((L / run / "config.json").read_text())["arguments"]
    want = {cfg["stage_start"] + cfg["stage_steps"] * (k + 1): k for k in range(-1, cfg["n_stages"])}
    out = []
    for line in (L / run / "validation.jsonl").read_text().splitlines():
        try:
            v = json.loads(line)
        except json.JSONDecodeError:
            continue
        if v["step"] in want:
            out.append((want[v["step"]], v))
    return out


def main(knee=False):
    apply(8.5)
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 6))
    for run, lab, cmap, mk in RUNS:
        if not (L / run / "config.json").exists():
            continue
        se = stage_ends(run)
        if len(se) < 2:
            continue
        k = np.array([s for s, _ in se], float)
        x = np.array([v.get("fit/rate_mc", np.nan) for _, v in se])
        y = np.array([v.get("fit/decoder", np.nan) + v.get("fit/reward", np.nan) for _, v in se])
        if knee:                                   # relative to the run's own start, linear zoom on the trusted range
            y = 100 * (y / y[0] - 1)
            keep = x <= XMAX
            k, x, y = k[keep], x[keep], y[keep]
            if len(k) < 2:
                continue
        c = 0.25 + 0.75 * (k - k.min()) / max(1.0, k.max() - k.min())
        pts = np.stack([x, y], 1)
        ax.add_collection(LineCollection(np.stack([pts[:-1], pts[1:]], 1), colors=cmap(c[1:]), lw=2.2))
        ax.scatter(x, y, c=cmap(c), s=20, marker=mk, zorder=3, edgecolors="none")
        ax.scatter(x[-1:], y[-1:], color=cmap(1.0), s=60, marker=mk, zorder=4, label=lab)
        for ki, xi, yi, ci in zip(k, x, y, c):
            if ki in (-1, 4, 8, 12, 14, 15) and "control" not in lab:
                ax.annotate(str(int(ki)), (xi, yi), textcoords="offset points", xytext=(3, 4), fontsize=6.5,
                            color=cmap(ci))
    if knee:
        ax.autoscale(); ax.set_xlim(XMAX, -0.1)
        ax.set_xlabel(f"rate R_mc: Monte Carlo I(history; z) [nats], 0–{XMAX:g} only (accurate below ~2.4, overstated above); "
                      "compression runs left to right")
        ax.set_ylabel("distortion D relative to the run's start [%]")
    else:
        ax.set_xscale("symlog", linthresh=1.0, linscale=1.5)   # 0-1 nats linear and wide; the knee (1-3 nats) gets room
        ax.autoscale()
        ax.set_xticks([0, 0.5, 1, 2, 3, 5, 10, 30, 100, 300, 1000])
        ax.set_xticklabels(["0", "0.5", "1", "2", "3", "5", "10", "30", "100", "300", "1000"])
        ax.set_xlabel("rate R_mc: Monte Carlo I(history; z) [nats; trustworthy below ~2.4, an over-estimate above]")
        ax.set_ylabel("distortion D: latent MSE + reward BCE")
    ax.set_title("distortion vs information kept", loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Annealed Gaussian runs: path through the rate–distortion plane as the temperature rises "
                 "(light = cold, dark = hot; numbers = stage k,\nrate weight w₀·2^k; −1 = before any rate). "
                 "Each point: one validation on N = 2,048 anchors of monitor episodes 6700–7199 at a stage end.",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / ("figures/rate_annealing/rd_anneal_knee" if knee else "figures/rate_annealing/rd_anneal")
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"{out}.png")


XMAX = 8.0

if __name__ == "__main__":
    main(knee="--knee" in sys.argv)

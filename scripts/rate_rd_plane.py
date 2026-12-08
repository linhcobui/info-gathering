"""Rate–distortion plane of the rate-annealing runs, in the style of Alemi et al. 2018 ("Fixing a Broken ELBO", Fig. 1):
x = rate (information the memory keeps about the history, nats), y = distortion. docs/RATE_ANNEALING_PROTOCOL.md.

Every point is one validation of one run on the same 2,048 anchors (monitor episodes 6700:7200, shuffled, micro-batches
of 128). Annealing runs: one point per stage end (λ doubles between points). Fixed-weight from-scratch runs: their
whole training path (thin) and their last validation (marker). No labels are used anywhere.

    D       future-head latent MSE (per standardised SD3 latent number) + reward BCE, mean over future frames, anchors
    D_rev   reward BCE on reveal frames only (lift just started, cup still down: only memory can answer)
    R_mc    leave-one-out Monte Carlo estimate of I(history; z) on the Gaussian sample (nats, per micro-batch of 128)
    R_kl    mean KL(q(z|h) || N(0, I)) (nats): upper bound = R_mc's target + KL(q(z) || N(0, I))
    R_det   deterministic kernel rate at resolution 0.5 on unit-normalised z (nats)

    pixi run python scripts/rate_rd_plane.py      -> figures/rate_annealing/rd_plane.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INTERESTING, MUTED, RIVAL, apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"


def vals(run):
    f = L / run / "validation.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def stage_ends(run):
    cfg = json.loads((L / run / "config.json").read_text())["arguments"]
    want = {cfg["stage_start"] + cfg["stage_steps"] * (k + 1): k for k in range(-1, cfg["n_stages"])}
    return [(want[v["step"]], v) for v in vals(run) if v["step"] in want]


def g(v, k):
    return v.get(f"fit/{k}", np.nan)


D = lambda v: g(v, "decoder") + g(v, "reward")

ANNEAL = [("ra_m1_gmc_s0", "M1-G: anneal from R0, Monte Carlo rate", HIGHLIGHT, "o"),
          ("ra_m1_gmc_s1", "M1-G seed 1", HIGHLIGHT, "^"),
          ("ra_m1_gkl_s0", "M1-G-KL: anneal from R0, KL upper bound", INTERESTING[0], "o"),
          ("ra_b2_gkl_s0", "B2-G: KL annealing, no uniformity ever", INTERESTING[1], "s"),
          ("ra_m1ctl_gmc_s0", "control: same protocol, λ = 0", MUTED, "o")]
FIXED = [("ra_b1_gmc_k00_s0", "B1-G′ Monte Carlo, λ₀"), ("ra_b1_gmc_k07_s0", "B1-G′ Monte Carlo, 2⁷λ₀"),
         ("ra_b1_gmc_k15_s0", "B1-G′ Monte Carlo, 2¹⁵λ₀"), ("ra_b1_gkl_k00_s0", "B1-G KL, β₀"),
         ("ra_b1_gkl_k07_s0", "B1-G KL, 2⁷β₀"), ("ra_b1_gkl_k15_s0", "B1-G KL, 2¹⁵β₀"),
         ("ra_b0_gmc_s0", "B0-G: no rate, no uniformity")]
DET = [("ra_m1_det_s0", "M1: deterministic anneal", HIGHLIGHT, "o"),
       ("ra_m1fast_det_s0", "M1-fast (quench)", INTERESTING[0], "s"),
       ("ra_m1ctl_det_s0", "control, λ = 0", MUTED, "o")]
FIXED_DET = [("ra_b1_det_k00_s0", "B1 det, λ₀"), ("ra_b1_det_k07_s0", "B1 det, 2⁷λ₀"),
             ("ra_b1_det_k15_s0", "B1 det, 2¹⁵λ₀"), ("ra_b0_det_s0", "B0 det: no rate")]


def panel(ax, xkey, ykey, anneals, fixed, xlabel, ylabel, title, label_stages=False):
    for run, lab, col, mk in anneals:
        if not (L / run / "config.json").exists():
            continue
        se = stage_ends(run)
        if not se:
            continue
        x = np.array([xkey(v) for _, v in se]); y = np.array([ykey(v) for _, v in se])
        ax.plot(x, y, "-", color=col, lw=1.6, marker=mk, ms=4, label=lab)
        if label_stages:
            for (k, _), xi, yi in zip(se, x, y):
                if k in (-1, 4, 8, 12, 14, 15):
                    ax.annotate(str(k), (xi, yi), textcoords="offset points", xytext=(3, 4), fontsize=6.5, color=col)
    shades = [RIVAL, "#f5838f", "#a8192b"]
    for i, (run, lab) in enumerate(fixed):
        V = vals(run)
        if not V:
            continue
        x = np.array([xkey(v) for v in V]); y = np.array([ykey(v) for v in V])
        col = MUTED if "B0" in lab else (RIVAL if "KL" in lab or "det" in lab else INTERESTING[2])
        ax.plot(x, y, "-", color=col, lw=0.6, alpha=0.5)
        ax.plot(x[-1:], y[-1:], marker="X" if "KL" in lab else "P", ms=8, color=col, ls="none",
                label=f"{lab} (from scratch)")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=9.5)


def main():
    apply(8)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    rmc = lambda v: g(v, "rate_mc")
    panel(axs[0, 0], rmc, D, ANNEAL, FIXED, "rate R_mc: Monte Carlo I(history; z) [nats; trustworthy below ~2.4, an over-estimate above]",
          "distortion D: latent MSE + reward BCE", "a  Gaussian memory: distortion vs information kept", True)
    panel(axs[0, 1], rmc, lambda v: g(v, "reward_reveal_bce"), ANNEAL, FIXED, "rate R_mc [nats]",
          "D_rev: reward BCE on reveal frames [nats]", "b  the memory-dependent part of the distortion", True)
    panel(axs[1, 0], lambda v: g(v, "rate_kl"), D, ANNEAL, FIXED, "rate R_kl: KL(q(z|h) || N(0, I)) [nats, upper bound]",
          "distortion D", "c  same runs on the classical upper-bound rate")
    panel(axs[1, 1], lambda v: g(v, "rate_det_s0.50"), lambda v: g(v, "memory_gain"), DET, FIXED_DET,
          "rate R_det at resolution 0.5 [nats]", "memory gain: latent-MSE rise when z is swapped",
          "d  deterministic memory: the rate goes to 0 but the memory is still used", True)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    h2, l2 = axs[1, 1].get_legend_handles_labels()
    axs[1, 1].legend(h2, l2, fontsize=7, loc="upper left")
    fig.suptitle("Rate–distortion plane of the shell-game memory (after Alemi et al. 2018, Fig. 1). Each point: one validation, "
                 "N = 2,048 anchors of monitor episodes 6700–7199.\nAnneals: one point per stage end (numbers = stage k, "
                 "λ = λ₀·2^k; −1 = start). From-scratch fixed-weight runs: training path (thin) and last validation (marker).",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = ROOT / "figures/rate_annealing/rd_plane"
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"{out}.png")


if __name__ == "__main__":
    main()

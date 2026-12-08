"""Temporal-recall figures on drawercube v3red.

    pixi run python scripts/plot_recall_main_v3red.py              # main: P_ctx, P_txt, P_key-frames, P_{inf, ctx = h_t}
    pixi run python scripts/plot_recall_main_v3red.py --set full   # full: every ablation (main + P_txt+ft + its control)

Reads the per-episode CSVs of scripts/drawercube_recall_eval.py (held-out episodes 4500-4999, 4 draws each) and writes
figures/drawercube_recall/recall_v3red_<set>.{png,pdf}: (a) xi histogram, (b) exact drawer contents (all 4 slots right),
(c) cube count right, each vs xi in 5 equal-count bins with 95% bootstrap bands. Same layout as recall_v3red_ctx_txt
(scripts/plot_ptxt_recall.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import FAINT, MODEL_COLOURS as MC, MUTED, apply  # noqa: E402

D = ROOT / "figures/drawercube_recall"
MODELS = [  # key, csv, colour, label, caption
    ("ctx", "recall_v3red.csv", MC["P_ctx"], r"$P_{\mathrm{ctx}}$",
     "dcv3red_sd3fm_h8f16_s0: the 8 real frames ending one frame before the drawer moves, no memory"),
    ("txt", "recall_v3red_dcv3red_sd3fm_ptxt_s0.csv", MC["P_txt"], r"$P_{\mathrm{txt}}$",
     "dcv3red_sd3fm_ptxt_s0: the same 8 frames + the event log written by the distilled student up to the last context "
     "frame, bidirectional encoder into AdaLN"),
    ("kf", "recall_v3red_dcv3red_sd3fm_pkeyframes_s0.csv", MC["P_key-frames"], r"$P_{\mathrm{key\text{-}frames}}$",
     "dcv3red_sd3fm_pkeyframes_s0: as " + r"$P_{\mathrm{txt}}$" + ", and each event token also gets a small CNN's "
     "encoding of the SD3 latent of the frame the event fired at"),
    ("inf", "recall_v3red_dcv3red_sd3fm_full_c32_s0.csv", MC["P_inf"], r"$P_{\infty,\,\mathrm{ctx}=h_t}$",
     "dcv3red_sd3fm_full_c32_s0: every real frame of the episode up to one frame before the drawer moves; trained "
     "200k steps x 512 target frames (the other two: 200k x 2,048)"),
]
FULL = MODELS + [
    ("txt_ft", "recall_v3red_dcv3red_sd3fm_ptxt_fu_ft50k_s0.csv", MC["P_txt+ft"], r"$P_{\mathrm{txt+ft}}$",
     "dcv3red_sd3fm_ptxt_fu_ft50k_s0: " + r"$P_{\mathrm{txt}}$" + " with the log + encoder replaced by a recurrent "
     "student (memory updated at each written event from that event's 8 frames + actions), distilled from "
     r"$P_{\mathrm{txt}}$" + "'s encoder, then fine-tuned with the WM 50k more steps (250k in total), BPTT over the events"),
    ("txt_cont", "recall_v3red_dcv3red_sd3fm_ptxt_cont50k_s0.csv", MC["P_txt_cont"],
     r"$P_{\mathrm{txt}}$ + 50k steps",
     "dcv3red_sd3fm_ptxt_cont50k_s0: " + r"$P_{\mathrm{txt}}$" + " trained 50k more steps unchanged (250k in total), the "
     "equal-steps control for " + r"$P_{\mathrm{txt+ft}}$"),
]
FRAME_CSV = "recall_v3red_dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0.csv"
if (D / FRAME_CSV).exists():                                     # per-frame clock run, once evaluated
    FULL.append(("txt_ft_frame", FRAME_CSV, MC["P_txt+ft_frame"], r"$P_{\mathrm{txt+ft}}$, per-frame",
                 "dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0: as " + r"$P_{\mathrm{txt+ft}}$" + " but the memory is updated at "
                 "every frame with a learned write gate (distilled per frame), fine-tuned 50k steps with BPTT from "
                 "frame 0 of the episode (no truncation)"))
SETS = {"main": MODELS, "full": FULL}
BINS = 5


def cnt(p):
    """Cubes the reader sees in a 4-slot read; None if any slot is unreadable (5)."""
    return None if "5" in p else sum(ch != "0" for ch in p)


def ci(x, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.percentile([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="main")
    name = ap.parse_args().set
    MODELS = SETS[name]
    dd = {}
    for k, f, *_ in MODELS:
        d = pd.read_csv(D / f, dtype={"truth": str, "real_read": str})
        d["tc"] = d.truth.map(cnt)
        d["count_acc"] = [np.mean([cnt(p) == t for p in s.split()]) for s, t in zip(d.imagined, d.tc)]
        dd[k] = d
    d0 = dd["ctx"]
    for k, d in dd.items():
        assert (d.ep.values == d0.ep.values).all() and (d.xi.values == d0.xi.values).all(), k
    ceil_drawer = d0.ceil_drawer.mean()
    ceil_count = np.mean([cnt(r) == t for r, t in zip(d0.real_read, d0.tc)])
    edges = np.quantile(d0.xi, np.linspace(0, 1, BINS + 1))
    b = np.clip(np.searchsorted(edges, d0.xi, side="right") - 1, 0, BINS - 1)
    x = d0.groupby(b).xi.median().values

    apply()
    XI = r"$\xi_{\min}$"
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
    lim = (d0.xi.min(), d0.xi.max())
    ax[0].hist(d0.xi, bins=30, range=lim, color=FAINT, edgecolor="white")
    ax[0].set(xlabel=XI + " = t_open $-$ t_close (frames, 20 Hz)", ylabel="episodes", title=f"(a) {XI}, N = {len(d0)}",
              xlim=lim)
    for A, (col, title) in zip(ax[1:], [("drawer_acc", "(b) exact drawer contents (all 4 slots right)"),
                                        ("count_acc", "(c) cube count right")]):
        means = []
        for k, _, c, lab, _ in MODELS:
            g = dd[k].groupby(b)
            lo, hi = np.array([ci(g.get_group(i)[col].values) for i in range(BINS)]).T
            A.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
            A.plot(x, g[col].mean().values, "o-", color=c, lw=2, label=lab)
            means.append(f"{lab} {dd[k][col].mean():.2f}")
        A.set(ylim=(0, 1.02), xlim=lim, xlabel=XI + " (frames), median of each quintile bin", ylabel="accuracy")
        A.set_title(title + "\n" * (1 + (len(means) - 1) // 3), fontsize=10)
        A.text(0.5, 1.02, "mean: " + ",\n".join(", ".join(means[i:i + 3]) for i in range(0, len(means), 3)),
               transform=A.transAxes, ha="center", va="bottom", fontsize=7,
               color=MUTED)
    ax[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    t = fig.text(0.01, 1.0, "Temporal recall on ", fontsize=11, ha="left", va="bottom")
    fig.canvas.draw()
    fig.text(t.get_window_extent().x1 / fig.bbox.width, 1.0, "cube-drawer", family="monospace", fontsize=10.5,
             ha="left", va="bottom")
    fig.tight_layout()
    fig.text(0.01, -0.04,
             "drawercube v3red (all cubes red), held-out episodes 4500-4999. "
             + "; ".join(f"{lab} = {cap}" for _, _, _, lab, cap in MODELS)
             + ". Each model gets its context, then imagines up to first_open with the real actions, 4 noise draws per "
             "episode. (b) all 4 slots of the imagined first_open frame read right by the slot reader; (c) number of slots "
             "holding a cube right. 'Unreadable' counts as wrong. Averaged over draws, then over the episodes in each of "
             f"{BINS} equal-count " + XI + " bins (~100 each); means over all 500 above each panel. Band: 95% bootstrap CI "
             f"over episodes. Highest possible score (the reader on the real first_open frame through the SD3 VAE): "
             f"{ceil_drawer:.3f} in (b), {ceil_count:.3f} in (c).",
             fontsize=7.5, color=MUTED, wrap=True, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(D / f"recall_v3red_{name}.{ext}", bbox_inches="tight")
    print(D / f"recall_v3red_{name}.png")
    for k, _, _, lab, _ in MODELS:
        print(f"  {k}: drawer {dd[k].drawer_acc.mean():.3f}  count {dd[k].count_acc.mean():.3f}  slot {dd[k].slot_acc.mean():.3f}")
    print(f"  ceiling: drawer {ceil_drawer:.3f}  count {ceil_count:.3f}")


if __name__ == "__main__":
    main()

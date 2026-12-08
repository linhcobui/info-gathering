"""Eval-v2 generalisation of the annealed Gaussian memory vs its λ = 0 control (docs/RATE_ANNEALING_PROTOCOL.md §5).

Score: exact find (all 3 cups answered right) of a reward MLP f(m_L, o_L, a_L) -> r trained on training-store episodes
0-6199 on the frozen memory m (scripts/rate_reward_probe.py), per eval-v2 episode, averaged over 3 MLP seeds.
Seen = 0-3 swaps and the 4-swap orders that occur in training; unseen = 4-swap orders not in training and all 5-8.
Error bars: 95 % bootstrap over episodes (2,000 resamples) of the per-episode mean over MLP seeds.
Read: "noisy" = the MLP reads samples mu + sigma * eps (the channel the decoder reads and the rate measures; answers
averaged over 16 samples); "mu" = the noise-free belief centre; "carried" = the posterior chained from frame 0.

    pixi run python scripts/rate_generalisation_plot.py  -> figures/rate_annealing/generalisation_{seen_unseen,by_swaps}.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, MUTED, apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"
SEEDS = (0, 1, 2)


def per_ep(run, ckpt, read):
    d = "rate_reward_probe" if read == "mu" else f"rate_reward_probe_{read}"
    f = L / run / d / ckpt / "per_episode.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    g = p.groupby("ep").agg(exact=("exact", "mean"), n=("n", "first"), seen=("seen", "first"), group=("group", "first"))
    g["seen_all"] = g.seen & (g.n <= 4)
    return g


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rs = np.random.default_rng(seed)
    m = rs.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def seen_unseen(ax, read, title):
    width, xs, labels = 0.36, [], []
    for i, s in enumerate(SEEDS):
        for j, (run, col, lab) in enumerate(((f"ra_m1ctl_gmc_s{s}", MUTED, "control (λ = 0)"),
                                             (f"ra_m1_gmc_s{s}", HIGHLIGHT, "anneal, stage 14 (~2 nats)"))):
            g = per_ep(run, "stage_14", read)
            if g is None:
                continue
            for k, (sel, hatch) in enumerate(((g.seen_all, None), (~g.seen_all, None))):
                m, lo, hi = boot(g.exact[sel])
                x = i * 2.4 + k * 1.1 + (j - 0.5) * width
                ax.bar(x, m, width, color=col, alpha=1.0 if k else 0.55, label=lab if (i, k) == (0, 1) else None)
                ax.errorbar(x, m, [[m - lo], [hi - m]], color="black", lw=0.8, capsize=2)
                ax.text(x, hi + 0.01, f"{m:.2f}", ha="center", fontsize=6.5)
        xs += [i * 2.4, i * 2.4 + 1.1]
        labels += [f"seed {s}\nseen", f"seed {s}\nunseen 4–8"]
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1.12); ax.set_ylabel("exact find (eval v2)")
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right")


def by_swaps(ax, read, title):
    order = ["0-3", "4 seen", "4 unseen", "5", "6", "7", "8"]
    for run_pat, col, lab in (("ra_m1ctl_gmc_s{}", MUTED, "control (λ = 0)"),
                              ("ra_m1_gmc_s{}", HIGHLIGHT, "anneal, stage 14")):
        G = [per_ep(run_pat.format(s), "stage_14", read) for s in SEEDS]
        G = [g for g in G if g is not None]
        if not G:
            continue
        for g in G:
            y = [g.exact[g.group == o].mean() for o in order]
            ax.plot(range(len(order)), y, color=col, lw=0.8, alpha=0.45)
        y = [np.mean([g.exact[g.group == o].mean() for g in G]) for o in order]
        ax.plot(range(len(order)), y, color=col, lw=2.4, marker="o", label=f"{lab}: mean of {len(G)} seeds (thin: each)")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(["0–3", "4 seen", "4 unseen", "5", "6", "7", "8"])
    ax.set_xlabel("eval-v2 swaps (training saw 0–4, and only 8 of 81 four-swap orders)")
    ax.set_ylabel("exact find"); ax.set_ylim(0, 1.05)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right")


def main():
    apply(8.5)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    seen_unseen(axs[0], "noisy", "a  noisy memory (what the decoder reads)")
    seen_unseen(axs[1], "mu", "b  noise-free centre μ (the earlier read-out)")
    fig.suptitle("Eval v2, Gaussian memory: anneal at stage 14 vs its λ = 0 control at the same step, per training seed. "
                 "Exact find, mean of 3 MLP seeds; error bars 95 % bootstrap over episodes.\nSeen: 0–3 swaps + 4-swap orders "
                 "seen in training (109 episodes). Unseen: other 4-swap orders + 5–8 swaps (314 episodes).", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ROOT / "figures/rate_annealing"
    fig.savefig(out / "generalisation_seen_unseen.png", dpi=150, bbox_inches="tight")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    by_swaps(axs[0], "noisy", "a  noisy memory (what the decoder reads)")
    by_swaps(axs[1], "mu", "b  noise-free centre μ")
    fig.suptitle("Eval v2 by swap count: anneal (stage 14) vs λ = 0 control. Exact find, mean of 3 MLP seeds per training "
                 "seed.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "generalisation_by_swaps.png", dpi=150, bbox_inches="tight")
    print(out / "generalisation_seen_unseen.png", out / "generalisation_by_swaps.png")


if __name__ == "__main__":
    main()

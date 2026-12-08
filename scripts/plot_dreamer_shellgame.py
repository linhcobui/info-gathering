"""Figures for the DreamerV3 shell-game baseline, in the house style (docs/FIGURES.md).

    pixi run python scripts/plot_dreamer_shellgame.py [--run <logdir>] [--out figures/shellgame] [--K 16]
        [--wandb-id qb71n7mf]

Reads only files the training run and eval v2 already wrote:
  <run>/metrics.jsonl                              training losses
  <run>/periodic_eval/f1_by_swaps.jsonl            cheap in-training eval (old v1 eval, 8 episodes per swap count)
  <run>/eval_shellgame/v2_all_k<K>/buckets.csv     eval v2 headline numbers with episode-bootstrap CIs: majority of
                                                   K rollouts per question (the standard) and rollout 0 (k1_* columns)
  <run>/eval_shellgame/v2_all_k<K>/per_question.csv  eval v2, one row per question (p_hat, majority_ball, sample0_ball)
Writes dreamerv3_*.png and .pdf; with --wandb-id also logs the shell-game eval figures in --out (eval v2 headline,
failure modes, by swap count, fit3, infer A, infer B) to that run under k<K>/figures/.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import FAINT, HIGHLIGHT, INK, INTERESTING, MUTED, RIVAL, apply  # noqa: E402

RUN = "logdir/world_model/dreamerv3_shellgame/2026-11-05_00-18-31_seed0"
BUCKETS = [("0–3", 0, 3), ("4–10", 4, 10), ("11–20", 11, 20), ("21–30", 21, 30)]


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(out / f"{name}.png")


def caption(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8, color=MUTED, wrap=True)


def headline(run, out, K):
    b = pd.read_csv(run / f"eval_shellgame/v2_all_k{K}/buckets.csv")
    b["bucket"] = b.bucket.str.replace("-", "–")
    b = b[b.bucket.isin([k for k, _, _ in BUCKETS])].set_index("bucket")
    b = b.loc[[k for k, _, _ in BUCKETS]]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    panels = [("f1", "F1 score (ball here = yes)", 0.5, "always “yes” = 0.5"),
              ("exact_find", "exact find rate", 1 / 3, "one ball under a random cup = 1/3")]
    x = np.arange(len(b))
    for ax, (key, label, ref, ref_label) in zip(axes, panels):
        ax.axvspan(-0.5, 0.5, color=FAINT, alpha=0.35, lw=0)
        ax.text(0, 0.02, "trained", ha="center", va="bottom", color=MUTED, fontsize=8)
        ax.axhline(ref, color=INK, ls="--", lw=1)
        ax.text(len(b) - 0.45, ref - 0.06, ref_label, ha="right", va="top", color=INK, fontsize=8)
        for pre, dx, color, filled, name in (("", -0.13, HIGHLIGHT, True, f"majority of K = {K} rollouts (standard)"),
                                             ("k1_", 0.13, MUTED, False, "K = 1: rollout 0 only (old score)")):
            v, lo, hi = b[f"{pre}{key}"].values, b[f"{pre}{key}_lo"].values, b[f"{pre}{key}_hi"].values
            ax.errorbar(x + dx, v, yerr=[v - lo, hi - v], fmt="o", ms=5.5, color=color, ecolor=color,
                        elinewidth=1.8 if filled else 1.2, capsize=0, mfc=color if filled else "white", mew=1.3,
                        label=name, zorder=3 if filled else 2)
            for xi, vi, h in zip(x + dx, v, hi):
                ax.text(xi, h + 0.025, f"{vi:.2f}", va="bottom", ha="center", fontsize=7, color=INK if filled else MUTED)
        ax.set_xticks(x, [f"{k}\n(N={int(n)})" for k, n in zip(b.index, b.n_episodes)])
        ax.set_xlabel("swaps in the episode (N = episodes)")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-0.5, len(b) - 0.5)
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=2, fontsize=8)
    fig.suptitle("DreamerV3 finds the ball within the trained swap counts; beyond them it declines but stays above chance",
                 x=0.01, ha="left", fontsize=10.5)
    caption(fig, f"Eval v2, DreamerV3 (64 px) at step 85,000, one training seed, imagination seed 0. Per episode the "
                 f"model reads the real frames up to the last swap, then imagines each of three single-cup lifts "
                 f"K = {K} times from that one state (sampled latents). A ball-colour pixel detector looks in the "
                 f"lifted cup's region of the decoded frames (mean over the 4 fully raised frames, >= 10 pixels at "
                 f"64 px); p̂ = fraction of the {K} rollouts showing a ball, and the answer to “is the ball under this "
                 f"cup?” is yes iff p̂ >= 1/2 (8 of {K} counts as yes). Left: F1 on “yes”, pooled over the 3 questions "
                 f"of every episode. Right: fraction of episodes where the ball's cup is yes and neither other cup is. "
                 f"Grey open circles: the same episodes scored by rollout 0 alone (the old K = 1 score). Points: "
                 f"estimate; whiskers: 95% bootstrap over episodes (2,000 resamples). On the real frames both scores "
                 f"are 1.0 in every bucket.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "dreamerv3_eval_v2_headline")


def failure_modes(run, out, K):
    q = pd.read_csv(run / f"eval_shellgame/v2_all_k{K}/per_question.csv")
    q["right"] = (q.slot == q.final_slot) & q.majority_ball
    q["extra"] = (q.slot != q.final_slot) & q.majority_ball
    e = q.groupby("episode").agg(n=("n_swaps", "first"), right=("right", "any"), extra=("extra", "sum"))
    cats = [("exact find", lambda d: d.right & (d.extra == 0), HIGHLIGHT),
            ("right cup, plus an invented ball", lambda d: d.right & (d.extra > 0), INTERESTING[0]),
            ("wrong cup only", lambda d: ~d.right & (d.extra > 0), RIVAL),
            ("no ball drawn anywhere", lambda d: ~d.right & (d.extra == 0), MUTED)]
    rows = []
    for name, lo, hi in BUCKETS:
        d = e[(e.n >= lo) & (e.n <= hi)]
        rows.append([name, len(d)] + [f(d).mean() for _, f, _ in cats])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    y = np.arange(len(rows))[::-1]
    for yi, row in zip(y, rows):
        left = 0.0
        for (cname, _, color), share in zip(cats, row[2:]):
            ax.barh(yi, share, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5)
            if share >= 0.07:
                ax.text(left + share / 2, yi, f"{share:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if color in (INTERESTING[0], RIVAL, MUTED) else INK)
            left += share
    ax.set_yticks(y, [f"{r[0]} swaps (N={r[1]})" for r in rows])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of episodes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats]
    ax.legend(handles, [c for c, _, _ in cats], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    unseen = e[e.n >= 4]
    share = (unseen.right & (unseen.extra == 0)).mean()
    fig.suptitle(f"Beyond the trained range {share:.0%} of episodes find the ball cleanly (majority of {K} rollouts); "
                 f"most misses show no ball at all", 
                 x=0.01, ha="left", fontsize=10.5, y=1.03)
    caption(fig, f"Eval v2, same run and episodes as the headline figure. Each episode has three single-cup lifts, "
                 f"each imagined K = {K} times; a cup counts as showing a ball iff at least half of its {K} rollouts "
                 f"do (the majority answer). Exact find: ball under the ball's cup only. Plus an invented ball: under "
                 f"the ball's cup and under at least one other. Wrong cup only: under one or two other cups but not "
                 f"the ball's. No ball anywhere: no cup's majority shows a ball. A model with no memory that draws "
                 f"exactly one ball at a random cup scores 33% exact find and 67% wrong cup only.", y=-0.05)
    fig.tight_layout()
    save(fig, out, "dreamerv3_eval_v2_failure_modes")


def training(run, out):
    m = pd.DataFrame([json.loads(l) for l in open(run / "metrics.jsonl")])
    m = m[m["train/loss/image"].notna()].sort_values("step")
    pe = [json.loads(l) for l in open(run / "periodic_eval/f1_by_swaps.jsonl")]

    def pooled(table, lo, hi):
        t = pd.DataFrame(table)
        t = t[(t.n_swaps >= lo) & (t.n_swaps <= hi)]
        tp, fp, fn = t.first_imagined_tp.sum(), t.first_imagined_fp.sum(), t.first_imagined_fn.sum()
        pos = tp + fn
        return 2 * tp / max(1, 2 * tp + fp + fn), 2 * (pos / t.first_imagined_n.sum()) / (1 + pos / t.first_imagined_n.sum()), int(t.first_imagined_n.sum())

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8))
    ax = axes[0]
    ax.plot(m.step, m["train/loss/image"], color=HIGHLIGHT, lw=1.5)
    ax.set_yscale("log")
    ax.set_title("pixel reconstruction loss", fontsize=9.5, loc="left")
    ax.set_xlabel("training step")
    ax = axes[1]
    ax.plot(m.step, m["train/loss/dyn"], color=HIGHLIGHT, lw=1.5)
    ax.axhline(1.0, color=INK, ls="--", lw=1)
    ax.text(m.step.max(), 1.6, "free-nats floor = 1.0 (dashed)", ha="right", va="bottom", fontsize=8)
    ax.set_title("KL, prior vs posterior (nats)", fontsize=9.5, loc="left")
    ax.set_xlabel("training step")
    ax = axes[2]
    steps = [r["step"] for r in pe]
    for (lo, hi), color, name in [((0, 3), INTERESTING[0], "0–3 swaps (trained)"), ((4, 30), HIGHLIGHT, "4–30 swaps (unseen)")]:
        vals = [pooled(r["table"], lo, hi) for r in pe]
        ax.plot(steps, [v[0] for v in vals], "-o", ms=4, lw=1.5, color=color, label=f"{name}, N={vals[0][2]}")
    ax.axhline(0.5, color=INK, ls="--", lw=1, label="≈ always “yes”")
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("first-lift F1 during training", fontsize=9.5, loc="left")
    ax.set_xlabel("training step")
    ax.legend(loc="upper left", fontsize=7.5, ncol=1)
    for a in axes:
        a.grid(axis="y")
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    fig.suptitle("Losses keep falling, but the in-training eval never settles", x=0.01, ha="left", fontsize=10.5)
    caption(fig, "DreamerV3 (64 px, batch 64 × whole episodes, one seed), 85,000 steps. Left: decoder reconstruction "
                 "loss on the real training frames, summed over pixels, mean over unpadded steps. Middle: KL between "
                 "the posterior and the prior over the stochastic latent, mean over unpadded steps (dyn term; clipped "
                 "below at the free-nats floor). Right: the cheap eval run every 5,000 steps with the OLD v1 protocol "
                 "(one stored end-lift sequence per episode, first lift only), on 8 eval episodes per swap count: "
                 "N = lifts per point. Too few for a reliable number; use the eval v2 figures for results.")
    fig.tight_layout()
    save(fig, out, "dreamerv3_training")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--out", default="figures/shellgame")
    ap.add_argument("--K", type=int, default=16, help="read eval_shellgame/v2_all_k<K>/")
    ap.add_argument("--wandb-id", default=None, help="log the eval figures to this wandb run under k<K>/figures/")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    apply()
    headline(run, out, a.K)
    failure_modes(run, out, a.K)
    training(run, out)
    if a.wandb_id:
        import wandb

        r = wandb.init(project="info-gathering-wm", id=a.wandb_id, resume="allow")
        names = ("eval_v2_headline", "eval_v2_failure_modes", "eval_v2_f1_exact_by_swaps", "fit3", "infer_a",
                 "infer_b")
        r.log({f"k{a.K}/figures/{name}": wandb.Image(str(out / f"dreamerv3_{name}.png")) for name in names
               if (out / f"dreamerv3_{name}.png").exists()})
        r.finish()


if __name__ == "__main__":
    main()

"""Main temporal-recall figure on the 3-cup shell game, same layout as the drawercube one
(scripts/plot_recall_main_v3red.py): (a) xi_min histogram, (b) exact find, (c) F1 on "ball", each vs xi_min.

    pixi run python scripts/plot_recall_main_shellgame.py [--store wait04|v2]

wait04 (default, the main figure; user 2026-11-13: equal n per point, same total n): the eval-wait store
(scripts/generate_shellgame_eval_wait.py), the same 167 0-4-swap episodes as eval v2 with still frames after the last
swap so that xi_min is spread over 4 bins of 10 frames with 42 / 42 / 42 / 41 episodes ->
figures/shellgame_recall/recall_shellgame_main.{png,pdf}.
v2: eval v2 as is (no wait; xi_min takes only 5/6, 11/12, ... so the bins hold 106 / 39 / 14 / 8) ->
recall_shellgame_v2.{png,pdf}.
Reads <run>/eval_shellgame/<store dir>/per_question.csv (scripts/eval_shellgame_sd3.py). Points at the bin's median
xi_min; exact find per episode, F1 pooled over the bin's questions; bands = 95% bootstrap CI over episodes.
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

OUT = ROOT / "figures/shellgame_recall"
MODELS = [  # run, checkpoint suffix of the eval dir, colour, label, caption
    ("sg04s_sd3fm_h8f16_s0", "_ema_060k", MC["P_ctx"], r"$P_{\mathrm{ctx}}$",
     "sg04s_sd3fm_h8f16_s0: the last 8 real frames, trained on 0-4 swaps (8 of the 81 four-swap sequences), 60k steps"),
    ("sg04s_sd3fm_ptxt_s0", "", MC["P_txt"], r"$P_{\mathrm{txt}}$",
     "sg04s_sd3fm_ptxt_s0: the same 8 frames + the event log written by the student (distilled from Qwen at 20 fps) "
     "up to the last context frame, bidirectional encoder into AdaLN, same data, 60k steps"),
    ("sg3_sd3fm_full_s0", "", MC["P_inf"], r"$P_{\infty,\,\mathrm{ctx}=h_t}$",
     "sg3_sd3fm_full_s0: every real frame of the context, trained on 0-3 swaps, 250k steps"),
]
STORES = {"wait04": ("wait04_k16", [(5, 14), (15, 24), (25, 34), (35, 44)], "recall_shellgame_main"),
          "v2": ("v2_n0-4_k16", [(0, 8), (9, 14), (15, 20), (21, 99)], "recall_shellgame_v2")}


def per_episode(q):
    q = q.assign(right=q.answer == q.ball_here, tp=q.answer & q.ball_here, fp=q.answer & ~q.ball_here,
                 fn=~q.answer & q.ball_here)
    return q.groupby("ep").agg(xi_min=("xi_min", "first"), n_swaps=("n_swaps", "first"), exact=("right", "all"),
                               tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum")).reset_index()


def f1(e):
    tp, fp, fn = e.tp.sum(), e.fp.sum(), e.fn.sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def boot(e, stat, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.percentile([stat(e.iloc[r.integers(0, len(e), len(e))]) for _ in range(n)], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", choices=sorted(STORES), default="wait04")
    store = ap.parse_args().store
    sub0, BINS, name = STORES[store]
    dd = {}
    for run, ck, *_ in MODELS:
        f = ROOT / "logdir/sd3fm" / run / "eval_shellgame" / (sub0 + ck) / "per_question.csv"
        if f.exists():
            dd[run] = per_episode(pd.read_csv(f))
        else:
            print("missing", f)
    models = [m for m in MODELS if m[0] in dd]
    e0 = dd[models[0][0]]
    for run, e in dd.items():
        assert (e.ep.values == e0.ep.values).all() and (e.xi_min.values == e0.xi_min.values).all(), run
    b = np.select([e0.xi_min.between(lo, hi) for lo, hi in BINS], range(len(BINS)), -1)
    assert (b >= 0).all()
    for e in dd.values():
        e["bin"] = b
    xs = [float(e0.xi_min[b == i].median()) for i in range(len(BINS))]
    raw = sorted(e0.xi_min.unique())

    apply()
    XI = r"$\xi_{\min}$"
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
    lim = (min(raw) - 3, max(raw) + 3)
    ax[0].bar(raw, [(e0.xi_min == x).sum() for x in raw], width=0.9, color=FAINT)
    ax[0].set(xlabel=XI + " = t_recall $-$ t_last cue (frames, 20 Hz)", ylabel="episodes",
              title=f"(a) {XI}, N = {len(e0)}", xlim=lim)
    for A, (title, stat), (ch, chlab) in zip(ax[1:], [("(b) exact find (all 3 cups right)", lambda e: e.exact.mean()),
                                                     ("(c) F1 on “ball”", f1)],
                                         [(1 / 3, "chance: random cup"), (0.5, "chance: always “ball”")]):
        A.axhline(ch, ls=":", lw=1.2, color=MUTED, zorder=1)          # user asked for these (2026-11-13)
        A.text(lim[1] - 0.5, ch + 0.01, chlab, ha="right", va="bottom", fontsize=6.5, color=MUTED)
        means = []
        for run, _, c, lab, _ in models:
            e = dd[run]
            y = [stat(e[e.bin == i]) for i in range(len(BINS))]
            lo, hi = np.array([boot(e[e.bin == i], stat) for i in range(len(BINS))]).T
            A.fill_between(xs, lo, hi, color=c, alpha=0.18, lw=0)
            A.plot(xs, y, "o-", color=c, lw=2, label=lab)
            means.append(f"{lab} {stat(e):.2f}")
        for i, x in enumerate(xs):
            A.text(x, 0.97, f"n={(b == i).sum()}", ha="center", va="top", fontsize=6.5, color=MUTED,
                   transform=A.get_xaxis_transform())
        A.set(ylim=(0, 1.02), xlim=lim, xlabel=XI + " (frames), median of each bin", ylabel="score")
        A.set_title(title + "\n", fontsize=10)
        A.text(0.5, 1.02, "over all episodes: " + ", ".join(means), transform=A.transAxes, ha="center",
               va="bottom", fontsize=7, color=MUTED)
    ax[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    t = fig.text(0.01, 1.0, "Temporal recall on ", fontsize=11, ha="left", va="bottom")
    fig.canvas.draw()
    fig.text(t.get_window_extent().x1 / fig.bbox.width, 1.0, "cups-3", family="monospace", fontsize=10.5,
             ha="left", va="bottom")
    fig.tight_layout()
    per_n = e0.groupby("n_swaps").size()
    fig.text(0.01, -0.04,
             f"Shell-game eval-v2 episodes with 0–4 swaps ({len(e0)}: "
             + ", ".join(str(int(v)) for v in per_n.values) + "), 3 single-cup questions each"
             + ("; each with 0–39 still frames (no action) added after the last swap so that every " + XI + " bin holds "
                "the same number of episodes (never seen in training, where the end lift follows the last swap at once). "
                if store == "wait04" else ". ")
             + "; ".join(f"{lab} = {cap}" for _, _, _, lab, cap in models)
             + ". Each model observes the real frames up to the question, then imagines each single-cup lift K = 16 "
             "times; the frozen ball detector reads the lifted cup on the decoded frames; answer ball iff at least 8 of "
             "16 show it. t_recall = the first scored lift frame; t_last cue = the later of the last start-reveal frame "
             "showing the ball and the end of the last swap that moved the ball's cup. Episodes binned by " + XI + " ("
             + ", ".join(f"{lo}–{hi}" if hi < 99 else f"≥{lo}" for lo, hi in BINS) + " frames; n = episodes per bin). "
             "(b) per episode, averaged over the bin; (c) pooled over the bin's questions. Band: 95% bootstrap CI over episodes. "
             "Random-cup guess: exact find 1/3; always yes: F1 0.5. Detector on the real frames: 1.0.",
             fontsize=7.5, color=MUTED, wrap=True, va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    print(OUT / f"{name}.png")
    for run, _, _, lab, _ in models:
        e = dd[run]
        print(run, f"exact {e.exact.mean():.3f} f1 {f1(e):.3f}",
              "| by bin", {BINS[i]: (round(e[e.bin == i].exact.mean(), 2), int((e.bin == i).sum())) for i in range(len(BINS))},
              "| by n_swaps", {int(n): round(g.exact.mean(), 2) for n, g in e.groupby("n_swaps")})


if __name__ == "__main__":
    main()

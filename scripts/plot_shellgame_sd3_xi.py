"""Shell game on the trained lengths (0-3 swaps): exact find and F1 against xi_min and xi_max, P_ctx vs P_{inf, ctx=h_t}.

    pixi run python scripts/plot_shellgame_sd3_xi.py

Reads <run>/eval_shellgame/v2_n0-3_k16/per_question.csv (scripts/eval_shellgame_sd3.py) and writes
figures/shellgame_recall/shellgame_sd3_xi.{png,pdf}. Episodes are grouped by their exact xi value (the timing is fixed,
so xi takes a few values); exact find is per episode, F1 pooled over the group's questions; bands = 95% bootstrap CI
over episodes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import MODEL_COLOURS as MC, MUTED, apply  # noqa: E402

OUT = ROOT / "figures/shellgame_recall"
MODELS = [  # run, colour, label, caption
    ("sg3_sd3fm_h8f16_s0", MC["P_ctx"], r"$P_{\mathrm{ctx}}$",
     "sg3_sd3fm_h8f16_s0, the last 8 real frames, 19.5k steps"),
    ("sg3_sd3fm_full_s0", MC["P_inf"], r"$P_{\infty,\,\mathrm{ctx}=h_t}$",
     "sg3_sd3fm_full_s0, every real frame of the context, 250k steps"),
]


def per_episode(q):
    q = q.assign(right=q.answer == q.ball_here, tp=q.answer & q.ball_here, fp=q.answer & ~q.ball_here,
                 fn=~q.answer & q.ball_here)
    return q.groupby("ep").agg(xi_min=("xi_min", "first"), xi_max=("xi_max", "first"), n_swaps=("n_swaps", "first"),
                               exact=("right", "all"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum")).reset_index()


def f1(e):
    tp, fp, fn = e.tp.sum(), e.fp.sum(), e.fn.sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def boot(e, stat, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.percentile([stat(e.iloc[r.integers(0, len(e), len(e))]) for _ in range(n)], [2.5, 97.5])


def main():
    dd = {}
    for run, *_ in MODELS:
        q = pd.read_csv(ROOT / "logdir/sd3fm" / run / "eval_shellgame/v2_n0-3_k16/per_question.csv")
        dd[run] = per_episode(q)
    apply()
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True)
    stats = [("exact find (all 3 cups right)", lambda e: e.exact.mean()), ("F1 on “ball”", f1)]
    for i, (name, stat) in enumerate(stats):
        for j, xi in enumerate(["xi_min", "xi_max"]):
            A = ax[i, j]
            for run, c, lab, _ in MODELS:
                e = dd[run]
                xs = sorted(e[xi].unique())
                y = [stat(e[e[xi] == x]) for x in xs]
                lo, hi = np.array([boot(e[e[xi] == x], stat) for x in xs]).T
                A.fill_between(xs, lo, hi, color=c, alpha=0.18, lw=0)
                A.plot(xs, y, "o-", color=c, lw=2, label=lab)
            if run == MODELS[-1][0]:
                for x in xs:
                    A.text(x, 0.03, "n=" + str(int((e[xi] == x).sum())), ha="center", va="bottom", fontsize=6.5, color=MUTED,
                           transform=A.get_xaxis_transform())
            sym = r"$\xi_{\min}$" if xi == "xi_min" else r"$\xi_{\max}$"
            A.set(ylim=(0, 1.02), xlabel=sym + " (frames, 20 Hz)" if i == 1 else None,
                  ylabel=name if j == 0 else None)
            if i == 0:
                A.set_title([r"(a) vs. $\xi_{\min}$ = recall $-$ last cue",
                             r"(b) vs. $\xi_{\max}$ = recall $-$ first cue"][j], fontsize=10)
    ax[0, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    t = fig.text(0.01, 1.0, "Shell game, trained lengths (0–3 swaps) on ", fontsize=11, ha="left", va="bottom")
    fig.canvas.draw()
    fig.text(t.get_window_extent().x1 / fig.bbox.width, 1.0, "cups-3", family="monospace", fontsize=10.5, ha="left",
             va="bottom")
    fig.tight_layout()
    n_ep = len(dd[MODELS[0][0]])
    fig.text(0.01, -0.01,
             f"Eval-v2 store, the {n_ep} episodes with 0–3 swaps (3, 9, 27, 64), 3 questions each. "
             + "; ".join(f"{lab} = {cap}" for _, _, lab, cap in MODELS)
             + ". Each model observes the real frames up to the last swap, then imagines each single-cup lift K = 16 "
             "times; the frozen ball detector reads the lifted cup on the decoded frames; answer ball iff at least 8 of 16 "
             "show it. Recall = the first scored lift frame; first cue = the first frame the ball is visible in the start "
             "reveal; last cue = the later of the last reveal frame showing the ball and the end of the last swap that moved "
             "the ball's cup. Episodes grouped by their exact " + r"$\xi$" + " (small grey numbers: episodes per point). "
             "Exact find per episode, F1 pooled over the group's questions; band: 95% bootstrap CI over episodes. "
             "Detector on the real frames through the SD3 VAE: 1.0.",
             fontsize=7.5, color=MUTED, wrap=True, va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"shellgame_sd3_xi.{ext}", bbox_inches="tight")
    print(OUT / "shellgame_sd3_xi.png")
    for run, *_ in MODELS:
        e = dd[run]
        print(run, f"exact {e.exact.mean():.3f} f1 {f1(e):.3f}",
              "| by xi_min", {int(x): round(e[e.xi_min == x].exact.mean(), 2) for x in sorted(e.xi_min.unique())},
              "| by xi_max", {int(x): round(e[e.xi_max == x].exact.mean(), 2) for x in sorted(e.xi_max.unique())})


if __name__ == "__main__":
    main()

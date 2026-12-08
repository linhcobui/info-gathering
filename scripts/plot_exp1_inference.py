"""Experiment 1, inference: how much the score improves after the model is shown evidence (an empty cup / earlier
tilts) before it imagines. P_ctx vs P_{ctx=h_t}, shell-game and unknown-com-bar.

    pixi run python scripts/plot_exp1_inference.py  -> figures/official_figs/exp1_inference_ctx_vs_ctxht.{png,pdf}

shell-game (infer store A, 240 episodes, 0-3 swaps, the ball is never shown): the start lifts one cup and shows it EMPTY,
then the cups are swapped; the model then imagines lifting each cup (16 rollouts). Before the empty lift the ball is
equally likely under every cup, so nothing separates the cup that will be shown empty from the true cup. Improvement =
p(ball) under the true cup - p(ball) under the cup shown empty (followed through the swaps), in percentage points;
unknown-com-bar (held-out episodes 4500-4999): tilt correct (|error| <= 5 deg) on probes with earlier tilts seen minus on
the episode's first probe (no tilt seen yet), paired within each episode (404 episodes that have both).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import FAINT, INK, MODEL_COLOURS as MC, MUTED, apply  # noqa: E402
from plot_axes import TOL, ci, og_load, per_ep  # noqa: E402

OUT = ROOT / "figures/official_figs"
from exp_models import caption_models, line_style, models_for  # noqa: E402


def sg_gain(run, suf):
    """Exact find (%) after vs before a second empty cup is shown right before imagining, paired per episode: before =
    infer A (only the start lift showed an empty cup; 3 cups asked), after = infer B whose end lift is empty (a second
    cup shown empty, ball location now fixed; the 2 other cups asked). The 120 A episodes whose root B episode has an
    empty end lift."""
    import zarr
    D = ROOT / "logdir/sd3fm" / run / "eval_shellgame"
    if not all((D / f"infer_{x}_k16{suf}" / "per_question.csv").exists() for x in ("a", "b")):
        return None                                                        # skipped until its evals exist
    a, b = (pd.read_csv(D / f"infer_{x}_k16{suf}" / "per_question.csv") for x in ("a", "b"))
    ea = a.assign(r=a.answer == a.ball_here).groupby("ep").r.all()
    eb = b.assign(r=b.answer == b.ball_here).groupby("ep").agg(r=("r", "all"), case=("case", "first"))
    # each A episode i is the shared prefix of B episodes 2i and 2i + 1 (the two possible end lifts); exactly one of them
    # is the "inferred" case (end lift empty). Pair A i with THAT one (fixed 2026-11-24: the old pairing used only
    # B 2i, i.e. kept the 120 A episodes whose inferred B happened to be the even one, the lower-numbered end cup).
    root = zarr.open_group(ROOT / "data/shellgame_infer.zarr", mode="r")["a/episode"][:]
    pairs = []
    for i in ea.index:
        inf_b = [bb for bb in (root[i], root[i] + 1) if bb in eb.index and eb.case[bb] == 0]
        if len(inf_b) == 1:
            pairs.append((float(ea[i]), float(eb.r[inf_b[0]])))
    bef, aft = np.array(pairs).T
    return 100 * bef, 100 * aft


def og_gain(run):
    if og_load(run, "first") is None or og_load(run, "heldout") is None:
        return None
    f = per_ep(og_load(run, "first")).set_index("unit").y
    later = per_ep(og_load(run, "heldout")).set_index("unit").y
    both = later.index.intersection(f.index)
    return 100 * f[both].values, 100 * later[both].values


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp1", help="experiment set in scripts/exp_models.py (exp1, h2, ...)")
    ap.add_argument("--envs", default="sg,og", help="panels to draw, comma list of sg / og")
    args = ap.parse_args()
    exp, ENVS_ON = args.exp, args.envs.split(",")
    MODELS, SUFFIX = models_for(exp)
    if ENVS_ON != ["sg", "og"]:
        SUFFIX += "_" + "_".join(ENVS_ON)
    apply(font_size=12)
    rows = []
    PANELS = [p_ for p_ in [("sg", "shell-game", "exact find (%)"),
                            ("og", "unknown-com-bar", f"tilt within {TOL:.0f}" + r"$^\circ$ (%)")] if p_[0] in ENVS_ON]
    fig, axs = plt.subplots(1, len(PANELS), figsize=(max(7 * len(PANELS), 8), 6.6), squeeze=False)
    axs = axs[0]
    for ax, (env, title, ylab) in zip(axs, PANELS):
        ents = [(lab, col) + g for k, lab, col, dcr, sgr, ogr in MODELS if env != "sg" or sgr     # trained on the env
                for g in [sg_gain(*sgr) if env == "sg" else og_gain(ogr)] if g is not None]  # and evaluated
        labels = []
        for j, (lab, col, bef, aft) in enumerate(ents):
            dx = (j - (len(ents) - 1) / 2) * 0.05
            x = np.array([0 + dx, 1 + dx])
            v = np.array([bef.mean(), aft.mean()])
            ideal = lab == "ideal observer"
            ax.plot(x, v, line_style(lab), color=col, lw=3.5, ms=11, label=lab, zorder=3)
            d = aft - bef
            dl, dh = ci(d) if not ideal else (np.nan, np.nan)
            labels.append((v[1], x[1], f"$\\Delta$ {d.mean():+.1f}", col if not ideal else MUTED))
            rows.append(dict(env=env, model=lab, before=v[0], after=v[1], delta=d.mean(), lo=dl, hi=dh, n=len(d)))
        items = sorted(labels)
        ys = [items[0][0]]
        for it in items[1:]:
            ys.append(max(it[0], ys[-1] + 6))
        for (vi, xi, txt, c), yl in zip(items, ys):
            ax.text(xi + 0.09, yl, txt, ha="left", va="center", fontsize=17, color=c)
        ax.set_xticks([0, 1], ["before", "after"], fontsize=18, fontweight="bold")
        ax.tick_params(axis="x", pad=8, length=0)
        ax.tick_params(axis="y", labelsize=14)
        ax.set(ylim=(0, 100), xlim=(-0.35, 1.6))
        ax.set_ylabel(ylab, fontsize=17, fontweight="bold")
        ax.annotate("", xy=(1.04, 1.0), xytext=(1.04, 0.62), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8, mutation_scale=16))
        ax.text(1.06, 0.81, "better", transform=ax.transAxes, rotation=90, ha="left", va="center", fontsize=15,
                color=MUTED)
        ax.set_title(title, family="monospace", fontsize=26, pad=16)
    hl = {}
    for a in axs:
        for h_, l_ in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    order = [m[1] for m in MODELS if m[1] in hl]                       # legend in the experiment's model order
    h, l = [hl[x] for x in order], order
    if len(PANELS) == 1:              # one panel: heading on top, legend in two columns below it (no overlap)
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, fontsize=17, frameon=False,
                   handlelength=2.0, columnspacing=1.2)
        fig.text(0.03, 1.24, "Inference", fontsize=42, ha="left", va="center")
    else:
        fig.legend(h, l, loc="center right", bbox_to_anchor=(0.98, 1.07), ncol=len(h), fontsize=32 if len(h) <= 3 else 24 if len(h) == 4 else 20, frameon=False,
                   handlelength=2.4 if len(h) <= 3 else 1.8, columnspacing=1.6 if len(h) <= 3 else 1.2)
        fig.text(0.03, 1.07, "Inference", fontsize=42, ha="left", va="center")
    fig.tight_layout()
    fig.text(0.01, -0.02,
             "Higher is better (grey arrow). Points: mean score before and after the evidence is shown before imagining, "
             "same episodes; " + r"$\Delta$" + " = after $-$ before "
             "(percentage points, paired per episode). "
             "shell-game (infer store, ball never shown, 0-3 swaps, 16 rollouts per cup, exact find = every asked cup's "
             "answer right): before = one cup was shown empty at the start, then swaps, 3 cups asked; after = the same "
             "episode with a second cup lifted and shown empty right before imagining, so the ball's cup is determined, "
             "the 2 remaining cups asked (all 240 episodes; each paired with its one 'inferred' end lift). unknown-com-bar: held-out episodes 4500-4999 with a first and a later probe "
             "(404): tilt within " + f"{TOL:.0f}" + r"$^\circ$" + " on probes with earlier tilts seen (mean per episode) "
             "minus on the first probe (no tilt seen yet); 4 draws per probe. " + caption_models(exp), fontsize=11, color=MUTED, wrap=True, va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{exp}_inference_{SUFFIX}.{ext}", bbox_inches="tight")
    pd.DataFrame(rows).to_csv(OUT / f"{exp}_inference_{SUFFIX}.csv", index=False)
    print(OUT / f"{exp}_inference_{SUFFIX}.png")
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    main()

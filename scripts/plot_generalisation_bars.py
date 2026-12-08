"""Generalisation as paired columns (talk figure, user 2026-11-30): per model one darker column (seen) and one lighter
column (unseen), shell game.

    pixi run python scripts/plot_generalisation_bars.py [--exp latent]

Same data and split as plot_exp1_generalisation.py: eval v2 (0-4 swaps, no added waits, the start shows the ball,
16 rollouts per cup); seen = the episode's (ball start, swap order) is in the model's training set (all 0-3-swap
orders + 8 of 81 four-swap orders: 109 episodes), unseen = it is not (58 four-swap episodes). Score = exact find
(every cup's answer right; ball iff >= 8 of 16 rollouts show it), % of episodes. Names = exp_models.PRES_NAMES.
Output figures/official_figs/<exp>_generalisation_bars_sg.{png,pdf,csv}.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from exp_models import EXPERIMENTS, MODELS, PRES_NAMES  # noqa: E402
from figure_style import MUTED, apply  # noqa: E402
from plot_axes import sg_dir, sg_episodes, sg_seen_sequences  # noqa: E402


COLOUR = {"gen_minI": {"reward_p": "#ff9500", "mi_batch": "#740cad"}, "inf_latent": {"mi_batch": "#740cad"}, "inf_latent3": {"mi_batch_mc": "#740cad"}}   # per-chart colours (user 2026-12-01)


def _one(g):
    p, t = g.p_hat.values, g.ball_here.values.astype(bool)
    return p[t].sum() / p.sum() if p.sum() > 0 else 1 / 3


def belief_on_true(run, suf, store="infer"):
    """(before, after) per-episode share of the K rollouts' ball sightings on the true cup (normalised over the 3
    cups; 1/3 if no rollout shows a ball). store "infer": before = infer_nolift, after = infer_a (0-3 swaps);
    "infer4u": one store of unseen 4-swap orders split by its `kind` array (0 no lift, 1 one empty cup shown).
    None if an eval is missing."""
    D = ROOT / "logdir/sd3fm" / run / "eval_shellgame"
    if store == "infer4u":
        f = D / f"infer4u_k16{suf}" / "per_question.csv"
        if not f.exists():
            return None
        b = pd.read_csv(f).groupby("ep").apply(_one)
        kind = zarr.open_group(str(ROOT / "data/shellgame_infer4u.zarr"), mode="r")["kind"][:]
        return b[kind[b.index] == 0].values, b[kind[b.index] == 1].values
    fs = [D / f"{st}_k16{suf}" / "per_question.csv" for st in ("infer_nolift", "infer_a")]
    if not all(f.exists() for f in fs):
        return None
    return tuple(pd.read_csv(f).groupby("ep").apply(_one).values for f in fs)


def belief_three(run, suf):
    """(none, one, two) per-episode belief on the true cup, 0-3 swaps, ball never shown: infer_nolift (nothing shown,
    Bayes 1/3), infer_a (start lift shows one cup empty, Bayes 1/2), infer_b case 0 (+ a real end lift of a second cup,
    also empty: the ball's cup is determined, Bayes 1; the 2 cups other than the start-empty one are asked, so the
    belief is normalised over those 2). None if an eval is missing."""
    D = ROOT / "logdir/sd3fm" / run / "eval_shellgame"
    fs = [D / f"{st}_k16{suf}" / "per_question.csv" for st in ("infer_nolift", "infer_a", "infer_b")]
    if not all(f.exists() for f in fs):
        return None
    out = []
    for f in fs:
        d = pd.read_csv(f)
        if "infer_b" in str(f):
            d = d[d.case == 0]
        out.append(d.groupby("ep").apply(_one).values)
    return tuple(out)


def lighter(c, f=0.55):
    return tuple(1 - (1 - x) * (1 - f) for x in to_rgb(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="latent")
    ap.add_argument("--axis", choices=["generalisation", "inference", "inference_cal", "inference_3"], default="generalisation")
    ap.add_argument("--cal-store", choices=["infer", "infer4u"], default="infer",
                    help="inference_cal: 0-3 swaps (infer_nolift / infer_a) or unseen 4-swap orders (infer4u)")
    a = ap.parse_args()
    keys, suffix = EXPERIMENTS[a.exp]
    seen_seq = sg_seen_sequences()
    rows = []
    SIDES = {"generalisation": ("seen", "unseen"), "inference_3": ("none", "one", "two")}.get(a.axis, ("before", "after"))
    if a.axis == "inference_3":
        for k in list(keys):
            v = belief_three(*MODELS[k]["sg"])
            if v is None:
                print("no infer_nolift / infer_a / infer_b evals yet:", k)
                keys = [x for x in keys if x != k]
                continue
            for side, x in zip(SIDES, v):
                rows.append(dict(model=k, name=PRES_NAMES.get(k, k), side=side, n=len(x), y=100 * float(np.mean(x))))
    if a.axis == "inference_cal":
        for k in list(keys):
            v = belief_on_true(*MODELS[k]["sg"], a.cal_store)
            if v is None:
                print("no infer_nolift / infer_a evals yet:", k)
                keys = [x for x in keys if x != k]
                continue
            for side, x in zip(SIDES, v):
                rows.append(dict(model=k, name=PRES_NAMES.get(k, k), side=side, n=len(x), y=100 * float(np.mean(x))))
    if a.axis == "inference":
        from plot_exp1_inference import sg_gain
        for k in list(keys):
            g = sg_gain(*MODELS[k]["sg"])
            if g is None:
                print("no infer evals yet:", k)
                keys = [x for x in keys if x != k]
                continue
            for side, v in zip(SIDES, g):
                rows.append(dict(model=k, name=PRES_NAMES.get(k, k), side=side, n=len(v), y=float(np.mean(v))))
    for k in (keys if a.axis == "generalisation" else []):
        run, suf = MODELS[k]["sg"]
        f = sg_dir(run, suf, "v2")
        if not f.exists():                          # eval v2 0-10 run: its episodes 0-166 are the 0-4 store's
            f = sg_dir(run, suf, "v2_n0-10")
        e = sg_episodes(pd.read_csv(f))
        e = e[e.n_swaps <= 4]
        own = run.startswith("sg04s")
        seen = np.array([seen_seq[u] if own else n <= 3 for u, n in zip(e.unit, e.n_swaps)])
        for side, m in (("seen", seen), ("unseen", ~seen)):
            rows.append(dict(model=k, name=PRES_NAMES.get(k, k), side=side, n=int(m.sum()), y=100 * e.y[m].mean()))
    df = pd.DataFrame(rows)

    apply(font_size=12)
    fig, ax = plt.subplots(figsize=(max(12, min(3 * len(keys) + 3, 19)), 6.6))   # >= 12 in: legend clears the heading
    W = 0.76 / len(SIDES)
    SHADE = (0, 0.55) if len(SIDES) == 2 else (0, 0.4, 0.7)
    BAYES = {"inference_3": (100 / 3, 50, 100), "inference_cal": (100 / 3, 50)}.get(a.axis)
    for i, k in enumerate(keys):
        col = COLOUR.get(a.exp, {}).get(k, MODELS[k]["colour"])
        for j, side in enumerate(SIDES):
            c = lighter(col, SHADE[j]) if SHADE[j] else col
            y = df[(df.model == k) & (df.side == side)].y.item()
            x = i + (j - (len(SIDES) - 1) / 2) * W
            ax.bar(x, y, W * 0.94, color=c, edgecolor="none", zorder=2)
            ty = y + 1.5
            if BAYES and a.axis == "inference_3":
                b = BAYES[j]
                ax.plot([x - W * 0.47, x + W * 0.47], [b, b], ls=(0, (4, 2.5)), lw=2.2, color="#222222", zorder=3)
                if -9 < y - b < 4:
                    ty = max(y, b) + 1.5
            ax.text(x, ty, f"{y:.0f}", ha="center", va="bottom", fontsize=16 if len(keys) * len(SIDES) <= 12 else 12, color=col)
    import textwrap
    names = ["\n".join(textwrap.wrap(PRES_NAMES.get(k, k), 24 if len(keys) > 5 else 30, break_on_hyphens=False))
             for k in keys]
    ax.set_xticks(range(len(keys)), names, fontsize=15)
    ax.set(ylim=(0, 112 if a.axis == "inference_3" else 108))
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("belief on the true cup (%)" if a.axis.startswith("inference_") else "exact find (%)", fontsize=17,
                  fontweight="bold")
    ax.tick_params(axis="y", labelsize=14)
    ax.tick_params(axis="x", length=0)
    ax.set_title("shell-game", family="monospace", fontsize=26, pad=20)
    grey = "#6e6e6e"
    LEG = {"generalisation": ("seen swap orders", "unseen swap orders"),
           "inference": ("before: one cup shown empty", "after: a second cup shown empty"),
           "inference_cal": ("before: nothing shown", "after: one cup shown empty"),
           "inference_3": ("no cup shown", "one cup shown empty", "two cups shown empty")}[a.axis]
    from matplotlib.lines import Line2D
    hs = [Patch(color=lighter(grey, SHADE[j]) if SHADE[j] else grey, label=LEG[j]) for j in range(len(SIDES))]
    if a.axis == "inference_3":
        hs.append(Line2D([], [], ls=(0, (4, 2.5)), lw=2.2, color="#222222", label="Bayes-optimal"))
    fig.legend(handles=hs,
               loc="center right", bbox_to_anchor=(0.98, 1.04), ncol=2 if len(hs) > 3 else len(hs), frameon=False,
               fontsize=22 if len(keys) > 3 else (14 if len(hs) > 2 else 17), handlelength=1.6, columnspacing=1.2)
    fig.text(0.03, 1.04, {"inference_cal": "Inference", "inference_3": "Inference"}.get(a.axis, a.axis.capitalize()), fontsize=42, ha="left", va="center")
    n_s, n_u = df[df.side == SIDES[0]].n.iloc[0], df[df.side == SIDES[1]].n.iloc[0]
    fig.tight_layout()
    if a.axis == "inference_3":
        n3 = [df[df.side == s_].n.iloc[0] for s_ in SIDES]
        fig.text(0.01, -0.02, f"Shell game, 0-3 swaps, the ball is never shown. No cup shown: no cup is lifted at the "
                 f"start ({n3[0]} episodes; this no-lift start never occurs in training). One cup shown empty: the start "
                 f"lift shows one cup empty ({n3[1]} episodes). Two cups shown empty: the same, plus, after the swaps, a "
                 f"real lift of a second cup that is also empty, so the ball's cup is determined ({n3[2]} episodes). The "
                 f"model then imagines lifting each asked cup 16 times; belief = share of rollouts showing the ball under "
                 f"each cup, normalised over the asked cups (3; 2 in the last case: the start-empty cup is not asked); "
                 f"score = belief on the true cup, mean over episodes. Dashed = Bayes-optimal belief from what was shown "
                 f"(1/3, 1/2, 1).", fontsize=11, color=MUTED, wrap=True, va="top")
    elif a.axis == "inference_cal":
        sw = "4 swaps in an order never trained on" if a.cal_store == "infer4u" else "0-3 swaps"
        fig.text(0.01, -0.02, f"Shell game, {sw}, the ball is never shown. Darker column = before: no cup is lifted at "
                 f"the start (nothing shown; ideal 33%; this no-lift start never occurs in training). Lighter column = "
                 f"after: the same swaps, but the start lift shows one cup EMPTY (ideal 50%: the ball is under one of the "
                 f"other two). The model then imagines lifting each cup 16 times; its belief = share of rollouts showing "
                 f"the ball under each cup, normalised over the 3 cups; score = belief on the true cup = the chance that "
                 f"one imagined guess finds the ball. {n_s} / {n_u} episodes (every (ball start, swap order) / x the 2 "
                 f"empty cups).", fontsize=11, color=MUTED, wrap=True, va="top")
    elif a.axis == "inference":
        fig.text(0.01, -0.02, f"Infer store, 0-3 swaps, the ball is never shown. Darker column = before: the start lift "
                 f"shows one cup EMPTY, then the cups swap; the model imagines lifting each of the 3 cups. Lighter column "
                 f"= after: the same episode, but right before imagining a second cup is lifted and shown empty, so the "
                 f"ball's cup is now determined (2 cups asked). {n_s} paired episodes. Exact find = every asked cup's "
                 f"answer right (ball iff >= 8 of 16 imagined lifts show it), % of episodes. Before, the ball can be "
                 f"under either cup not shown empty, so it cannot be known for sure; after, it can.",
                 fontsize=11, color=MUTED, wrap=True, va="top")
    else:
        fig.text(0.01, -0.02, f"Darker column = seen: the (ball start, swap order) is in the model's training set ({n_s} "
             f"eval-v2 episodes: every 0-3-swap order + the trained four-swap orders); lighter column = unseen: four-swap "
             f"orders never trained on ({n_u} episodes), so unseen is also one swap longer on average. No added waits. "
             f"Exact find = every cup's answer right (ball iff >= 8 of 16 imagined lifts show it), % of episodes.",
             fontsize=11, color=MUTED, wrap=True, va="top")
    tag = "_4u" if a.axis == "inference_cal" and a.cal_store == "infer4u" else ""
    out = ROOT / "figures/official_figs" / f"{a.exp}_{a.axis}{tag}_bars_sg"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    df.to_csv(f"{out}.csv", index=False)
    print(f"{out}.png")
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

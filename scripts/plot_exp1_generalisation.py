"""Experiment 1, generalisation: P_ctx vs P_{ctx=h_t} on seen vs unseen trajectories, one column chart per env.

    pixi run python scripts/plot_exp1_generalisation.py  -> figures/official_figs/exp1_generalisation_ctx_vs_ctxht.{png,pdf}

Same scores as the temporal-recall figure (scripts/plot_exp1_recall.py), per episode, in %:
  cube-drawer      seen = training episodes 0-499, unseen = held-out 4500-4999; drawer contents s imagined right
  shell-game       eval v2 (0-4 swaps): seen = the episode's (ball start, swap sequence) is in the model's training set,
                   unseen = it is not; exact find
  unknown-com-bar  seen = training episodes 0-499, unseen = held-out 4500-4999; tilt correct (each episode = mean over
                   its probes that have an earlier probe)
Points: mean over episodes.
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
from figure_style import INK, MODEL_COLOURS as MC, MUTED, apply  # noqa: E402
from plot_axes import TOL, ci, dc_first_cue, dc_load, og_load, per_ep, sg_dir, sg_episodes, sg_seen_sequences  # noqa: E402

OUT = ROOT / "figures/official_figs"
from exp_models import MODELS as MODEL_DEFS, caption_models, line_style, models_for  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp1", help="experiment set in scripts/exp_models.py (exp1, h2, ...)")
    ap.add_argument("--envs", default="dc,sg,og", help="panels to draw, comma list of dc / sg / og")
    ap.add_argument("--og-metric", choices=["within", "mae"], default="within",
                    help="CoM bar score: within = tilt within TOL (%%, higher better); mae = mean absolute tilt error "
                         "(degrees, lower better; user 2026-12-02: the 5-degree threshold flatters all-or-nothing models)")
    args = ap.parse_args()
    MAE = args.og_metric == "mae"
    exp, ENVS_ON = args.exp, args.envs.split(",")
    MODELS, SUFFIX = models_for(exp)
    fc = dc_first_cue()
    seen_seq = sg_seen_sequences()
    data = {}
    for k, lab, col, dcr, sgr, ogr in MODELS:
        sg = None
        f_ = sg_dir(sgr[0], sgr[1], "v2") if sgr else None
        if f_ is not None and not f_.exists():          # eval v2 0-10 run: its episodes 0-166 are the 0-4 store's, row for row
            f_ = sg_dir(sgr[0], sgr[1], "v2_n0-10")
        if f_ is not None and f_.exists():                                 # skipped until its eval exists
            e = sg_episodes(pd.read_csv(f_))
            e = e[e.n_swaps <= 4]
            own = sgr[0].startswith("sg04s")                               # sg3 was trained on 0-3 swaps only
            seen = np.array([seen_seq[u] if own else n <= 3 for u, n in zip(e.unit, e.n_swaps)])
            sg = (e[seen], e[~seen])
        dc = (dc_load(dcr, "seen", fc), dc_load(dcr, "heldout", fc)) if dcr else (None, None)
        col = "err" if MAE else "y"
        og = (per_ep(og_load(ogr, "seen"), col), per_ep(og_load(ogr, "heldout"), col)) if ogr else (None, None)
        ext = MODEL_DEFS[k].get("og_ext", {}).get("mae" if MAE else "within")
        if ext is not None:                          # summary numbers only (evaluated elsewhere): one point per group
            sc_ = 1.0 if MAE else 0.01
            og = tuple(pd.DataFrame(dict(unit=[0], y=[v * sc_])) for v in ext)
        data[k] = dict(dc=None if any(x is None for x in dc) else dc, sg=sg,
                       og=None if any(x is None for x in og) else og)   # None: not evaluated yet
    OG_TOP = 30.0                                                          # mae y-axis top (degrees)
    apply(font_size=12)
    fig, axs = plt.subplots(1, len(ENVS_ON), figsize=(max(6 * len(ENVS_ON), 8), 6.6))
    axs = np.atleast_1d(axs)
    YL = {"dc": "drawer contents exact (%)", "sg": "exact find (%)",
          "og": "mean tilt error ($^\\circ$)" if MAE else f"tilt within {TOL:.0f}$^\\circ$ (%)"}
    TITLE = {"dc": "cube-drawer", "sg": "shell-game", "og": "unknown-com-bar"}
    w, rows = 0.36, []
    for ax, env in zip(axs, ENVS_ON):
        labels = []
        for j, (k, lab, col, *_) in enumerate(MODELS):
            if data[k][env] is None:                                       # not trained on this env
                continue
            dx = 0.0                                       # no dodge: every model at exactly seen / unseen (user 2026-11-18)
            pts = []
            sc = 1 if (MAE and env == "og") else 100
            for g, d in enumerate(data[k][env]):
                v = sc * d.y.mean()
                lo, hi = (sc * np.array(ci(d.y.values.astype(float))))
                pts.append((g + dx, v, lo, hi))
                rows.append(dict(env=env, model=k, group=("seen", "unseen")[g], n=len(d), y=v, lo=lo, hi=hi))
            x, v, lo, hi = map(np.array, zip(*pts))
            ax.plot(x, v, line_style(lab), color=col, lw=3.5, ms=11, label=lab, zorder=3)
            labels.append((col, x, v))
        for g in (0, 1):                                                   # value labels, spread apart if close
            items = sorted(((v[g], col, x[g]) for col, x, v in labels), key=lambda t: t[0])
            deg = MAE and env == "og"
            gap = 0.06 * (OG_TOP if deg else 100)
            ys = [items[0][0]]
            for vi, *_ in items[1:]:
                ys.append(max(vi, ys[-1] + gap))
            for (vi, col, xi), yl in zip(items, ys):
                ax.text(xi + (-0.09 if g == 0 else 0.09), yl, f"{vi:.1f}°" if deg else f"{vi:.0f}%",
                        ha="right" if g == 0 else "left", va="center", fontsize=17, color=col)
        ax.set_xticks([0, 1], ["seen", "unseen"], fontsize=18, fontweight="bold")
        ax.tick_params(axis="x", pad=8, length=0)
        ax.tick_params(axis="y", labelsize=14)
        down = MAE and env == "og"
        ax.set(ylim=(0, OG_TOP if down else 100), xlim=(-0.45, 1.45))
        ax.set_ylabel(YL[env], fontsize=17, fontweight="bold")
        ax.annotate("", xy=(1.04, 0.62 if down else 1.0), xytext=(1.04, 1.0 if down else 0.62), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8, mutation_scale=16))
        ax.text(1.06, 0.81, "better", transform=ax.transAxes, rotation=90, ha="left", va="center", fontsize=15,
                color=MUTED)
        ax.set_title(TITLE[env], family="monospace", fontsize=26, pad=16)
    hl = {}
    for a in axs:                                                          # every model, even if absent in a panel
        for h_, l_ in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    l = [m[1] for m in MODELS if m[1] in hl]
    h = [hl[x] for x in l]
    if len(ENVS_ON) == 1:          # one panel: heading on top, legend in two columns below it (no overlap)
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, fontsize=17, frameon=False,
                   handlelength=2.0, columnspacing=1.2)
        fig.text(0.03, 1.24, "Generalisation", fontsize=42, ha="left", va="center")
    else:
        fig.legend(h, l, loc="center right", bbox_to_anchor=(0.97, 1.07),
                   ncol=len(h) if (len(ENVS_ON) == 3 or len(h) <= 4) else 3,   # 5+ models, 2 panels: two rows
                   fontsize=(32 if len(h) <= 3 else 24 if len(h) == 4 else 20) if len(ENVS_ON) == 3
                   else (24 if len(h) <= 3 else 17 if len(h) == 4 else 14), frameon=False,
                   handlelength=2.4 if len(h) <= 3 else 1.8, columnspacing=2.0 if len(h) <= 3 else 1.2)
        fig.text(0.03, 1.07, "Generalisation", fontsize=42, ha="left", va="center")
    fig.tight_layout()
    fig.text(0.01, -0.02,
             ("Grey arrow right of each panel points to better (unknown-com-bar: LOWER error is better). " if MAE else
              "Higher is better (grey arrow right of each panel). ") + "Points: mean per-episode score on seen and unseen "
             "trajectories, joined per model. Same scoring as the temporal-recall figure. cube-drawer: seen = training "
             "episodes 0-499, unseen = held-out 4500-4999 (same play distribution, new episodes); s = all 4 drawer "
             "slots read right on the imagined first_open frame, 4 draws. shell-game: eval v2 (0-4 swaps, the start "
             "always shows the ball, 16 rollouts per cup, exact find = every cup's answer right); seen = the episode's "
             "(ball start, swap sequence) is in the model's training set (0-4-swap models: all 0-3 + 8 of the 81 "
             "four-swap sequences, seen 109 / unseen 58" + ("; " + r"$P_{\mathrm{ctx}=h_t}$" + " was trained on 0-3: seen 103 / "
             "unseen 64" if any(m[0] == "ctxht" for m in MODELS) else "") + "), so unseen is also harder by swap count. " + caption_models(exp) + (" unknown-com-bar: seen = training "
             "episodes 0-499, unseen = held-out 4500-4999; probes that have an earlier probe, each episode = mean over " +
             ("its probes, mean absolute tilt error in degrees (image tilt read by the tilt reader over the last 10 imagined "
             "hold frames, per draw |read - true| as line angles mod 180, mean over the 4 draws)." if MAE else "its probes, "
             "tilt within " + f"{TOL:.0f}" + r"$^\circ$" + " (tilt reader, last 10 imagined hold frames, 4 draws).") if "og" in ENVS_ON else ""), fontsize=11, color=MUTED, wrap=True, va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    if MAE:
        SUFFIX = SUFFIX + "_mae"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{exp}_generalisation_{SUFFIX}{'' if len(ENVS_ON) == 3 else '_' + '_'.join(ENVS_ON)}.{ext}", bbox_inches="tight")
    pd.DataFrame(rows).to_csv(OUT / f"{exp}_generalisation_{SUFFIX}{'' if len(ENVS_ON) == 3 else '_' + '_'.join(ENVS_ON)}.csv", index=False)
    print(OUT / f"{exp}_generalisation_{SUFFIX}{'' if len(ENVS_ON) == 3 else '_' + '_'.join(ENVS_ON)}.png")
    print(pd.DataFrame(rows).round(1).to_string())


if __name__ == "__main__":
    main()

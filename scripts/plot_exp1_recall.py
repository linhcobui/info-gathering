"""Experiment 1, temporal recall: P_ctx (8-frame context, no memory) vs P_{ctx=h_t} (the whole past as context).

    pixi run python scripts/plot_exp1_recall.py      -> figures/official_figs/exp1_recall_ctx_vs_ctxht.{png,pdf}

Three panels, y in %, points = equal-count groups of the scored units, band = 95% bootstrap CI over episodes:
  cube-drawer      x = xi = t_open - t_close (how long the drawer stayed shut); y = drawer contents s imagined right
                   (all 4 slots of the imagined first_open frame, slot reader), 500 held-out episodes, 4 draws each
  shell-game       one point per group, bottom axis xi_min, top axis xi_max of the same group (eval-wait store, 167
                   episodes, its 4 designed xi_min groups); y = exact find (ball drawn only under the right cup,
                   majority of 16 rollouts per cup)
  unknown-com-bar  x = xi_min = time since the previous probe's hold; y = tilt correct (|imagined - true image tilt|
                   <= 5 deg, tilt reader), 660 held-out probes in 404 episodes, each episode weighted once
Inputs: the recall-eval CSVs read by scripts/plot_axes.py.

--sg-split (user, 2026-11-17, H4): the shell-game panel becomes two panels, seen and unseen episodes of the eval-wait
store (seen = the episode's swap sequence is in that model's training set: train04s for sg04s runs, all 0-3-swap
sequences for sg3 runs). --xi-min-range LO,HI keeps only shell-game episodes with LO <= xi_min <= HI (and clips its groups to it).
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
from figure_style import MODEL_COLOURS as MC, MUTED, apply  # noqa: E402
from plot_axes import TOL, dc_first_cue, dc_load, og_load, sg_dir, sg_episodes  # noqa: E402

OUT = ROOT / "figures/official_figs"
from exp_models import caption_models, line_style, models_for  # noqa: E402


def binned(d, edges, n_boot=2000, seed=0):
    """Per group: median xi_min / xi_max, weighted mean y (weight w, default 1) and a 95% CI from resampling
    episodes (column ep) within the group."""
    d = d.assign(w=d.w if "w" in d else 1.0, ep=d.ep if "ep" in d else d.unit)
    b = np.clip(np.searchsorted(edges, d.xi_min, side="right") - 1, 0, len(edges) - 2)
    r = np.random.default_rng(seed)
    out = []
    for i in range(len(edges) - 1):
        g = d[b == i]
        per = g.groupby("ep").apply(lambda x: pd.Series(dict(yw=(x.y * x.w).sum(), w=x.w.sum())))
        yw, w = per.yw.values, per.w.values
        boot = [(lambda k: yw[k].sum() / w[k].sum())(r.integers(0, len(w), len(w))) for _ in range(n_boot)]
        out.append(dict(n=len(g), n_ep=len(per), xi_min=g.xi_min.median(), xi_max=g.xi_max.median(),
                        y=yw.sum() / w.sum(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
    return pd.DataFrame(out)


def chance_levels(ref):
    """Best guess WITHOUT memory, from what the 8 context frames show, fitted on TRAINING episodes and scored on the
    same held-out units as the models (per unit, so it can be binned like them; y in 0/1).
      cube-drawer      count the cubes left outside the drawer (visible); answer the most common drawer contents for
                       that count in training episodes 0-4499
      shell-game       nothing in the context gives the ball away: commit to one cup -> exact find 1/3
      unknown-com-bar  the grasp point along the bar (visible: gripper closed on the bar), signed by which bar end is on
                       the image's right; answer the image tilt that is right (within TOL) for the most training probes
                       (episodes 0-499) in the same grasp decile"""
    import json
    from collections import Counter
    import zarr
    from ogbar.tilt import CAM_X, angle_diff, quat_axis_x
    # cube-drawer
    g = zarr.open_group(ROOT / "data/drawercube_v3red_train.zarr", mode="r")
    L = [json.loads(line) for line in open(ROOT / "data/drawercube_v3red_train.zarr/episodes.jsonl")]
    starts = np.r_[0, g["episode_ends"][:-1]]
    idx = np.array([int(starts[e]) + L[e]["marks"]["first_open"] for e in range(4500)])
    content = g["content"].get_orthogonal_selection((idx,))[:, 0] + 1                  # (4500, 4) 0 empty, 1 red
    out = np.array([int(L[e]["outside"]) for e in range(4500)])
    mode = {o: Counter(map(tuple, content[out == o])).most_common(1)[0][0] for o in np.unique(out)}
    held = pd.read_csv(ROOT / "figures/drawercube_recall/recall_v3red.csv", dtype={"truth": str}).set_index("ep")
    dc = ref["dc"].assign(y=[float(tuple(int(c) for c in held.loc[e, "truth"].zfill(4)) == mode[int(held.loc[e, "outside"])])
                             for e in ref["dc"].unit])
    # shell game
    sg = ref["sg"].assign(y=1 / 3)
    # CoM bar
    G = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
    st = np.r_[0, G["episode_ends"][:-1]]
    D = ROOT / "figures/ogbar_recall"

    def grasp(d):
        i_ = (st[d.ep.values] + d.ctx_end.values)
        q = G["bar_quat"].get_orthogonal_selection((i_,)).astype(np.float64)
        return G["grasp_offset_s"].get_orthogonal_selection((i_,)) * np.sign(quat_axis_x(q) @ CAM_X)
    tr = pd.concat([pd.read_csv(D / sub / "recall_ogv4_sd3fm_h8f16_s0.csv") for sub in ("seen", "seen_b")])
    hd = pd.read_csv(D / "recall_ogv4_sd3fm_h8f16_s0.csv")
    xt, xh = grasp(tr), grasp(hd)
    edges = np.quantile(xt, np.linspace(0, 1, 11))
    bt, bh = (np.clip(np.searchsorted(edges, x) - 1, 0, 9) for x in (xt, xh))
    grid = np.arange(-90, 90, 0.5)
    best = {b: grid[np.argmax([np.mean(np.abs(angle_diff(c, tr.truth_deg.values[bt == b])) <= TOL) for c in grid])]
            for b in range(10)}
    hit = (np.abs(angle_diff(np.array([best[b] for b in bh]), hd.truth_deg.values)) <= TOL).astype(float)
    assert (hd.ep.values == ref["og"].ep.values).all()
    og = ref["og"].assign(y=hit)
    tot = lambda d: 100 * (d.y * d.get("w", 1)).sum() / (d.get("w", 1) * np.ones(len(d))).sum()
    txt = (f"cube-drawer: count the cubes left outside the drawer, answer the most common drawer for that count, "
           f"{tot(dc):.1f}%; shell-game: commit to one cup, 33.3%; CoM bar: from the visible grasp point (10 bins), "
           f"answer the most common tilt for it, {tot(og):.1f}%")
    return dict(dc=dc, sg=sg, og=og), txt


def wait_seen_sequences():
    """Eval-wait store episode -> its swap sequence is one of the train04s training sequences."""
    import yaml
    import zarr
    from info_gathering.shellgame import allowed_sequences
    cfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
    seen = {tuple(map(tuple, q)) for n in range(int(cfg["max_swaps"]) + 1)
            for q in allowed_sequences(n, cfg.get("swap_subset"))}
    z = zarr.open_group(ROOT / "data/shellgame_eval_wait04.zarr", mode="r")
    pairs, ns = z["swap_pairs"][:], z["n_swaps"][:]
    return {e: tuple(tuple(int(x) for x in p) for p in pairs[e][:ns[e]]) in seen for e in range(len(ns))}


NOWAIT = ("v2", "nowait4u", "wait4u_short")                 # shell-game stores with no added waits (xi_min = swap timing only)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp1", help="experiment set in scripts/exp_models.py (exp1, h2, ...)")
    ap.add_argument("--envs", default="dc,sg,og", help="panels to draw, comma list of dc / dcn / sg / og "
                    "(dcn = cube-drawer, number of cubes in the imagined drawer right)")
    ap.add_argument("--sg-split", action="store_true", help="shell game: one panel for seen, one for unseen episodes")
    ap.add_argument("--sg-store", choices=["wait04", "wait4u", "wait4s", "v2", "nowait4u", "wait4u_short"], default="wait04", help="shell-game eval-wait store; "
                    "wait4u = every unseen 4-swap order x 2 start lifts, 438 episodes, all unseen (with --sg-split)")
    ap.add_argument("--sg-side", choices=["both", "seen", "unseen"], default="both",
                    help="with --sg-split: draw only this side's panel")
    ap.add_argument("--xi-min-range", default=None, help="LO,HI: keep only units with LO <= xi_min <= HI")
    ap.add_argument("--sg-lifts", action="store_true", help="with --sg-split: seen / unseen = the real-end-lift stores "
                    "lifts_seen (training episodes) / lifts_unseen (unseen 4-swap orders), scripts/build_shellgame_lift_stores.py")
    ap.add_argument("--dc-which", choices=["heldout", "seen"], default="heldout", help="cube-drawer episodes: held-out "
                    "4500-4999, or seen = training episodes 0-499 (figures/drawercube_recall/seen + seen_b; 2026-11-25)")
    ap.add_argument("--og-which", choices=["heldout", "seen"], default="heldout", help="CoM bar episodes: held-out "
                    "4500-4999, or seen = training episodes 0-499 (figures/ogbar_recall/seen + seen_b; 2026-11-25)")
    ap.add_argument("--ctx-on-top", action="store_true", help="draw No memory last and thinner (when it coincides "
                    "with another line)")
    ap.add_argument("--pres", action="store_true", help="plain model names for talks (exp_models.PRES_NAMES), "
                    "files get _pres")
    args = ap.parse_args()
    exp, ENVS_ON = args.exp, args.envs.split(",")
    XR = tuple(float(v) for v in args.xi_min_range.split(",")) if args.xi_min_range else None
    if args.sg_split:
        sides = ["sg_seen", "sg_unseen"] if args.sg_side == "both" else [f"sg_{args.sg_side}"]
        ENVS_ON = [p for e in ENVS_ON for p in (sides if e == "sg" else [e])]
    MODELS, SUFFIX = models_for(exp, args.pres)
    fc = dc_first_cue()
    data = {}
    seen_of = wait_seen_sequences() if args.sg_split else None
    for k, lab, col, dcr, sgr, ogr in MODELS:
        f = sg_dir(sgr[0], sgr[1], args.sg_store.replace("_short", "")) if sgr else None
        sg = sg_episodes(pd.read_csv(f)) if f is not None and f.exists() else None
        if sg is not None and args.sg_store == "wait4u_short":            # only the xi range of training
            sg = sg[sg.xi_min <= 26]
        data[k] = dict(dc=dc_load(dcr, args.dc_which, fc) if dcr else None, sg=sg, og=og_load(ogr, args.og_which) if ogr else None)
        data[k]["dcn"] = data[k]["dc"].assign(y=data[k]["dc"].y_count) if data[k]["dc"] is not None else None
        if args.sg_lifts and sgr:                                          # real trajectories: one store per panel
            own = sgr[0].startswith("sg04s")
            for side in ("seen", "unseen"):
                f2 = sg_dir(sgr[0], sgr[1], f"lifts_{side}")
                d = sg_episodes(pd.read_csv(f2)) if f2.exists() else None
                if d is not None and side == "seen" and not own:           # sg3 runs trained on 0-3 swaps only
                    d = d[d.n_swaps <= 3]
                data[k][f"sg_{side}"] = d
        elif args.sg_split and sg is not None and args.sg_store in ("wait4u", "nowait4u", "wait4u_short"):   # every episode is unseen
            data[k]["sg_seen"], data[k]["sg_unseen"] = sg.iloc[:0], sg
        elif args.sg_split and sg is not None and args.sg_store == "v2":      # eval v2, no waits (trained range)
            from plot_axes import sg_seen_sequences
            sv = sg_seen_sequences()
            seen = np.array([sv[u] if sgr[0].startswith("sg04s") else n <= 3 for u, n in zip(sg.unit, sg.n_swaps)])
            data[k]["sg_seen"], data[k]["sg_unseen"] = sg[seen], sg[~seen]
        elif args.sg_split and sg is not None and args.sg_store == "wait4s":   # every episode is seen
            data[k]["sg_seen"], data[k]["sg_unseen"] = sg, sg.iloc[:0]
        elif args.sg_split and sg is not None:
            own = sgr[0].startswith("sg04s")                               # sg3 runs were trained on 0-3 swaps only
            seen = np.array([seen_of[u] if own else n <= 3 for u, n in zip(sg.unit, sg.n_swaps)])
            data[k]["sg_seen"], data[k]["sg_unseen"] = sg[seen], sg[~seen]
        if XR:
            for env in [e for e in data[k] if e.startswith("sg")]:          # the range is for the shell game only
                if data[k][env] is not None:
                    d = data[k][env]
                    data[k][env] = d[(d.xi_min >= XR[0]) & (d.xi_min <= XR[1])]
    apply(font_size=12)
    ncol = max(2, len(ENVS_ON))                                            # one env: keep the 2-panel size, right half blank
    fig, axs = plt.subplots(1, ncol, figsize=(max(15, 6 * ncol), 6.6))
    axs = np.atleast_1d(axs)
    for a in axs[len(ENVS_ON):]:
        a.axis("off")
    axs = axs[:len(ENVS_ON)]
    ref = data["ctx"] if "ctx" in data else data[MODELS[0][0]]           # sets the xi groups
    sg_edges = np.array([0, 14.5, 24.5, 34.5, 99]) if args.sg_store not in NOWAIT else np.array([4.5, 8.5, 14.5, 20.5, 26.5])
    if XR:                                                                 # the designed groups, clipped to the range
        sg_edges = np.r_[XR[0], sg_edges[(sg_edges > XR[0]) & (sg_edges < XR[1])], XR[1] + 1e-6]
    if args.sg_lifts:              # xi moves in swap-length steps (6 frames): one group per step (5/6, 11/12, ...)
        lo, hi = XR if XR else (5, 29)
        globals()["LIFT_EDGES"] = {side: np.arange(lo - 0.5, hi + 6, 6.0) for side in ("sg_seen", "sg_unseen")}
    edges = {"dc": np.quantile(ref["dc"].xi_min, np.linspace(0, 1, 6)) if ref["dc"] is not None else None,
             "dcn": np.quantile(ref["dc"].xi_min, np.linspace(0, 1, 6)) if ref["dc"] is not None else None,
             "sg": sg_edges, "sg_seen": globals().get("LIFT_EDGES", {}).get("sg_seen", sg_edges),
             "sg_unseen": globals().get("LIFT_EDGES", {}).get("sg_unseen", sg_edges),
             "og": np.quantile(ref["og"].xi_min, np.linspace(0, 1, 5)) if ref["og"] is not None else None}
    YL = {"dc": "drawer contents exact (%)", "dcn": "number of cubes right (%)", "sg": "exact find (%)", "sg_seen": "exact find (%)",
          "sg_unseen": "exact find (%)",
          "og": f"tilt within {TOL:.0f}$^\\circ$ (%)"}
    TITLE = {"dc": "cube-drawer" if "dcn" not in ENVS_ON else "cube-drawer: contents", "dcn": "cube-drawer: count", "sg": "shell-game", "og": "unknown-com-bar",
             "sg_seen": "shell-game: seen", "sg_unseen": "shell-game: unseen"}
    rows = []
    for ax, env in zip(axs, ENVS_ON):
        ref_t = None
        for k, lab, col, *_ in MODELS:
            if data[k].get(env) is None or len(data[k][env]) == 0:         # not trained / evaluated on this env
                continue
            t = binned(data[k][env], edges[env])
            if env.startswith("sg") and args.sg_store in NOWAIT:      # one swap step per group: plot at its nominal xi
                t = t.assign(xi_min=np.array([5, 11, 17, 23])[:len(t)])
            top_ = k == "ctx" and args.ctx_on_top  # no-memory baseline on top, thinner: visible where lines coincide
            ax.plot(t.xi_min, 100 * t.y, line_style(lab), color=col, lw=2.2 if top_ else 3.5, ms=6 if top_ else 9,
                    label=lab, zorder=5 if top_ else 2)
            rows += [dict(env=env, model=k, **r) for r in t.to_dict("records")]
            if ref_t is None or k == "ctx":
                ref_t = t
        ax.set(ylim=(0, 100))
        ax.set_ylabel(YL[env], fontsize=17, fontweight="bold")
        ax.tick_params(labelsize=14)
        ax.annotate("", xy=(1.04, 1.0), xytext=(1.04, 0.62), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8, mutation_scale=16))
        ax.text(1.06, 0.81, "better", transform=ax.transAxes, rotation=90, ha="left", va="center", fontsize=15,
                color=MUTED)
        ax.set_title(TITLE[env], family="monospace", fontsize=26, pad=50)
        if env.startswith("sg"):                                           # same group: xi_min below, xi_max above
            ax.set_xticks(ref_t.xi_min, [f"{v:.0f}" for v in ref_t.xi_min])
            ax.set_xlabel(r"$\xi_\min$ (frames, 20 Hz)", fontsize=17, fontweight="bold")
            if args.sg_store in NOWAIT:                                    # xi_max is the same for every group
                ax.set_xticks([5, 11, 17, 23], ["5", "11", "17", "23"])
                ax.set_xlim(2, 26)
                continue
            top = ax.secondary_xaxis("top")
            top.set_xticks(ref_t.xi_min, [f"{v:.0f}" for v in ref_t.xi_max])
            top.tick_params(labelsize=14)
            top.set_xlabel(r"$\xi_\max$ (frames, same episodes)", fontsize=16, fontweight="bold")
        else:
            ax.set_xlabel((r"$\xi$" if env in ("dc", "dcn") else r"$\xi_\min$") + " (frames, 20 Hz)", fontsize=17, fontweight="bold")
    hl = {}
    for a in axs:                                                          # every model, even if absent in a panel
        for h_, l_ in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    l = [m[1] for m in MODELS if m[1] in hl]
    h = [hl[x] for x in l]
    if len(ENVS_ON) == 1:                                                  # one panel: legend in the blank right half
        fig.legend(h, l, loc="center left", bbox_to_anchor=(0.56, 0.5), ncol=1, fontsize=24 if len(h) <= 4 else 21,
                   frameon=False, handlelength=2.2, labelspacing=1.0)
    else:
        fig.legend(h, l, loc="center right", bbox_to_anchor=(0.97, 1.07), ncol=2 if (len(ENVS_ON) <= 2 and len(h) > 3) else len(h), fontsize=(32 if len(h) <= 3 else 24 if len(h) == 4 else 20) if len(ENVS_ON) == 3 else (24 if len(h) <= 3 else 18),
                   frameon=False,
                   handlelength=2.8 if len(h) <= 3 else 1.8, columnspacing=2.5 if len(h) <= 3 else 1.2)
    fig.text(0.03, 1.07, "Temporal Recall", fontsize=42, ha="left", va="center")
    TAG = (("_sglifts" if args.sg_lifts else "_sgsplit" if args.sg_split else "")
           + (f"_{args.sg_side}" if args.sg_split and args.sg_side != "both" else "")
           + (f"_{args.sg_store}" if args.sg_store != "wait04" else "") + (f"_xi{XR[0]:.0f}-{XR[1]:.0f}" if XR else "")
           + ("_ogseen" if args.og_which == "seen" else "") + ("_dcseen" if args.dc_which == "seen" else "") + ("_pres" if args.pres else ""))
    fig.tight_layout()
    fig.text(0.01, -0.02,
             "Higher is better (grey arrow right of each panel). "
             + caption_models(exp, args.pres) + " Points: equal-count groups at their median " + r"$\xi$" + ". "
             + ("cube-drawer: " + ("500 held-out episodes (5 groups of 100), " if args.dc_which == "heldout" else
                                   "500 SEEN (training) episodes 0-499 (5 groups of 100), ") + r"$\xi$" + " = t_open $-$ t_close, 4 draws, "
                "s = the 4 drawer slots read by the slot reader on the imagined first_open frame (all 4 right). "
                if "dc" in ENVS_ON else "")
             + ("count = the number of cubes in the imagined drawer is right, wherever they sit (a draw with an "
                "unreadable slot counts as wrong). " if "dcn" in ENVS_ON else "")
             + ("shell-game: eval-wait store, 167 episodes with 0-4 swaps in its 4 designed groups (42/42/42/41); each "
                "point's " + r"$\xi_\min$" + " (bottom: since the ball's last move) and " + r"$\xi_\max$" + " (top: since "
                "the ball was revealed) belong to the same episodes; exact find = every cup's answer right (ball iff >= 8 "
                "of 16 rollouts show it). " if "sg" in ENVS_ON else "")
             + ("shell-game: eval-wait store (0-4 swaps, still frames inserted so " + r"$\xi$" + " varies), split into seen "
                "(the swap sequence is in that model's training set: all 0-3-swap orders and 8 of 81 four-swap orders; "
                + ("History of observations" if args.pres else r"$P_{\mathrm{ctx}=h_t}$") + " was trained on 0-3 swaps, so its seen = 0-3 swaps) and unseen episodes "
                "(four-swap); " + (f"only episodes with {XR[0]:.0f} <= " + r"$\xi_\min$" + f" <= {XR[1]:.0f}; " if XR else "")
                + "points = the store's designed " + r"$\xi$" + " groups at their median, " + r"$\xi_\min$" + " bottom (since the "
                "ball's last move), " + r"$\xi_\max$" + " top (since the ball was revealed); exact find = every cup's answer "
                "right (ball iff >= 8 of 16 rollouts show it). " if args.sg_split and not args.sg_lifts and args.sg_store == "wait04" else "")
             + ("shell-game, unseen: every (ball start, 4-swap order) whose order is not in training (219, all models "
                "here trained on 0-4 swaps with 8 of 81 four-swap orders), once with each start lift = 438 episodes, "
                "each with still frames added after the last swap so they spread evenly over 4 " + r"$\xi_\min$"
                + " bins (5-14, 15-24, 25-34, 35-44; ~110 episodes per point); " + r"$\xi_\min$" + " bottom (since the "
                "ball's last move), " + r"$\xi_\max$" + " top (since the ball was shown); exact find = every cup's answer "
                "right (ball iff >= 8 of 16 rollouts show it). " if args.sg_store == "wait4u" else "")
             + ("shell-game, seen: the 24 (ball start, 4-swap order) pairs whose order IS in training (8 of 81 orders), "
                "x both start lifts x 8 copies = 384 episodes (48 distinct, each copy with its own still wait after the last "
                "swap; waits never occur in training), spread evenly over 4 " + r"$\xi_\min$" + " bins (5-14, 15-24, "
                "25-34, 35-44; ~96 episodes per point); " + r"$\xi_\min$" + " bottom, " + r"$\xi_\max$" + " top; exact "
                "find = every cup's answer right (ball iff >= 8 of 16 rollouts show it). " if args.sg_store == "wait4s" else "")
             + ("shell-game, unseen, only the range seen in training (no added waits): every (ball start, 4-swap order) "
                "whose order is not in training (219) x both start lifts = 438 episodes; " + r"$\xi_\min$" + " takes only "
                "the values the swap timing allows (one point per swap step: 5, 11, 17, 23 frames); exact find = every "
                "cup's answer right (ball iff >= 8 of 16 rollouts show it). " if args.sg_store == "nowait4u" else "")
             + ("shell-game, unseen, only the " + r"$\xi_\min$" + " range of training (<= 26 frames): the 243 episodes of the "
                "unseen store (every (ball start, 4-swap order) not in training x both start lifts, with still frames "
                "added after the last swap) whose " + r"$\xi_\min$" + " is <= 26, grouped like the seen panel (5-8, 9-14, "
                "15-20, 21-26 frames: 31 / 79 / 58 / 75 episodes); exact find = every cup's answer right (ball iff >= 8 of "
                "16 rollouts show it). " if args.sg_store == "wait4u_short" else "")
             + ("shell-game, seen, only the range seen in training (no added waits): the 109 eval-v2 episodes with 0-4 swaps "
                "whose swap order is in training (all 0-3-swap orders + 6 four-swap episodes of the 8 trained orders); "
                + r"$\xi_\min$" + " takes only the values the swap timing allows, grouped per swap step (5-6, 11-12, "
                "17-18, 23-24 frames: 72 / 26 / 8 / 3 episodes); exact find = every cup's answer right (ball iff >= 8 of 16 "
                "rollouts show it). " if args.sg_store == "v2" and args.sg_side == "seen" else "")
             + ("shell-game, real trajectories (no inserted waits): every real end lift asked as 3 single-cup questions, "
                "context = the real frames up to the lift's start; lifts after the ball was already shown are dropped. "
                "Seen = training episodes 6700-7199 whose start shows the ball (" + ("History of observations" if args.pres else r"$P_{\mathrm{ctx}=h_t}$") + ": only its "
                "0-3-swap ones); unseen = real 4-swap episodes whose swap order is not in training. "
                + (f"Only {XR[0]:.0f} <= " + r"$\xi_\min$" + f" <= {XR[1]:.0f} (" + r"$\xi_\min$" + " counted to the first "
                   f"scored frame, 4 frames into the lift: lifts that start {XR[0] - 4:.0f}-{XR[1] - 4:.0f} frames after the "
                   "ball's last move). " if XR else "")
                + "Points = one group per 6-frame step of " + r"$\xi_\min$" + " (one swap), at the median; later lifts follow empty lifts, so they can also be "
                "answered by elimination. Exact find = all 3 answers right (ball iff >= 8 of 16 rollouts show it). "
                if args.sg_lifts else "")
             + (("unknown-com-bar: 660 held-out probes that have an earlier probe (404 episodes, each weighted once), 4 "
                 if args.og_which == "heldout" else "unknown-com-bar: SEEN (training) episodes 0-499, probes that have an "
                 "earlier probe (each episode weighted once), 4 ") + "groups; " + r"$\xi_\min$" + " = start of this hold $-$ end of the previous probe's hold; tilt reader on "
                "the last 10 imagined hold frames, 4 draws." if "og" in ENVS_ON else ""),
             fontsize=11, color=MUTED, wrap=True, va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{exp}_recall_{SUFFIX}{'' if len(ENVS_ON) == 3 and not TAG else '_' + '_'.join(args.envs.split(','))}{TAG}.{ext}", bbox_inches="tight")
    pd.DataFrame(rows).to_csv(OUT / f"{exp}_recall_{SUFFIX}{'' if len(ENVS_ON) == 3 and not TAG else '_' + '_'.join(args.envs.split(','))}{TAG}.csv", index=False)
    print(OUT / f"{exp}_recall_{SUFFIX}{'' if len(ENVS_ON) == 3 and not TAG else '_' + '_'.join(args.envs.split(','))}{TAG}.png")
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()

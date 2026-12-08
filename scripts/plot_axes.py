"""The three memory axes (Notion "Experiments": temporal recall, generalisation, inference) on the three envs
(cube-drawer = drawercube v3red, shell game 3 cups 0-4 swaps, CoM bar = OGBar v4), one figure per axis.

    pixi run python scripts/plot_axes.py                 # main: P_ctx, P_inf ctx=h_t, P_txt, P_key-frames
    pixi run python scripts/plot_axes.py --set full      # + P_txt+ft (per-frame, BPTT) and P_txt + 50k steps

Writes figures/official_figs/axes_{recall,generalisation,inference}_<set>.{png,pdf} and axes_<set>_numbers.csv.
Inputs (all from the recall evals, no new model runs here):
  cube-drawer  figures/drawercube_recall/recall_v3red*.csv (held-out 4500-4999), .../seen/ (training eps 0-249)
  shell game   <run>/eval_shellgame/{wait04,v2_n0-4,infer_a,infer_b}_k16*/per_question.csv
  CoM bar      figures/ogbar_recall/recall_<run>{,_first}.csv (held-out 4500-4999), .../seen/ (training eps 0-249)
Performance per unit (an episode or a probe, scores averaged over its noise draws first):
  cube-drawer  exact drawer contents: all 4 slots of the imagined first_open frame read right (slot reader)
  shell game   exact find: every branch answered right (ball iff >= 8 of 16 rollouts show it)
  CoM bar      tilt correct: |imagined - true image tilt| <= TOL degrees (tilt reader, mean of the last 10 hold frames)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import FAINT, INK, MODEL_COLOURS as MC, MUTED, apply  # noqa: E402
from ogbar.tilt import angle_diff, probe_events  # noqa: E402

OUT = ROOT / "figures/official_figs"
TOL = 5.0                                    # CoM bar: degrees for "tilt correct"
MODELS = [  # key, label, colour, cube-drawer run, shell-game (run, checkpoint suffix), CoM-bar run
    ("ctx", r"$P_{\mathrm{ctx}}$", MC["P_ctx"], "dcv3red_sd3fm_h8f16_s0", ("sg04s_sd3fm_h8f16_s0", "_ema_060k"),
     "ogv4_sd3fm_h8f16_s0"),
    ("inf", r"$P_{\mathrm{ctx}=h_t}$", MC["P_inf"], "dcv3red_sd3fm_full_c32_s0", ("sg3_sd3fm_full_s0", ""),
     "ogv4_sd3fm_full_c32_s0"),
    ("txt", r"$P_{\mathrm{txt}}$", MC["P_txt"], "dcv3red_sd3fm_ptxt_s0", ("sg04s_sd3fm_ptxt_s0", ""), "ogv4_sd3fm_ptxt_s0"),
    ("kf", r"$P_{\mathrm{key\text{-}frames}}$", MC["P_key-frames"], "dcv3red_sd3fm_pkeyframes_s0", None,
     "ogv4_sd3fm_pkeyframes_s0"),
]
EXTRA = [
    ("ft", r"$P_{\mathrm{txt+ft}}$", MC["P_txt+ft"], "dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0",
     ("sg04s_sd3fm_ptxt_fu_frame_ft50k_s0", ""), "ogv4_sd3fm_ptxt_fu_frame_ft50k_s0"),
    ("cont", r"$P_{\mathrm{txt}}$ + 50k", MC["P_txt_cont"], "dcv3red_sd3fm_ptxt_cont50k_s0",
     ("sg04s_sd3fm_ptxt_cont50k_s0", ""), "ogv4_sd3fm_ptxt_cont50k_s0"),
]
ENVS = [("dc", "cube-drawer"), ("sg", "shell-game"), ("og", "unknown-com-bar")]


def ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    r = np.random.default_rng(seed)
    return tuple(np.percentile([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5]))


# ------------------------------------------------------------------ loaders: one row per scored unit, column y

def dc_first_cue():
    """cube-drawer t_cue_first per episode: first frame with a cube in the drawer (no cube loaded: t_close)."""
    g = zarr.open_group(ROOT / "data/drawercube_v3red_train.zarr", mode="r")
    content = g["content"][:, 0]                                   # (N, 4) colour per slot, -1 empty (one drawer)
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    has = (content >= 0).any(1)
    out = np.full(len(ends), -1)
    for e in range(len(ends)):
        w = np.flatnonzero(has[starts[e]:ends[e]])
        out[e] = w[0] if len(w) else -1
    return out


def dc_load(run, split, first_cue):
    D = ROOT / "figures/drawercube_recall"
    fs = [D / sub / f"recall_v3red_{run}.csv" for sub in ("seen", "seen_b")] if split == "seen" else [
        D / ("recall_v3red.csv" if run == "dcv3red_sd3fm_h8f16_s0" else f"recall_v3red_{run}.csv")]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f, dtype={"truth": str}) for f in fs], ignore_index=True)
    fc = first_cue[d.ep.values]
    t_first = np.where(fc >= 0, fc, d.t_close.values)
    return pd.DataFrame(dict(unit=d.ep, y=d.drawer_acc, y_count=count_acc(d), xi_min=d.xi, xi_max=d.t_open - t_first))


def count_acc(d):
    """Per episode, share of draws whose imagined drawer holds the right NUMBER of cubes (slot codes 1-4 = a cube,
    0 = empty); a draw with any UNREADABLE slot (code 5) counts as wrong, as in drawer_acc."""
    def one(imag, truth):
        n_true = sum(c != "0" for c in truth.zfill(4))
        draws = imag.split()
        return np.mean([("5" not in r) and sum(c != "0" for c in r) == n_true for r in draws])
    return np.array([one(i, t) for i, t in zip(d.imagined, d.truth)])


def sg_dir(run, suffix, store):
    name = {"v2": "v2_n0-4_k16"}.get(store, f"{store}_k16")
    return ROOT / "logdir/sd3fm" / run / "eval_shellgame" / (name + suffix) / "per_question.csv"


def sg_episodes(q):
    q = q.assign(right=q.answer == q.ball_here)
    return q.groupby("ep").agg(y=("right", "all"), xi_min=("xi_min", "first"), xi_max=("xi_max", "first"),
                               n_swaps=("n_swaps", "first")).reset_index().rename(columns={"ep": "unit"})


def sg_seen_sequences():
    from info_gathering.shellgame import allowed_sequences
    cfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
    seen = {tuple(map(tuple, q)) for n in range(int(cfg["max_swaps"]) + 1)
            for q in allowed_sequences(n, cfg.get("swap_subset"))}
    z = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
    pairs, ns = z["swap_pairs"][:], z["n_swaps"][:]
    return {e: tuple(tuple(int(x) for x in p) for p in pairs[e][:ns[e]]) in seen for e in range(len(ns))}


def og_load(run, which):
    D = ROOT / "figures/ogbar_recall"
    fs = {"heldout": [D / f"recall_{run}.csv"], "first": [D / f"recall_{run}_first.csv"],
          "seen": [D / "seen" / f"recall_{run}.csv", D / "seen_b" / f"recall_{run}.csv"]}[which]
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    im = [np.array([float(v) for v in s.split()]) for s in d.imagined]
    err = [np.abs(angle_diff(v, t)) for v, t in zip(im, d.truth_deg)]
    sign = [np.mean(np.sign(v) == np.sign(t)) for v, t in zip(im, d.truth_deg)]
    return pd.DataFrame(dict(unit=list(zip(d.ep, d.segment_idx)), ep=d.ep, segment_idx=d.segment_idx,
                             w=1 / d.groupby("ep").ep.transform("size").values,
                             y=[np.mean(e <= TOL) for e in err], err=[float(np.mean(e)) for e in err], sign=sign,
                             truth=d.truth_deg,
                             xi_min=d.xi_min, xi_max=d.xi_max))


def per_ep(d, col="y"):
    """CoM bar: one unit per episode (mean over its scored probes), so every episode counts once. col="err": the mean
    absolute tilt error (degrees, mean over the 4 draws of each draw's error) instead of the within-TOL hit rate."""
    return None if d is None else d.groupby("ep").agg(y=(col, "mean")).reset_index().rename(columns={"ep": "unit"})


def og_implied():
    """CoM bar, held-out probes whose tilt DIRECTION follows from earlier tilts (no privileged model input; used only
    to pick the probes): an earlier probe at grasp offset s_k showed the CoM is beyond s_k on one side (its tilt
    > 5 deg), and the new grasp s lies on the near side of s_k, so the CoM must be beyond s too. -> set of (ep, seg)."""
    g = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
    starts = np.r_[0, g["episode_ends"][:-1]]
    SN, GN = list(g.attrs["probe_stages"]), list(g.attrs["play_segments"])
    S = g["segment"]
    seg_ep, seg_tilt = S["episode"][:], S["probe_tilt_deg"][:]
    out = set()
    for e in range(4500, 5000):
        rows = np.where(seg_ep == e)[0]
        ok = [p for p in probe_events(g, e, starts, SN, GN)
              if p["hold_end"] - p["hold_start"] + 1 >= 40 and np.isfinite(seg_tilt[rows[p["segment_idx"]]])]
        if len(ok) < 2:
            continue
        idx = [int(starts[e]) + p["hold_end"] for p in ok]
        s = g["grasp_offset_s"].get_orthogonal_selection((np.array(idx),))
        c = float(g["com_offset"][idx[0]])
        tilt = np.abs(seg_tilt[rows[[p["segment_idx"] for p in ok]]])
        for k in range(1, len(ok)):
            for j in range(k):
                if tilt[j] > 5 and ((c > s[j] and s[k] <= s[j]) or (c < s[j] and s[k] >= s[j])):
                    out.add((e, ok[k]["segment_idx"]))
                    break
    return out


# ------------------------------------------------------------------ figures

def env_title(ax, name, sub=""):
    t = ax.set_title(name, family="monospace", fontsize=10.5, pad=14 if sub else 6)
    if sub:
        ax.text(0.5, 1.01, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color=MUTED)
    return t


def recall_figure(models, data, name):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    YL = {"dc": "exact drawer contents", "sg": "exact find (ball under the right cup only)",
          "og": f"tilt correct (|error| $\\leq$ {TOL:.0f}$^\\circ$)"}
    NB = {"dc": 4, "sg": 4, "og": 4}
    rows = []
    for ax, (env, title) in zip(axs, ENVS):
        ref = next((data[env][k]["recall"] for k, *_ in models if data[env].get(k, {}).get("recall") is not None), None)
        if ref is None:
            continue
        edges = np.quantile(ref.xi_min, np.linspace(0, 1, NB[env] + 1))
        if env == "sg":                                                        # wait04: 4 designed xi_min bins
            edges = np.array([0, 14.5, 24.5, 34.5, 99])
        for k, lab, col, *_ in models:
            d = data[env].get(k, {}).get("recall")
            if d is None:
                continue
            b = np.clip(np.searchsorted(edges, d.xi_min, side="right") - 1, 0, NB[env] - 1)
            w = d.w.values if "w" in d else np.ones(len(d))                   # CoM bar: 1 / probes of the episode
            gb = d.assign(yw=d.y * w, w_=w).groupby(b)
            y = (gb.yw.sum() / gb.w_.sum()).values
            xmn, xmx = gb.xi_min.median().values, gb.xi_max.median().values
            o1 = np.argsort(xmn)
            ax.plot(xmn[o1], y[o1], "-o", color=col, lw=2, ms=5.5, zorder=3, label=lab)
            rows += [dict(axis="recall", env=env, model=k, bin=i, n=int(gb.size().values[i]), xi_min=xmn[i],
                          xi_max=xmx[i], y=y[i]) for i in range(len(y))]
        missing = [lab for k, lab, *_ in models if data[env].get(k, {}).get("recall") is None]
        env_title(ax, title, ("not trained: " + ", ".join(missing)) if missing else "")
        ax.set(ylim=(0, 1.02), xlabel=r"$\xi_\min$ (frames, 20 Hz)", ylabel=YL[env])
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.text(0.01, 1.0, "Temporal recall: performance vs. time since the last informative event", fontsize=11,
             va="bottom")
    fig.tight_layout()
    fig.text(0.01, -0.02,
             r"$\xi_\min = t_\mathrm{recall} - t_\mathrm{cue}^\mathrm{last}$" + ". Groups: 4 equal-count " + r"$\xi_\min$" + " bins (shell game: the eval-wait "
             "store's 4 designed bins, 42/42/42/41 episodes); points at the bin's median " + r"$\xi_\min$" + ", y = mean over "
             "the bin's units of the per-unit score (averaged over noise draws first). "
             "cube-drawer: 500 held-out episodes, t_cue^last = drawer shut, t_recall = drawer starts to open; 4 draws, slot reader on the imagined "
             "first_open frame. shell game: 167 eval-wait episodes (0-4 swaps), "
             "t_cue^last = the later of the ball's reveal and the last swap that moved the ball's cup, t_recall = first scored frame of the end lift; 16 "
             "rollouts per cup. CoM bar: 660 held-out probes with an earlier probe in the episode (404 of the 500 "
             "episodes; each probe weighted 1 / its episode's probe count, so every episode counts once), t_cue^last = end "
             "of the previous probe's hold, t_recall = start of this hold; 4 draws. "
             r"$P_{\mathrm{ctx}=h_t}$" + " on the shell game = sg3_sd3fm_full_s0, trained on 0-3 swaps.",
             fontsize=7.5, color=MUTED, wrap=True, va="top")
    save(fig, f"axes_recall_{name}")
    return rows


def bars(ax, groups, models, vals, errs, fmt="{:.2f}"):
    """groups: list of names; vals/errs: {model: [per group]} -> grouped bars with value labels."""
    w = 0.8 / max(1, len(models))
    for j, (k, lab, col, *_) in enumerate(models):
        if k not in vals:
            continue
        x = np.arange(len(groups)) + (j - (len(models) - 1) / 2) * w
        v = np.asarray(vals[k], float)
        ok = np.isfinite(v)
        ax.bar(x[ok], v[ok], w * 0.92, color=col, label=lab)
        lo, hi = np.asarray(errs[k]).T
        ax.errorbar(x[ok], v[ok], yerr=[v[ok] - lo[ok], hi[ok] - v[ok]], fmt="none", ecolor=INK, elinewidth=0.7,
                    capsize=1.5)
        for xi, vi, h in zip(x[ok], v[ok], hi[ok]):
            ax.text(xi, h + 0.015, fmt.format(vi), ha="center", va="bottom", fontsize=6.5, color=col)
        for xi in x[~ok]:
            ax.text(xi, 0.02, "n/a", ha="center", va="bottom", fontsize=6.5, color=MUTED, rotation=90)
    ax.set_xticks(np.arange(len(groups)), groups)


def gen_figure(models, data, name):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    rows = []
    YL = {"dc": "exact drawer contents", "sg": "exact find (ball under the right cup only)",
          "og": f"tilt correct (|error| $\\leq$ {TOL:.0f}$^\\circ$)"}
    SUB = {"dc": "seen: training episodes 0-499; unseen: held-out 4500-4999",
           "sg": "eval v2, 0-4 swaps: swap sequence in the training set (all 0-3, 8 of 81 four-swap) vs not",
           "og": "seen: training episodes 0-499; unseen: held-out 4500-4999"}
    for ax, (env, title) in zip(axs, ENVS):
        vals, errs = {}, {}
        for k, *_ in models:
            dd = data[env].get(k, {})
            gs = [dd.get("seen"), dd.get("unseen")]
            if all(g is None for g in gs):
                continue
            vals[k] = [np.nan if g is None or not len(g) else g.y.mean() for g in gs]
            errs[k] = [(np.nan, np.nan) if g is None or not len(g) else ci(g.y.values) for g in gs]
            for gname, g in zip(("seen", "unseen"), gs):
                if g is not None and len(g):
                    rows.append(dict(axis="generalisation", env=env, model=k, group=gname, n=len(g), y=g.y.mean()))
        ns = [next((len(data[env][k][s]) for k, *_ in models if data[env].get(k, {}).get(s) is not None), 0)
              for s in ("seen", "unseen")]
        bars(ax, [f"seen (n = {ns[0]})", f"unseen (n = {ns[1]})"], models, vals, errs)
        missing = [lab for k, lab, *_ in models if k not in vals]
        env_title(ax, title, SUB[env] + (("; not trained: " + ", ".join(missing)) if missing else ""))
        ax.set(ylim=(0, 1.08), ylabel=YL[env])
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.text(0.01, 1.0, "Generalisation: seen vs. unseen trajectories", fontsize=11, va="bottom")
    fig.tight_layout()
    fig.text(0.01, -0.02,
             "Mean per-episode score (CoM bar: mean over the episode's probes that have an earlier probe; episodes "
             "without such a probe drop out, so n < 500), error bar = 95% bootstrap CI over episodes. Same eval settings as the temporal-recall figure (cube-drawer, CoM bar: 4 draws per unit; shell "
             "game: eval v2, 16 rollouts per cup). Shell game: 'seen' episodes reuse a training (ball start, swap sequence) "
             "but with the eval layout (start always shows the ball, 3 single-cup end lifts asked); they have 0-4 swaps "
             "while every unseen one has 4, so seen is easier by swap count too. " + r"$P_{\mathrm{ctx}=h_t}$"
             + " (sg3_sd3fm_full_s0) was trained on 0-3 swaps: for it seen = 0-3 swaps (103), unseen = all 64 4-swap "
             "episodes. cube-drawer, CoM bar: "
             "'unseen' = held-out episodes of the same play distribution (new combinations of cubes / CoM, grasps and "
             "motions).", fontsize=7.5, color=MUTED, wrap=True, va="top")
    save(fig, f"axes_generalisation_{name}")
    return rows


def inf_figure(models, data, name):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    rows = []
    # (a) shell game: p(ball under the true cup), A (1 cup seen empty) -> B inferred (2 cups seen empty)
    # (b) CoM bar: tilt correct, first probe (no earlier tilt) -> later probes
    for ax, env, key0, key1, ideal, ylab, sub in [
            (axs[0], "sg", "sg_a", "sg_b", (0.5, 1.0), "mean p(ball) under the true cup",
             "before: 1 cup seen empty (start lift); after: 2 cups seen empty (+ end lift)"),
            (axs[1], "og", "first", "unseen", None, f"tilt correct (|error| $\\leq$ {TOL:.0f}$^\\circ$)",
             "before: the episode's first probe; after: probes with earlier tilts seen")]:
        ent = ([("ideal", "ideal\nobserver", OBV)] if ideal else []) + \
              [(k, lab, col) for k, lab, col, *_ in models if data[env].get(k, {}).get(key1) is not None]
        for i, (k, lab, col) in enumerate(ent):
            if k == "ideal":
                b, a_ = ideal
                eb = ea = (np.nan, np.nan)
            else:
                d0, d1 = data[env][k].get(key0), data[env][k][key1]
                b = np.nan if d0 is None else d0.y.mean()
                a_ = d1.y.mean()
                eb, ea = (ci(d0.y.values) if d0 is not None else (np.nan, np.nan)), ci(d1.y.values)
                rows += [dict(axis="inference", env=env, model=k, group="before", n=0 if d0 is None else len(d0), y=b),
                         dict(axis="inference", env=env, model=k, group="after", n=len(d1), y=a_)]
            ax.bar(i - 0.19, b, 0.36, color=col, alpha=0.45)
            ax.bar(i + 0.19, a_, 0.36, color=col)
            for x_, v, e in ((i - 0.19, b, eb), (i + 0.19, a_, ea)):
                if np.isfinite(v):
                    if np.isfinite(e[0]):
                        ax.errorbar(x_, v, yerr=[[v - e[0]], [e[1] - v]], fmt="none", ecolor=INK, elinewidth=0.7,
                                    capsize=1.5)
                    ax.text(x_, (e[1] if np.isfinite(e[1]) else v) + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=6.5, color=col if k != "ideal" else MUTED)
            if np.isfinite(b) and np.isfinite(a_):
                ax.text(i, 1.0, f"$\\Delta$ = {a_ - b:+.2f}", ha="center", va="bottom", fontsize=7.5,
                        color=col if k != "ideal" else MUTED)
        ax.set_xticks(range(len(ent)), [lab for _, lab, _ in ent], fontsize=8)
        ax.set(ylim=(0, 1.08), ylabel=ylab)
        env_title(ax, dict(ENVS)[env], sub)
    # (c) violation rate
    ax = axs[2]
    vals, errs = {}, {}
    for k, *_ in models:
        v_sg, v_og = data["sg"].get(k, {}).get("violation"), data["og"].get(k, {}).get("violation")
        if v_sg is None and v_og is None:
            continue
        vals[k] = [np.nan if v is None else v.mean() for v in (v_sg, v_og)]
        errs[k] = [(np.nan, np.nan) if v is None else ci(v.values) for v in (v_sg, v_og)]
        for env, v in (("sg", v_sg), ("og", v_og)):
            if v is not None:
                rows.append(dict(axis="inference", env=env, model=k, group="violation", n=len(v), y=v.mean()))
    nv = [next((len(data[e][k]["violation"]) for k, *_ in models if data[e].get(k, {}).get("violation") is not None), 0)
          for e in ("sg", "og")]
    bars(ax, [f"shell game\n(ball where evidence rules it out,\nn = {nv[0]} cups)",
              f"CoM bar\n(tilt direction contradicting\nearlier tilts, n = {nv[1]} episodes)"], models, vals, errs)
    ax.set(ylim=(0, 1.08), ylabel="violation rate (lower is better, ideal = 0)")
    ax.set_title("violation rate", fontsize=10.5, pad=6)
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.text(0.01, 1.0, "Inference of unknown states from indirect evidence (shell game, CoM bar; no inference test is "
             "defined for cube-drawer)", fontsize=11, va="bottom")
    fig.tight_layout()
    fig.text(0.01, -0.02,
             "Faded bar = before the evidence, solid = after; " + r"$\Delta$" + " = after $-$ before; error bars 95% "
             "bootstrap CI over episodes. Shell game: the infer store (ball never shown; 240 A episodes, 3 cups asked; 480 B "
             "episodes, the 2 cups not end-lifted asked; 0-3 swaps), p = fraction of 16 rollouts showing the ball; "
             "'after' uses the 240 B episodes whose end lift was empty (ball location then known). Ideal observer = "
             "Bayes-optimal belief. CoM bar: held-out episodes 4500-4999, 4 draws per probe, one unit per episode (mean over "
             "its probes); no ideal observer drawn "
             "(it would need the play policy's CoM estimator). Violation: shell game = mean p(ball) on cups the evidence "
             "rules out (A: the start-lifted cup, followed through the swaps; B: every asked cup without the ball); CoM "
             "bar = imagined tilt direction wrong on probes whose direction follows from an earlier probe (tilt > "
             "5$^\\circ$ and the new grasp on the near side of the earlier one; picked with privileged grasp / CoM "
             "positions, never a model input).", fontsize=7.5, color=MUTED, wrap=True, va="top")
    save(fig, f"axes_inference_{name}")
    return rows


OBV = "#b3b3b3"


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(OUT / f"{stem}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["main", "full"], default="main")
    name = ap.parse_args().set
    models = MODELS + (EXTRA if name == "full" else [])
    data = {"dc": {}, "sg": {}, "og": {}}
    fc = dc_first_cue()
    seen_seq = sg_seen_sequences()
    implied = og_implied()
    for k, lab, col, dcr, sgr, ogr in models:
        held = dc_load(dcr, "heldout", fc)
        data["dc"][k] = dict(recall=held, unseen=held, seen=dc_load(dcr, "seen", fc))
        if sgr is not None:
            run, suf = sgr
            d = {}
            if sg_dir(run, suf, "wait04").exists():
                d["recall"] = sg_episodes(pd.read_csv(sg_dir(run, suf, "wait04")))
            if sg_dir(run, suf, "v2").exists():
                e = sg_episodes(pd.read_csv(sg_dir(run, suf, "v2")))
                own = run.startswith("sg04s")                                  # sg3 runs never saw 4 swaps
                seen = np.array([seen_seq[u] if own else n <= 3 for u, n in zip(e.unit, e.n_swaps)])
                d["seen"], d["unseen"] = e[seen], e[~seen]
            if sg_dir(run, suf, "infer_a").exists() and sg_dir(run, suf, "infer_b").exists():
                qa, qb = pd.read_csv(sg_dir(run, suf, "infer_a")), pd.read_csv(sg_dir(run, suf, "infer_b"))
                d["sg_a"] = qa[qa.ball_here].assign(y=lambda q: q.p_hat)
                qbi = qb[qb.case == 0]                                         # end lift empty: ball known
                d["sg_b"] = qbi[qbi.ball_here].assign(y=lambda q: q.p_hat)
                d["violation"] = pd.concat([qa[qa.slot == qa.elim_slot].p_hat, qb[~qb.ball_here].p_hat])
            data["sg"][k] = d
        held = og_load(ogr, "heldout")
        d = dict(recall=held, unseen=per_ep(held), seen=per_ep(og_load(ogr, "seen")),
                 first=per_ep(og_load(ogr, "first")))
        if held is not None:
            m = [(e, s) in implied for e, s in zip(held.ep, held.segment_idx)]
            v = held[m]
            v = v[(v.truth.abs() > 5) & (v.truth.abs() < 85)]
            d["violation"] = (1 - v.sign).groupby(v.ep.values).mean()       # per episode
        data["og"][k] = d
    apply()
    rows = recall_figure(models, data, name) + gen_figure(models, data, name) + inf_figure(models, data, name)
    pd.DataFrame(rows).to_csv(OUT / f"axes_{name}_numbers.csv", index=False)
    print(OUT / f"axes_{name}_numbers.csv")


if __name__ == "__main__":
    main()

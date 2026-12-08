"""Figures for P_txt vs P_ctx on drawercube v3red (held-out 4500-4999), from the recall CSVs
(scripts/drawercube_recall_eval.py) plus new rollouts for a reveal gallery and a video.

    pixi run python scripts/plot_ptxt_recall.py --device cuda:0

1. figures/drawercube_recall/ptxt_count.{png,pdf}: (a) cube-count accuracy per true count, (b) vs xi, (c) imagined
   count vs true count for P_txt and P_ctx.
2. figures/drawercube_recall/ptxt_gallery.{png,pdf}: one held-out episode per true count (the first episode in index
   order with that count; no cherry-picking), last real context frame, the real reveal, 3 draws of each model.
0. figures/drawercube_recall/recall_v3red_ctx_txt.{png,pdf}: the recall-vs-xi figure of plot_drawercube_recall.py with
   both models: (a) xi histogram, (b) exact drawer contents (all 4 slots right), (c) cube count right.
3. figures/drawercube_recall/ptxt_reveal.mp4: the same episodes as videos, real | P_ctx | P_txt (draw 0), from the 8
   context frames to first_open.
Count = number of slots the reader sees a cube in; a draw with any UNREADABLE slot counts as wrong.
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import FAINT, INK, MODEL_COLOURS as MC, MUTED, RIVAL, apply  # noqa: E402

D = ROOT / "figures/drawercube_recall"
RUNS = {"P_ctx": "logdir/sd3fm/dcv3red_sd3fm_h8f16_s0", "P_txt": "logdir/sd3fm/dcv3red_sd3fm_ptxt_s0"}
CSV = {"P_ctx": D / "recall_v3red.csv", "P_txt": D / "recall_v3red_dcv3red_sd3fm_ptxt_s0.csv"}
COL = {"P_ctx": MC["P_ctx"], "P_txt": MC["P_txt"]}
TEX = {"P_ctx": r"$P_{\mathrm{ctx}}$", "P_txt": r"$P_{\mathrm{txt}}$"}
EVENTS = "outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.npz"
STORE = "data/drawercube_v3red_train.zarr"


def cnt(p):
    return None if "5" in p else sum(ch != "0" for ch in p)


def log_count(ev, names, e, ctx_end):
    inn = [i for i, c in enumerate(names) if c.startswith("PlaceCube") and "destination=drawer" in c]
    out = [i for i, c in enumerate(names) if c.startswith("PickUpCube") and "source=drawer" in c]
    p0, p1 = ev["ep_ptr"][e], ev["ep_ptr"][e + 1]
    c = ev["cls"][p0:p1][ev["frame"][p0:p1] <= ctx_end]
    return int(np.clip(np.isin(c, inn).sum() - np.isin(c, out).sum(), 0, 4)), len(c)


def refs(d):
    """Best memoryless count guess given the cubes outside (training episodes), and the count the log implies."""
    import zarr
    g = zarr.open_group(str(ROOT / STORE), mode="r")
    nl, no = g["n_loaded"][:], g["n_outside"][:]
    from collections import Counter, defaultdict
    C = defaultdict(Counter)
    for e in range(4500):
        C[int(no[e])][int(nl[e])] += 1
    d["best"] = [float(max(C[int(no[e])], key=C[int(no[e])].get) == t) for e, t in zip(d.ep, d.tc)]
    ev = np.load(ROOT / EVENTS)
    names = json.loads((ROOT / EVENTS).with_suffix(".json").read_text())["classes"]
    d["logc"] = [float(log_count(ev, names, e, c)[0] == t) for e, c, t in zip(d.ep, d.ctx_end, d.tc)]


def fig_count(bins=5):
    dd = {}
    for k, f in CSV.items():
        d = pd.read_csv(f, dtype={"truth": str, "real_read": str})
        d["tc"] = d.truth.map(cnt)
        d["count_acc"] = [np.mean([cnt(p) == t for p in s.split()]) for s, t in zip(d.imagined, d.tc)]
        d["ceil"] = [float(cnt(r) == t) for r, t in zip(d.real_read, d.tc)]
        dd[k] = d
    refs(dd["P_txt"])
    d0 = dd["P_txt"]
    apply()
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1.2, 1, 1]))
    # (a) per true count
    A = ax[0]
    w = 0.16
    series = [("P_ctx", dd["P_ctx"].count_acc, RIVAL, TEX["P_ctx"]), ("P_txt", d0.count_acc, COL["P_txt"], TEX["P_txt"]),
              ("best", d0.best, FAINT, "no memory, best guess\ngiven cubes outside"),
              ("logc", d0.logc, MUTED, "count the log implies"), ("ceil", d0.ceil, INK, "reader on real frame")]
    for j, (_, v, c, lab) in enumerate(series):
        y = [v[d0.tc == k].mean() for k in range(5)]
        A.bar(np.arange(5) + (j - 2) * w, y, w, color=c, label=lab + f" ({v.mean():.2f})")
    n = [int((d0.tc == k).sum()) for k in range(5)]
    A.set(xticks=range(5), xticklabels=[f"{k}\n(n={n[k]})" for k in range(5)], ylim=(0, 1.05),
          xlabel="cubes in the drawer (truth)", ylabel="count accuracy", title="(a) imagined cube count right")
    A.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    # (b) vs xi
    A = ax[1]
    edges = np.quantile(d0.xi, np.linspace(0, 1, bins + 1))
    for k, d in dd.items():
        b = np.clip(np.searchsorted(edges, d.xi, side="right") - 1, 0, bins - 1)
        g = d.groupby(b)
        A.plot(g.xi.median(), g.count_acc.mean(), "o-", color=COL[k], lw=2, label=TEX[k])
    g = d0.groupby(np.clip(np.searchsorted(edges, d0.xi, side="right") - 1, 0, bins - 1))
    A.plot(g.xi.median(), g.best.mean(), "--", color=FAINT, label="no memory, best guess")
    A.plot(g.xi.median(), g.logc.mean(), ":", color=MUTED, label="log implies")
    A.set(ylim=(0, 1.02), xlabel=r"$\xi_{\min}$ = frames the drawer stays shut (bin medians)", ylabel="count accuracy",
          title=r"(b) vs. hidden time $\xi_{\min}$")
    A.legend(fontsize=7, loc="lower right")
    # (c, d) confusion
    for A, k in zip(ax[2:], ["P_ctx", "P_txt"]):
        d = dd[k]
        M = np.zeros((5, 6))
        for s, t in zip(d.imagined, d.tc):
            for p in s.split():
                c = cnt(p)
                M[t, 5 if c is None else c] += 1
        M = M / M.sum(1, keepdims=True)
        A.imshow(M, cmap="Purples" if k == "P_txt" else "Reds", vmin=0, vmax=1, aspect="auto")
        for i in range(5):
            for j in range(6):
                A.text(j, i, f"{M[i, j]:.2f}".lstrip("0") if M[i, j] >= 0.005 else "", ha="center", va="center",
                       fontsize=7, color="white" if M[i, j] > 0.55 else INK)
        A.set(xticks=range(6), xticklabels=["0", "1", "2", "3", "4", "unr."], yticks=range(5),
              xlabel="imagined count (per draw)", ylabel="true count", title=f"({'c' if k == 'P_ctx' else 'd'}) " + TEX[k])
        A.spines[:].set_visible(False)
    fig.text(0.01, -0.2, "drawercube v3red (all cubes red), held-out episodes 4500-4999, 4 noise draws each. Context = the 8 "
             "real frames ending one frame before the drawer moves; the model imagines up to first_open with the real "
             "actions; the slot reader counts cubes in the imagined frame (a draw with an unreadable slot is wrong). "
             "Accuracy = fraction of draws right, averaged over episodes (in (b): over the episodes of each of 5 equal-count "
             r"$\xi$ bins). $P_{\mathrm{txt}}$: event log written by the distilled student (min run 2, gap 40 frames), "
             "as of the last context frame, encoded by the bidirectional encoder into AdaLN. Rows of (c, d) sum to 1.",
             fontsize=7, color=MUTED, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(D / f"ptxt_count.{ext}", bbox_inches="tight")
    print(D / "ptxt_count.png")
    return d0


def ci(x, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.percentile([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5])


def fig_recall(bins=5):
    from plot_drawercube_recall import add_conditional_refs
    dd = {}
    for k, f in CSV.items():
        d = pd.read_csv(f, dtype={"truth": str, "real_read": str})
        d["tc"] = d.truth.map(cnt)
        d["count_acc"] = [np.mean([cnt(p) == t for p in s.split()]) for s, t in zip(d.imagined, d.tc)]
        d["ceil_count"] = [float(cnt(r) == t) for r, t in zip(d.real_read, d.tc)]
        dd[k] = d
    d0 = dd["P_txt"]
    refs(d0)
    add_conditional_refs(d0, "v3red")
    edges = np.quantile(d0.xi, np.linspace(0, 1, bins + 1))
    binof = lambda d: np.clip(np.searchsorted(edges, d.xi, side="right") - 1, 0, bins - 1)
    apply()
    XI = r"$\xi_{\min}$"
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
    lim = (d0.xi.min(), d0.xi.max())
    ax[0].hist(d0.xi, bins=30, range=lim, color=FAINT, edgecolor="white")
    ax[0].set(xlabel=XI + " = t_open $-$ t_close (frames, 20 Hz)", ylabel="episodes", title=f"(a) {XI}, N = {len(d0)}",
              xlim=lim)
    panels = [("drawer_acc", "best_drawer", "ceil_drawer", "(b) exact drawer contents (all 4 slots right)"),
              ("count_acc", "best", "ceil_count", "(c) cube count right")]
    for A, (col, best, ceil, title) in zip(ax[1:], panels):
        for k in ["P_ctx", "P_txt"]:
            d = dd[k]
            g = d.groupby(binof(d))
            x = g.xi.median().values
            lo, hi = np.array([ci(g.get_group(b)[col].values) for b in range(bins)]).T
            A.fill_between(x, lo, hi, color=COL[k], alpha=0.18, lw=0)
            A.plot(x, g[col].mean().values, "o-", color=COL[k], lw=2, label=TEX[k])
        means = f"mean: {TEX['P_txt']} {dd['P_txt'][col].mean():.2f}, {TEX['P_ctx']} {dd['P_ctx'][col].mean():.2f}"
        A.set(ylim=(0, 1.02), xlim=lim, xlabel=XI + " (frames), median of each quintile bin", ylabel="accuracy")
        A.set_title(title + "\n", fontsize=10)
        A.text(0.5, 1.02, means, transform=A.transAxes, ha="center", va="bottom", fontsize=7, color=MUTED)
    ax[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    t = fig.text(0.01, 1.0, "Temporal recall on ", fontsize=11, ha="left", va="bottom")
    fig.canvas.draw()
    fig.text(t.get_window_extent().x1 / fig.bbox.width, 1.0, "cube-drawer", family="monospace", fontsize=10.5,
             ha="left", va="bottom")
    fig.text(0.01, -0.12,
             "drawercube v3red (all cubes red), held-out episodes 4500-4999. " + TEX["P_ctx"] + " = dcv3red_sd3fm_h8f16_s0 "
             "(8-frame context, no memory); " + TEX["P_txt"] + " = dcv3red_sd3fm_ptxt_s0 (same 8 frames + the event log written "
             "by the distilled student up to the last context frame, bidirectional encoder into AdaLN). Context: the 8 real "
             "frames ending one frame before the drawer moves, then imagined up to first_open with the real actions, 4 noise "
             "draws per episode. (b) all 4 slots of the imagined first_open frame read right by the slot reader; (c) number of "
             "slots holding a cube right. 'Unreadable' counts as wrong. Averaged over draws, then over the episodes in each of "
             f"{bins} equal-count " + XI + " bins (~100 each); means over all 500 above each panel. Band: 95% bootstrap CI over episodes. "
             "On v3red the event vocabulary has no slot positions, so (c) is the fair score for " + TEX["P_txt"] + ".",
             fontsize=7.5, color=MUTED, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(D / f"recall_v3red_ctx_txt.{ext}", bbox_inches="tight")
    print(D / "recall_v3red_ctx_txt.png")


def gallery(d0, device, draws=3):
    import torch
    import zarr
    from drawercube.slot_reader import SlotReader, features
    from drawercube_recall_eval import timing
    from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae
    from world_model.models.sd3fm.event_encoder import EventLogAdaLNWM, EventLogs
    import_adaptive_wm()
    from flow_matching import rollout
    from model import WorldModel, model_config_from_checkpoint
    dev = torch.device(device)
    g = zarr.open_group(str(ROOT / STORE), mode="r")
    ends = g["episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    L = [json.loads(line) for line in open(ROOT / STORE / "episodes.jsonl")]
    eps = [int(d0[d0.tc == k].ep.iloc[0]) for k in range(5)]          # first held-out episode with each true count
    reader = SlotReader.load(ROOT / "figures/drawercube_slot_reader/reader_v3red.json")
    ev = np.load(ROOT / EVENTS)
    names = json.loads((ROOT / EVENTS).with_suffix(".json").read_text())["classes"]
    out = {}
    vae = None
    for name, run in RUNS.items():
        ck = torch.load(ROOT / run / "final_ema.pt", map_location=dev, weights_only=False)
        cfg = ck["config"]
        if cfg.get("events"):
            logs = EventLogs(ROOT / cfg["events"]["path"], ends, cfg["events"]["n_max"])
            model = EventLogAdaLNWM(model_config_from_checkpoint(cfg["model"]), cfg["events"]["n_classes"],
                                    memory_dim=cfg["arguments"]["memory_dim"]).to(dev).eval()
        else:
            logs = None
            model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
        K, H = cfg["flow"]["n_history"], cfg["arguments"]["horizon"]
        mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
        cache = zarr.open_group(str(ROOT / cfg["data"]["cache"]), mode="r")
        if vae is None:
            vae = load_vae(cache.attrs["vae"], str(dev), cache.attrs.get("vae_revision"))
        gen = torch.Generator(dev).manual_seed(0)
        for e in eps:
            s0, mk = int(starts[e]), L[e]["marks"]
            t_close, t_open = timing(g["drawer_slide"][s0:int(ends[e]), 0], mk)
            h, fo = t_open - 1, mk["first_open"]
            T = fo - h
            act = (g["action"][s0 + h - K + 1:s0 + h + T].astype(np.float32) - mean) / std
            z = torch.from_numpy(cache["latents"][s0 + h - K + 1:s0 + h + 1].astype(np.float32)).to(dev)
            a = torch.from_numpy(act).to(dev)
            fwd = model
            if logs is not None:
                evs, m = logs.gather([s0 + h - K + 1], K)
                fwd = functools.partial(model, events=evs.to(dev).repeat(draws, 1), mask=m.to(dev).repeat(draws, 1))
            with torch.no_grad():
                pred, _ = rollout(fwd, z[None, :, None].repeat(draws, 1, 1, 1, 1, 1), torch.zeros(draws, K, 1, device=dev),
                                  a[None, K - 1:].repeat(draws, 1, 1), cfg["flow"]["prediction_type"],
                                  cfg["arguments"]["denoising_steps"], prediction_horizon=H,
                                  schedule="staggered" if cfg["flow"]["diffusion_forcing"] else "lockstep", generator=gen,
                                  n_history=K, history_actions=a[None, :K - 1].repeat(draws, 1, 1))
            frames = np.stack([decode_latents(vae, pred[i, :, 0].float()) for i in range(draws)])  # (draws, T, 64,64,3)
            reads = reader.read(features(frames[:, -1]))
            real = decode_latents(vae, torch.from_numpy(cache["latents"][s0 + h - K + 1:s0 + fo + 1].astype(np.float32)).to(dev))
            lc, n_ev = log_count(ev, names, e, h)
            out.setdefault(e, dict(real=real, xi=t_open - t_close, truth=int(d0[d0.ep == e].tc.iloc[0]), log=lc, n_ev=n_ev,
                                   K=K))[name] = (frames, reads)
        del model
    # figure
    apply()
    cols = 2 + 2 * draws
    fig, ax = plt.subplots(len(eps), cols, figsize=(cols * 1.15, len(eps) * 1.35))
    for r, e in enumerate(eps):
        o = out[e]
        tiles = [(o["real"][o["K"] - 1], "last context frame", INK), (o["real"][-1], f"real reveal: {o['truth']}", INK)]
        for name in RUNS:
            fr, rd = o[name]
            for i in range(draws):
                c = cnt("".join(map(str, rd[i])))
                lab = "unreadable" if c is None else str(c)
                tiles.append((fr[i, -1], f"{name.replace('_', '')}: {lab}", COL[name] if c == o["truth"] else MUTED))
        for j, (im, lab, c) in enumerate(tiles):
            A = ax[r, j]
            A.imshow(im)
            A.set_xticks([]); A.set_yticks([])
            for s in A.spines.values():
                s.set_color(c if j >= 2 and c != MUTED else FAINT)
                s.set_linewidth(2 if j >= 2 and c != MUTED else 0.5)
            A.set_title(lab, fontsize=7, color=c if j >= 2 else INK, pad=2)
        ax[r, 0].set_ylabel(f"ep {e}\n{o['truth']} in drawer\nhidden {o['xi']} fr\nlog: {o['log']} ({o['n_ev']} ev.)",
                            fontsize=7, rotation=0, ha="right", va="center")
    fig.text(0.01, -0.02, "One held-out episode per true cube count (the first in index order, not picked). Title of each "
             "imagined tile = the cube count the slot reader reads; coloured frame = right count. 'log: n' = cubes in the drawer "
             r"implied by $P_{\mathrm{txt}}$'s event log at the last context frame (PlaceCube→drawer minus PickUpCube←drawer), "
             "with the log's length. 64 px decoded SD3 latents.", fontsize=7, color=MUTED, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(D / f"ptxt_gallery.{ext}", bbox_inches="tight", dpi=200)
    print(D / "ptxt_gallery.png")
    video(out, eps)


def video(out, eps, scale=4):
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    S = 64 * scale
    W, top = 3 * S + 4 * 8, 58
    frames = []
    for e in eps:
        o = out[e]
        K = o["K"]
        real = o["real"]
        n = len(real)
        for t in range(n):
            img = Image.new("RGB", (W, S + top + 26), "white")
            dr = ImageDraw.Draw(img)
            dr.text((8, 4), f"held-out episode {e}: {o['truth']} cube(s) in the drawer, shut for {o['xi']} frames; "
                    f"event log says {o['log']}", font=small, fill="black")
            phase = "real context" if t < K else f"imagined, step {t - K + 1}/{n - K}"
            dr.text((8, 22), phase, font=small, fill="#6b6b6b")
            for j, (lab, col, im, rd) in enumerate([
                    ("real", "black", real[t], None),
                    ("P_ctx (no memory)", "#f1314b", real[t] if t < K else o["P_ctx"][0][0, t - K], o["P_ctx"][1][0]),
                    ("P_txt (event log)", "#ff9500", real[t] if t < K else o["P_txt"][0][0, t - K], o["P_txt"][1][0])]):
                x = 8 + j * (S + 8)
                dr.text((x, 40), lab, font=font, fill=col)
                img.paste(Image.fromarray(im).resize((S, S), Image.NEAREST), (x, top))
                if t == n - 1 and rd is not None:
                    c = cnt("".join(map(str, rd)))
                    dr.text((x, top + S + 4), f"reader: {'unreadable' if c is None else c} cube(s)", font=small, fill=col)
            reps = 30 if t == n - 1 else (1 if t >= K else 2)
            frames += [np.asarray(img)] * reps
    path = D / "ptxt_reveal.mp4"
    imageio.mimwrite(path, frames, fps=10, macro_block_size=1)
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--only", choices=["all", "recall"], default="all")
    a = p.parse_args()
    fig_recall()
    if a.only == "all":
        gallery(fig_count(), a.device)


if __name__ == "__main__":
    main()

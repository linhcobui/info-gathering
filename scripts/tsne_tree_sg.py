"""The swap tree in a shell-game memory: t-SNE of z at the end of every swap, nodes joined parent -> child.

    pixi run python scripts/tsne_tree_sg.py [--key sg04s_smt_reward_unif0p1_s0] [--name "..."]

Data: training store data/shellgame_train04s.zarr (all 0-3-swap orders + 8 four-swap orders; what the model trained
on), episodes whose start lift shows the ball under every cup (start action [1,1,1]). A node = (ball start, swap
prefix); its z = the cached memory smt_z/<key> (data/cache/shellgame_train04s_sd3_64px.zarr) at the last frame of
that prefix's last swap (root: the frame before the first swap), averaged over the episodes sharing the prefix (they
are the same frames up to rendering noise: max pixel diff 1). Episodes with the same prefix give the same z because
z_t depends on frames <= t only. Edges: prefix -> prefix + one swap. Node colour = the cup holding the ball at that
node (evaluation only); size shrinks with depth; roots ringed. t-SNE on the node vectors (cosine, perplexity 15).
Output figures/official_figs/tree_tsne_<key>.{png,pdf}.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import MUTED, apply  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CUP = ["#e8202a", "#1f9e3a", "#1f5bd6"]          # left red, middle green, right blue
NAMES = ["left", "middle", "right"]
SWAP = 3
CAPTION = {"ball": "where the ball is", "time": "time", "swaps": "number of swaps so far",
           "start": "where the ball started",
           "reward": "share of trajectories through that point whose end lift revealed the ball"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="sg04s_smt_reward_unif0p1_s0")
    ap.add_argument("--name", default="Latent memory: reconstruct future + rewards")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--same-size", action="store_true", help="plain version (user 2026-12-03): every dot the same "
                    "size, no start outline, no 'start: ball ...' labels, legend = ball cup only, lab palette "
                    "(docs/FIGURES.md: left red, middle orange, right dark blue); writes tree_tsne_<key>_samesize")
    ap.add_argument("--colour", choices=["ball", "time", "swaps", "start", "reward"], default="ball",
                    help="time: sequential lab gradient (lavender -> dark blue, linear in time, no colour bar) for the node's frame index; file gets _time. swaps: number of swaps so far (5-step ramp). start: cup the ball started under. "
                    "reward: fraction of the episodes through the node whose end lifts revealed the ball (grey -> teal)")
    a = ap.parse_args()
    g = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
    Z = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")["smt_z"][a.key]
    ends = g["episode_ends"][:].astype(np.int64)
    starts = np.r_[0, ends[:-1]]
    n, ball0, sa = g["n_swaps"][:], g["ball_start"][:], g["start_action"][:]
    pairs, phase, bslot = g["swap_pairs"][:], g["phase"], g["ball_slot"]
    rows = {}                                            # (ball start, prefix) -> [(frame row, ball cup)]
    for e in np.where((sa == 1).all(1))[0]:
        p = phase[starts[e]:ends[e]]
        sw = np.where(p == SWAP)[0]
        if len(sw) == 0:
            continue
        assert len(sw) == 6 * n[e], (e, len(sw), n[e])       # swaps are back to back, 6 frames each
        swap_ends = sw[5::6]
        node_frames = [sw[0] - 1] + list(swap_ends)          # root = the frame before the first swap
        seq = tuple(map(tuple, pairs[e][:n[e]]))
        for k, f in enumerate(node_frames):
            key = (int(ball0[e]), seq[:k])
            r = int(starts[e] + f)
            rows.setdefault(key, []).append((r, int(bslot[r]), int(f), int(e)))
    keys = sorted(rows, key=lambda k: (k[0], len(k[1]), k[1]))
    X = np.stack([Z.get_orthogonal_selection((np.array([r[0] for r in rows[k]]),)).astype(np.float32).mean(0)
                  for k in keys])
    cup = np.array([rows[k][0][1] for k in keys])
    depth = np.array([len(k[1]) for k in keys])
    lf = g["lifts"]                                      # end-lift reward: 1 iff some end lift revealed the ball
    rew_ep = np.zeros(len(ends), np.int64)
    np.maximum.at(rew_ep, lf["episode"][:], lf["ball_here"][:].astype(np.int64))
    rew = np.array([np.mean([rew_ep[r[3]] for r in rows[k]]) for k in keys])
    start = np.array([k[0] for k in keys])
    tim = np.array([np.mean([r[2] for r in rows[k]]) for k in keys])     # frame index within the episode (20 fps)
    from sklearn.manifold import TSNE
    Y = TSNE(2, perplexity=15, metric="cosine", init="pca", random_state=a.seed).fit_transform(X)
    Y = Y - Y.mean(0)                                    # principal axis horizontal (t-SNE orientation is arbitrary)
    Y = Y @ np.linalg.svd(Y, full_matrices=False)[2].T
    idx = {k: i for i, k in enumerate(keys)}

    global CUP
    if a.same_size:
        CUP = ["#f1314b", "#ff9500", "#0048a6"]          # lab palette (docs/FIGURES.md): red, orange, dark blue
    apply(font_size=12)
    if a.same_size:      # slide layout (user 2026-12-03): 16:9, fixed axes box so the ball and time versions line up
        fig = plt.figure(figsize=(16, 9))
        ax = fig.add_axes([0.02, 0.07, 0.75, 0.83])
    else:
        fig, ax = plt.subplots(figsize=(18, 8))
    if a.colour == "time":
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        cmap = LinearSegmentedColormap.from_list("lab_time", ["#cdb3ff", "#0048a6"])
        norm = Normalize(tim.min(), tim.max())
        col = [cmap(norm(t)) for t in tim]
    elif a.colour == "swaps":
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("lab_time", ["#cdb3ff", "#0048a6"])
        col = [cmap(d / 4) for d in depth]
    elif a.colour == "reward":
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("lab_reward", ["#b3b3b3", "#0d948f"])
        col = [cmap(v) for v in rew]
    elif a.colour == "start":
        col = [CUP[c] for c in start]
    else:
        col = [CUP[c] for c in cup]
    for k, i in idx.items():                             # edges parent -> child
        if len(k[1]):
            j = idx.get((k[0], k[1][:-1]))
            if j is not None:
                ax.plot(*Y[[j, i]].T, color=col[i], lw=1.6, alpha=0.55, zorder=1)
    size = {d: 150 for d in range(5)} if a.same_size else {0: 520, 1: 260, 2: 150, 3: 90, 4: 60}
    for d in sorted(set(depth)):
        m = depth == d
        root = d == 0 and not a.same_size
        ax.scatter(*Y[m].T, s=size[d], c=[col[i] for i in np.where(m)[0]], edgecolor="black" if root else "white",
                   linewidth=2.5 if root else 0.8, zorder=3 + d)
    for k, i in idx.items():
        if not k[1] and not a.same_size:
            ax.annotate(f"start: ball {NAMES[k[0]]}", Y[i], xytext=(45, 30 - 26 * k[0]), textcoords="offset points",
                        fontsize=15, color=CUP[k[0]], va="center")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    hs = [Line2D([], [], marker="o", ls="", ms=12, color=CUP[c], label=f"ball under {NAMES[c]} cup") for c in range(3)]
    if a.colour == "start":
        hs = [Line2D([], [], marker="o", ls="", ms=12, color=CUP[c], label=f"ball started {NAMES[c]}")
              for c in range(3)]
    elif a.colour == "swaps":
        hs = [Line2D([], [], marker="o", ls="", ms=12, color=cmap(d / 4), label=f"{d} swap{'s' if d != 1 else ''}")
              for d in range(5)]
    elif a.colour == "reward":
        hs = [Line2D([], [], marker="o", ls="", ms=12, color=cmap(v), label=t)
              for v, t in [(0.0, "never rewarded"), (0.5, "rewarded half the time"), (1.0, "always rewarded")]]
    if not a.same_size:
        hs += [Line2D([], [], marker="o", ls="", ms=16, mfc="white", mec="black", mew=2.5, label="start (no swap yet)"),
               Line2D([], [], color=MUTED, lw=1.6, label="one swap")]
    if a.colour != "time":                                # time: no legend / colour bar (user 2026-12-03)
        ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=17 if a.same_size else 15)
    ax.set_title(a.name, fontsize=24, loc="left", pad=16)
    if a.same_size:                                      # identical data limits in every colouring
        lo, hi = Y.min(0), Y.max(0); pad = 0.03 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        fig.text(0.02, 0.025, f"t-SNE of the memory after each swap ({len(keys)} swap histories), each joined to the "
                 f"history one swap earlier. Colour = {CAPTION[a.colour]}.",
                 fontsize=13, color=MUTED, va="center")
    else:
      fig.text(0.01, -0.02, f"t-SNE of the memory at the end of every swap (one dot per distinct swap history, "
             f"{len(keys)} dots; training episodes whose start shows the ball under every cup), joined to the dot one "
             f"swap earlier.{'' if a.same_size else ' Dot size shrinks with the number of swaps so far (0-4).'} "
             + (f"Colour = time: the frame index of that swap's last frame in the episode (20 fps; averaged over the "
                f"episodes sharing the history), linear from light (frame {tim.min():.0f}) to dark (frame {tim.max():.0f})." if a.colour == "time" else
                "Colour = where the ball is (not given to the model)."), fontsize=11, color=MUTED, wrap=True, va="top")
    out = ROOT / "figures/official_figs" / f"tree_tsne_{a.key}{'_samesize' if a.same_size else ''}{'' if a.colour == 'ball' else '_' + a.colour}"
    if not a.same_size:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches=None if a.same_size else "tight")
    # 10-NN: do nodes with the ball under the same cup sit together?
    from sklearn.neighbors import NearestNeighbors
    nb = NearestNeighbors(n_neighbors=11, metric="cosine").fit(X).kneighbors(X, return_distance=False)[:, 1:]
    print(f"reward share per node: min {rew.min():.2f} median {np.median(rew):.2f} max {rew.max():.2f}")
    print(f"{out}.png  nodes {len(keys)} (depth counts {np.bincount(depth).tolist()}); 10-NN same ball cup "
          f"{(cup[nb] == cup[:, None]).mean():.2f}")


if __name__ == "__main__":
    main()

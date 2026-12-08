"""One OGBar v4 episode: SD3-VAE latents embedded in 2-D (t-SNE and plain PCA), consecutive frames joined by a line,
coloured by probe phase and by frame index. Privileged labels (probe_stage, bar_tilt) colour only.

    pixi run python scripts/tsne_ogbar_one_episode.py --episode 7
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import FAINT, HIGHLIGHT, INTERESTING, MUTED, apply  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--episode", type=int, default=7)
p.add_argument("--out", default="figures/ogbar_tsne_1ep")
a = p.parse_args()
g = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
c = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="r")
ends = g["episode_ends"][:]
s0, s1 = int(np.r_[0, ends[:-1]][a.episode]), int(ends[a.episode])
X = c["latents"][s0:s1].astype(np.float32).reshape(s1 - s0, -1)
seg, stg = g["segment_type"][s0:s1], g["probe_stage"][s0:s1]
stages, PROBE = list(g.attrs["probe_stages"]), list(g.attrs["play_segments"]).index("probe")
phase = np.full(len(X), "other", dtype=object)
for name in ("lift", "hold", "lower"):
    phase[(seg == PROBE) & (stg == stages.index(name))] = name
Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
Z = PCA(50, random_state=0).fit_transform(Xs)
emb = {"t-SNE (perplexity 30)": TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z),
       "PCA, first 2 components": Z[:, :2]}
col = {"other": FAINT, "lift": INTERESTING[1], "hold": HIGHLIGHT, "lower": INTERESTING[2]}

from matplotlib import pyplot as plt  # noqa: E402
apply()
fig, axes = plt.subplots(2, 2, figsize=(11, 10))
t = np.arange(len(X))
for r, (name, Y) in enumerate(emb.items()):
    seg_xy = np.stack([Y[:-1], Y[1:]], 1)
    # left: line coloured by probe phase of the later frame
    ax = axes[r, 0]
    ax.add_collection(LineCollection(seg_xy, colors=[col[ph] for ph in phase[1:]], linewidths=1.0))
    for ph in ("lift", "hold", "lower"):
        m = phase == ph
        ax.scatter(*Y[m].T, s=6, c=col[ph], lw=0, label=f"probe: {ph}" if r == 0 else None, zorder=3)
    ax.scatter(*Y[0], s=40, c="k", marker="o", zorder=4, label="frame 0" if r == 0 else None)
    ax.autoscale()
    ax.set_title(f"{name}: probe phase")
    # right: line coloured by frame index
    ax = axes[r, 1]
    lc = LineCollection(seg_xy, cmap="viridis", linewidths=1.0)
    lc.set_array(t[1:])
    ax.add_collection(lc)
    ax.autoscale()
    if r == 0:
        cb = fig.colorbar(lc, ax=axes[:, 1], fraction=0.03, pad=0.02)
        cb.set_label("frame (20 Hz)")
    ax.set_title(f"{name}: time")
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].legend(fontsize=7, loc="best", markerscale=2)
fig.suptitle(f"OGBar v4 training episode {a.episode}: SD3-VAE latents, consecutive frames joined "
             f"({len(X)} frames, c = {100 * g['com_offset'][s0]:+.1f} cm)", fontsize=9, color=MUTED)
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / f"ep{a.episode}.png")
# how big are the jumps? latent distance between consecutive frames vs typical distance
d = np.linalg.norm(np.diff(Xs, axis=0), axis=1)
print(out / f"ep{a.episode}.png")
print("consecutive-frame latent step: median %.1f, 99th pct %.1f, max %.1f | median distance between random frames %.1f"
      % (np.median(d), np.percentile(d, 99), d.max(),
         np.median(np.linalg.norm(Xs[np.random.default_rng(0).integers(0, len(Xs), 2000)] - Xs[np.random.default_rng(1).integers(0, len(Xs), 2000)], axis=1))))
big = np.argsort(-d)[:8]
print("largest steps at frames", sorted(big.tolist()), "phases", [phase[i] + "->" + phase[i + 1] for i in sorted(big)])

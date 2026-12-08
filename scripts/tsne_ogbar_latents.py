"""t-SNE of the frozen SD3-VAE latents (16 x 8 x 8 = 1,024 numbers per frame) of a few OGBar v4 training episodes,
coloured by when the bar is probed (lifted / held / lowered), by episode, and by the bar's tilt while held.

    pixi run python scripts/tsne_ogbar_latents.py [--episodes 0 3 5 6 7 8 9 11] [--stride 1]

Labels are privileged (`segment_type`, `probe_stage`, `bar_tilt`, `com_offset` of data/ogbar_v4_train.zarr) and are
used for colouring only. Latents: data/cache/ogbar_v4_train_sd3_64px.zarr. t-SNE on the first 50 principal
components of the standardised latents, perplexity 30, seed 0.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import FAINT, HIGHLIGHT, INK, INTERESTING, MUTED, OBVIOUS, RIVAL, apply  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, nargs="+", default=[0, 3, 5, 6, 7, 8, 9, 11])
p.add_argument("--stride", type=int, default=1)
p.add_argument("--out", default="figures/ogbar_tsne")
a = p.parse_args()

g = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
c = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="r")
ends = g["episode_ends"][:]
st0 = np.r_[0, ends[:-1]]
seg_names = list(g.attrs["play_segments"])
stage_names = list(g.attrs["probe_stages"])
PROBE = seg_names.index("probe")

X, ep_id, phase, tilt, com, frame = [], [], [], [], [], []
for e in a.episodes:
    idx = np.arange(st0[e], ends[e], a.stride)
    X.append(c["latents"].get_orthogonal_selection((idx,)).astype(np.float32).reshape(len(idx), -1))
    seg = g["segment_type"].get_orthogonal_selection((idx,))
    stg = g["probe_stage"].get_orthogonal_selection((idx,))
    ph = np.full(len(idx), "other", dtype=object)
    for name in ("lift", "hold", "lower"):
        ph[(seg == PROBE) & (stg == stage_names.index(name))] = name
    phase.append(ph)
    tilt.append(np.degrees(g["bar_tilt"].get_orthogonal_selection((idx,))))   # stored in radians
    com.append(g["com_offset"].get_orthogonal_selection((idx,)))
    ep_id.append(np.full(len(idx), e))
    frame.append(idx - st0[e])
X = np.concatenate(X)
ep_id, phase, tilt, com, frame = map(np.concatenate, (ep_id, phase, tilt, com, frame))
Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
Z = PCA(50, random_state=0).fit_transform(Xs)
Y = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z)

out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "tsne.npz", Y=Y, ep=ep_id, phase=phase.astype(str), tilt=tilt, com=com, frame=frame)

from matplotlib import pyplot as plt  # noqa: E402
apply()
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
# (a) probe phases
ax = axes[0]
ax.scatter(*Y[phase == "other"].T, s=2, c=FAINT, lw=0, label="not probing", rasterized=True)
for name, col in (("lift", INTERESTING[1]), ("hold", HIGHLIGHT), ("lower", INTERESTING[2])):
    m = phase == name
    ax.scatter(*Y[m].T, s=5, c=col, lw=0, label=f"probe: {name} ({m.sum()} frames)", rasterized=True)
ax.set_title("probe phase (bar lifted, held, lowered)")
ax.legend(markerscale=3, fontsize=7, loc="best")
# (b) episodes
ax = axes[1]
cols = INTERESTING + [RIVAL, HIGHLIGHT, OBVIOUS[1]]
for k, e in enumerate(a.episodes):
    m = ep_id == e
    ax.scatter(*Y[m].T, s=2, c=cols[k % len(cols)], lw=0, rasterized=True,
               label=f"ep {e} (c = {100 * com[m][0]:+.1f} cm)")
ax.set_title("episode (and its hidden COM offset c)")
ax.legend(markerscale=4, fontsize=7, loc="best")
# (c) tilt while the bar is held
ax = axes[2]
ax.scatter(*Y[phase == "other"].T, s=2, c=FAINT, lw=0, rasterized=True)
m = phase != "other"                                     # every probe frame: lift, hold, lower
sc = ax.scatter(*Y[m].T, s=6, c=np.clip(tilt[m], -60, 60), cmap="coolwarm", vmin=-60, vmax=60, lw=0, rasterized=True)
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("bar tilt during the probe (deg)")
ax.set_title("bar tilt during probes (sign = which end drops)")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle(f"t-SNE of SD3-VAE latents, OGBar v4 training episodes {', '.join(map(str, a.episodes))} "
             f"({len(Y)} frames, every {a.stride}{'st' if a.stride == 1 else 'th'} frame)", fontsize=9, color=MUTED)
fig.tight_layout()
fig.savefig(out / "tsne_probes.png")
print(out / "tsne_probes.png")

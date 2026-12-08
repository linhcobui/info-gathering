"""t-SNE of the OGBar memory at one k5 step (default 100 = raw frame 500), training episodes (2026-11-26).

Three representations of the same (episode, step) points, from the latent cache data/cache/ogbar_v4_k5_sd3_64px.zarr:
  z        SMT teacher memory smt_z/<smt> (512-d)
  b*       stage-2 bottleneck target mu(h(z)) of outputs/com_bottleneck/<bottleneck>/net.pt (8-d)
  b        carried b of the DMT updater, smt_z/<updater> (8-d)
Row 1 colour = c_view (CoM offset in cm, signed by which image side the bar's +x end is on at that frame; privileged,
read-out only). Row 2 colour = number of probe holds finished before that frame (what else the memory may encode).
Also prints 15-NN R^2 (5-fold by episode) of c_view and of the probe count from each representation.
Output: figures/ogbar_b/tsne_t<step>_<tag>.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr
from sklearn.manifold import TSNE
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "src"), str(ROOT / "scripts")]
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from figure_style import INTERESTING, RIVAL, apply  # noqa: E402
from ogbar.tilt import HALF_LENGTH, probe_events, project, quat_axis_x  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--smt", default="ogv4k5_smt_reward_unif0_fpd128l2k8_s0")
p.add_argument("--bottleneck", default="outputs/com_bottleneck/og_a4rr_b8_infomix")
p.add_argument("--updater", default="ogpost_a4rr_infomix_b8_s0")
p.add_argument("--step", type=int, default=100)
p.add_argument("--episodes", default="0:4500")
p.add_argument("--n", type=int, default=3000)
p.add_argument("--tag", default="a4rr")
a = p.parse_args()

g = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = g["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
re_ = st["episode_ends"][:]; rs = np.r_[0, re_[:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
T = a.step
eps = np.arange(*(int(v) for v in a.episodes.split(":")))
eps = eps[(e5[eps] - s5[eps]) > T]
eps = np.sort(np.random.default_rng(0).choice(eps, min(a.n, len(eps)), replace=False))
rows = s5[eps] + T
RI = g["raw_index"][:][rows]

c = st["com_offset"].get_orthogonal_selection((rs[eps],)).astype(float)
bp = st["bar_pos"].get_orthogonal_selection((RI,)).astype(float)
ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((RI,)).astype(float))
cv = 100 * c * np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1, -1)
nev = np.array([np.sum(np.array([q["hold_end"] for q in probe_events(st, int(e), rs, SN, GN)]) < 5 * T) for e in eps])

Z = g[f"smt_z/{a.smt}"].get_orthogonal_selection((rows,)).astype(np.float32)
hsd = torch.load(ROOT / a.bottleneck / "net.pt", map_location="cpu")
h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 16))
h.load_state_dict({k[2:]: v for k, v in hsd.items() if k.startswith("h.")})
with torch.no_grad():
    BS = h(torch.from_numpy(Z)).chunk(2, -1)[0].numpy()
B = g[f"smt_z/{a.updater}"].get_orthogonal_selection((rows,)).astype(np.float32)

reps = [("SMT z (512-d)", Z), (r"bottleneck target $b^*$ (8-d)", BS), ("carried $b$ (8-d, DMT)", B)]
apply(11)
cmap = LinearSegmentedColormap.from_list("div", [INTERESTING[0], "#e6e6e6", RIVAL])
fig, axs = plt.subplots(2, 3, figsize=(15, 9.6))
for j, (name, X) in enumerate(reps):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    r2 = {}
    for tn, y in (("c_view", cv), ("probes seen", nev.astype(float))):
        pr = cross_val_predict(KNeighborsRegressor(15), Xs, y, cv=KFold(5, shuffle=True, random_state=0))
        r2[tn] = 1 - ((pr - y) ** 2).mean() / y.var()
    print(f"{name}: 15-NN R2 c_view {r2['c_view']:.2f}, probes seen {r2['probes seen']:.2f}", flush=True)
    Y = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Xs)
    lim = np.percentile(np.abs(cv), 98)
    sc = axs[0, j].scatter(Y[:, 0], Y[:, 1], c=cv, cmap=cmap, vmin=-lim, vmax=lim, s=6, lw=0)
    axs[0, j].set_title(f"{name}\n15-NN $R^2$ of c_view {r2['c_view']:.2f}", fontsize=12)
    sc2 = axs[1, j].scatter(Y[:, 0], Y[:, 1], c=np.minimum(nev, 4), cmap="viridis", vmin=0, vmax=4, s=6, lw=0)
    axs[1, j].set_title(f"15-NN $R^2$ of probes seen {r2['probes seen']:.2f}", fontsize=12)
    for r in (0, 1):
        axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
fig.colorbar(sc, ax=axs[0], shrink=0.8, label="CoM in camera view, c_view (cm)")
fig.colorbar(sc2, ax=axs[1], shrink=0.8, label="probe holds finished before this frame (4 = 4+)")
fig.suptitle(f"OGBar memory at k5 step {T} (raw frame {5 * T}), {len(eps)} training episodes", fontsize=14)
out = ROOT / f"figures/ogbar_b/tsne_t{T}_{a.tag}.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")
print(out)

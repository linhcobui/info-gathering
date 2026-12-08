"""t-SNE of the OGBar SMT memory z_t (every k5 step t) for 5 training and 5 held-out episodes (2026-11-24).

z_t = teacher over frames 0..t (SmtSD3.memory_all_frames). One t-SNE per set (perplexity 30, on the 512-d z).
Colour = episode (legend: true CoM offset c, privileged, for reading only); line = consecutive steps; circle = step 0,
square = last step, star = first lift onset (actions-only detector, `lift_onset`). Also prints, in the 512-d space,
the fraction of each point's 10 nearest neighbours that come from the same episode, and the same with |dt| > 10 steps.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "src"), str(ROOT / "scripts")]
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import INTERESTING, MUTED, apply  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="logdir/smt_sd3/ogv4k5_smt_reward_unif0p1_s0")
p.add_argument("--ckpt", default="final.pt")
p.add_argument("--train-eps", default="0:5")
p.add_argument("--test-eps", default="4500:4505")
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default="figures/ogbar_b/tsne_smt_z")
a = p.parse_args()
model, ck = smt_from_checkpoint(ROOT / a.run / a.ckpt, map_location=a.device)
model.to(a.device)
g5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
gr = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="r")
er = gr["episode_ends"][:].astype(np.int64); sr = np.r_[0, er[:-1]]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
lift = gr["lift_onset"]
colours = [INTERESTING[0], INTERESTING[1], INTERESTING[2], INTERESTING[3], INTERESTING[4]]


def episode_z(ep):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.memory_all_frames(torch.from_numpy(g5["latents"][s5[ep]:e5[ep]]).to(a.device),
                                    torch.from_numpy(g5["action"][s5[ep]:e5[ep]].astype(np.float32)).to(a.device))
    lo = np.flatnonzero(lift[sr[ep]:er[ep]][:])
    return z.float().cpu().numpy(), (int(lo[0]) // 5 if len(lo) else None), float(st["com_offset"][sr[ep]])


apply()
fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
for ax, (name, spec) in zip(axes, [("training episodes", a.train_eps), ("held-out episodes", a.test_eps)]):
    eps = np.arange(*(int(v) for v in spec.split(":")))
    Z, ids, ts, info = [], [], [], []
    for ep in eps:
        z, l0, c = episode_z(ep)
        Z.append(z); ids.append(np.full(len(z), ep)); ts.append(np.arange(len(z))); info.append((l0, c))
    Z, ids, ts = np.concatenate(Z), np.concatenate(ids), np.concatenate(ts)
    nn_ = NearestNeighbors(n_neighbors=11).fit(Z)
    _, ix = nn_.kneighbors(Z)
    same = (ids[ix[:, 1:]] == ids[:, None])
    far = np.abs(ts[ix[:, 1:]] - ts[:, None]) > 10
    print(f"{name} {spec}: same-episode share of 10-NN {same.mean():.2f}; among neighbours > 10 steps apart "
          f"{(same & far).sum() / max(far.sum(), 1):.2f} (chance {1 / len(eps):.2f}); "
          f"mean |z_t - z_t+1| / mean |z_i - z_j| = "
          f"{np.mean([np.linalg.norm(np.diff(Z[ids == e], axis=0), axis=1).mean() for e in eps]) / np.linalg.norm(Z[::7, None] - Z[None, ::7], axis=-1).mean():.3f}",
          flush=True)
    Y = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
    for k, ep in enumerate(eps):
        m = ids == ep; y = Y[m]; col = colours[k]; l0, c = info[k]
        ax.plot(y[:, 0], y[:, 1], "-", color=col, lw=0.6, alpha=0.5)
        ax.scatter(y[:, 0], y[:, 1], s=5, color=col, label=f"ep {ep}  (c = {100 * c:+.1f} cm)")
        ax.scatter(*y[0], s=40, marker="o", facecolor="white", edgecolor=col, lw=1.2, zorder=3)
        ax.scatter(*y[-1], s=40, marker="s", color=col, zorder=3)
        if l0 is not None and l0 < len(y):
            ax.scatter(*y[l0], s=110, marker="*", color=col, edgecolor="black", lw=0.5, zorder=4)
    ax.set_title(f"{name} {spec}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, loc="best", markerscale=2)
fig.suptitle(f"SMT memory z_t, every k5 step ({Path(a.run).name}, step {ck.get('step')}); "
             "○ step 0, ■ last step, ★ first lift", fontsize=9, color=MUTED)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / f"{a.out}.{ext}", bbox_inches="tight")
print("wrote", ROOT / f"{a.out}.png")

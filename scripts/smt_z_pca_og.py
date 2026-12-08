"""PCA of the OGBar SMT memory z against the hidden CoM offset c, on TRAINING episodes (2026-11-30; for comparison
with DINO-WM features by another agent).

    pixi run python scripts/smt_z_pca_og.py [--ckpt ...] [--steps 20 50 100] [--n 2000] [--device cuda:1]

Run: logdir/smt_sd3/ogv4k5_smt_reward_unif0_fpd128l2k8_s0/final.pt (best non-privileged SMT: A4 recipe, 4,500 training
episodes, seated reward). Teacher z_T from k5 model steps 0..T (raw frame 5T; T = 20 is raw frame 100) with the real
actions, exactly as scripts/probe_suff_og.py. Same 2,000 training episodes (seed 0) per step.
Targets (privileged, scoring only):
  c       CoM offset (cm), episode constant
  c_view  c signed by which image side the bar's +x end is on at frame 5T (the camera cannot tell the ends apart)
Outputs: figures/ogbar_b/smt_z_pca.{png,json} and outputs/smt_z_export/smt_z_<run>.npz (z, c, c_view, episodes per
step) for downstream comparison.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from figure_style import MUTED, apply  # noqa: E402
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="logdir/smt_sd3/ogv4k5_smt_reward_unif0_fpd128l2k8_s0/final.pt")
p.add_argument("--steps", type=int, nargs="+", default=[20, 50, 100])
p.add_argument("--n", type=int, default=2000)
p.add_argument("--device", default="cuda:1")
a = p.parse_args()

g = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = g["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]; RI = g["raw_index"][:]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r"); re_ = st["episode_ends"][:]; rs = np.r_[0, re_[:-1]]
pool = np.arange(4500)
dev = torch.device(a.device)
m, ck = smt_from_checkpoint(ROOT / a.ckpt, map_location=dev)
m.to(dev)
run = Path(a.ckpt).parent.name

res, export = {}, {}
for T in a.steps:
    el = pool[(e5[pool] - s5[pool]) > T]
    eps = np.sort(np.random.default_rng(0).choice(el, min(a.n, len(el)), replace=False))
    Z = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
        for i in range(0, len(eps), 32):
            ee = eps[i:i + 32]
            x = torch.stack([m.norm_latent(torch.from_numpy(g["latents"][s5[k]:s5[k] + T + 1]).to(dev)) for k in ee])
            av = torch.stack([m.norm_action(torch.from_numpy(g["action"][s5[k]:s5[k] + T + 1].astype(np.float32)).to(dev))
                              for k in ee])
            ends = torch.full((len(ee), 1), T, dtype=torch.long, device=dev)
            Z.append(m.teacher_z(x, m.incoming(av), ends, window=max(m.window, T + 1))[:, 0].float().cpu().numpy())
    z = np.concatenate(Z)
    r = RI[s5[eps] + T]
    c = 100 * st["com_offset"].get_orthogonal_selection((rs[eps],)).astype(float)
    bp = st["bar_pos"].get_orthogonal_selection((r,)).astype(float)
    ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((r,)).astype(float))
    cv = c * np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1, -1)
    zs = StandardScaler().fit_transform(z)
    pca = PCA(10, random_state=0).fit(zs)
    P = pca.transform(zs)
    kf = KFold(5, shuffle=True, random_state=0)
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 8)))
    r2 = lambda pr, y: float(1 - ((pr - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    d = dict(n=int(len(eps)), raw_frame=5 * T, z_dim=int(z.shape[1]),
             ev=pca.explained_variance_ratio_.round(4).tolist(),
             r_pc_c=[float(np.corrcoef(P[:, j], c)[0, 1]) for j in range(10)],
             r_pc_cview=[float(np.corrcoef(P[:, j], cv)[0, 1]) for j in range(10)],
             r_pc_abs_c=[float(np.corrcoef(P[:, j], np.abs(c))[0, 1]) for j in range(10)],
             ridge_r2_c=r2(cross_val_predict(ridge(), z, c, cv=kf), c),
             ridge_r2_cview=r2(cross_val_predict(ridge(), z, cv, cv=kf), cv),
             ridge_r2_abs_c=r2(cross_val_predict(ridge(), z, np.abs(c), cv=kf), np.abs(c)),
             ridge_r2_cview_top10pc=r2(cross_val_predict(ridge(), P, cv, cv=kf), cv))
    res[T] = d
    export[f"z_T{T}"], export[f"eps_T{T}"], export[f"c_T{T}"], export[f"cview_T{T}"] = z.astype(np.float32), eps, c, cv
    res[T]["_P"], res[T]["_c"], res[T]["_cv"] = P, c, cv
    print(f"T {T} (frame {5 * T}), {len(eps)} training eps, z dim {z.shape[1]} | PC var {np.round(d['ev'][:5], 3)} | "
          f"r(PC1..5, c_view) {np.round(d['r_pc_cview'][:5], 2)} | r(PC1..5, c) {np.round(d['r_pc_c'][:5], 2)} | "
          f"ridge R2: c_view {d['ridge_r2_cview']:.3f}, c {d['ridge_r2_c']:.3f}, |c| {d['ridge_r2_abs_c']:.3f}, "
          f"c_view from top-10 PCs {d['ridge_r2_cview_top10pc']:.3f}", flush=True)

eo = ROOT / "outputs/smt_z_export"
eo.mkdir(parents=True, exist_ok=True)
np.savez(eo / f"smt_z_{run}.npz", **export, steps=np.array(a.steps), ckpt=a.ckpt)

from matplotlib import pyplot as plt  # noqa: E402
apply()
fig, axes = plt.subplots(2, len(a.steps), figsize=(4.4 * len(a.steps), 8))
for j, T in enumerate(a.steps):
    d = res[T]
    P, cv = d["_P"], d["_cv"]
    k = int(np.argmax(np.abs(d["r_pc_cview"][:10])))
    ax = axes[0, j]
    sc = ax.scatter(P[:, 0], P[:, 1], c=np.clip(cv, -12.6, 12.6), cmap="coolwarm", vmin=-12.6, vmax=12.6, s=6, lw=0)
    ax.set_xlabel(f"PC1 ({100 * d['ev'][0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100 * d['ev'][1]:.0f}%)")
    ax.set_title(f"model step {T} (raw frame {5 * T}): PC1 vs PC2, colour = c_view\n"
                 f"r(PC1, c_view) {d['r_pc_cview'][0]:+.2f}, r(PC2, c_view) {d['r_pc_cview'][1]:+.2f}", fontsize=8.5)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02).set_label("c_view (cm)")
    ax = axes[1, j]
    ax.scatter(cv, P[:, k], s=6, lw=0, c="#ff9500", alpha=0.7)
    ax.set_xlabel("c_view (cm)"); ax.set_ylabel(f"PC{k + 1} ({100 * d['ev'][k]:.0f}%)")
    ax.set_title(f"best single PC: r = {d['r_pc_cview'][k]:+.2f}\nlinear read-out from all of z: CV R² {d['ridge_r2_cview']:.2f}",
                 fontsize=8.5)
fig.suptitle(f"SMT memory z vs hidden CoM, {res[a.steps[0]]['n']} training episodes, run {run}", fontsize=9, color=MUTED)
fig.tight_layout()
out = ROOT / "figures/ogbar_b/smt_z_pca.png"
fig.savefig(out, dpi=150)
json.dump({"ckpt": a.ckpt, "train_step": ck.get("step"),
           "steps": {str(T): {k: v for k, v in d.items() if not k.startswith("_")} for T, d in res.items()}},
          open(ROOT / "figures/ogbar_b/smt_z_pca.json", "w"), indent=1)
print(out)

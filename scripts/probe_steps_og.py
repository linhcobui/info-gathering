"""c in z on TRAINING episodes at fixed model steps (OGBar v4 SMT, 2026-11-24; c privileged, read-out only).
Generalises scripts/probe_step0_og.py (same numbers at step 0): teacher z_t at k5 step t (frames 0..t, real actions)
for training episodes 0-399 that are longer than t; c_view = CoM offset signed by which image side the bar's +x end is
on AT that frame. Reports z spread across episodes, |r| of the top 5 PCs of standardised z with c_view, and ridge R2
(RidgeCV, 5-fold KFold across episodes). Targets of the Oct v3_400_gaussian run: step 0 >= 0.47 (10k) / 0.72 (20k),
step 100 >= 0.82 (10k) / 0.85 (20k).
Usage: probe_steps_og.py CKPT [CKPT ...] [--steps 0 100]"""
import os as _os
OGV = _os.environ.get("OGBAR_VER", "v4")   # OGBar store version: v4, or v5 = two-tone bar (2026-12-02)
import argparse, sys, numpy as np, torch, zarr
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import smt_from_checkpoint
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
p = argparse.ArgumentParser(); p.add_argument("ckpts", nargs="+"); p.add_argument("--steps", type=int, nargs="+", default=[0, 100])
p.add_argument("--episodes", default="0:400"); p.add_argument("--cache", default=f"data/cache/ogbar_{OGV}_k5_sd3_64px.zarr"); a = p.parse_args()
g = zarr.open_group(ROOT / a.cache, mode="r"); e = g["episode_ends"][:]; s = np.r_[0, e[:-1]]
RI = g["raw_index"][:]
st = zarr.open_group(ROOT / f"data/ogbar_{OGV}_train.zarr", mode="r"); re_ = st["episode_ends"][:]; rs = np.r_[0, re_[:-1]]
eps_all = np.arange(*(int(v) for v in a.episodes.split(":")))
for run in a.ckpts:
    m, ck = smt_from_checkpoint(ROOT / run, map_location="cuda:0"); m.cuda()
    for T in a.steps:
        eps = eps_all[(e[eps_all] - s[eps_all]) > T]
        rows = s[eps] + T
        r = RI[rows]
        c = st["com_offset"].get_orthogonal_selection((rs[eps],)).astype(float)
        bp = st["bar_pos"].get_orthogonal_selection((r,)).astype(float)
        ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((r,)).astype(float))
        cv = 100 * c * np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1, -1)
        Z = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(eps), 32):
                ee = eps[i:i + 32]
                x = torch.stack([m.norm_latent(torch.from_numpy(g["latents"][s[k]:s[k] + T + 1]).cuda()) for k in ee])
                av = torch.stack([m.norm_action(torch.from_numpy(g["action"][s[k]:s[k] + T + 1].astype(np.float32)).cuda()) for k in ee])
                ends = torch.full((len(ee), 1), T, dtype=torch.long, device="cuda")
                Z.append(m.teacher_z(x, m.incoming(av), ends, window=max(m.window, T + 1))[:, 0].float().cpu().numpy())
        z = np.concatenate(Z)
        zs = (z - z.mean(0)) / (z.std(0) + 1e-6)
        P = PCA(5).fit_transform(zs)
        rr = [abs(np.corrcoef(P[:, k], cv)[0, 1]) for k in range(5)]
        pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 5, 8)), z, cv, cv=KFold(5, shuffle=True, random_state=0))
        print(f"{run} train-step {ck.get('step')} model step {T} ({len(eps)} eps): z spread {z.var(0).mean():.4f}; "
              f"|r(PC1..5, c_view)| {np.round(rr, 2)}; ridge R2 {1 - ((pred - cv) ** 2).mean() / cv.var():.2f}", flush=True)

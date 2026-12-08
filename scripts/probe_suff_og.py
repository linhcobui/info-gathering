"""Sufficiency probes of an OGBar SMT memory z on TRAINING episodes (user 2026-11-28; c privileged, read-out only).

    pixi run python scripts/probe_suff_og.py CKPT [CKPT ...] [--steps 50 100 150] [--n 2000] [--device cuda:1]

For each checkpoint and each k5 model step T: teacher z_T (frames 0..T, real actions) of n training episodes drawn
from 0-4499 (seed 0, only episodes longer than T; the same episodes for every checkpoint). Read-outs, 5-fold
cross-validated across episodes (one row per episode), features standardised:
  linear     RidgeCV (alpha by inner CV over 1e-2..1e5)
  nonlinear  MLP 512 -> 256 -> 256 -> out (sklearn, ReLU, early stopping on 10 % of the fold)
  kNN        15 nearest neighbours (Euclidean, standardised z)
Targets:
  c_view     CoM offset (cm) signed by which image side the bar's +x end is on at frame 5T (camera cannot tell the
             bar's ends apart, so this is the c a memory can hold); R^2
  |c|        how far the CoM is from the bar centre (cm); R^2
  sign       sign(c_view) from the sign of the c_view read-out; accuracy (0.5 = chance)
  yaw        bar yaw mod 180 deg as (cos 2θ, sin 2θ), VISIBLE in the frame (sanity, not memory); R^2 averaged
R^2 = 1 - MSE / variance of the target (0 = predicting the mean, 1 = exact).
Writes figures/ogbar_b/probe_suff_<tag>.csv (appends) and prints one line per (checkpoint, step, probe).
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--steps", type=int, nargs="+", default=[50, 100, 150])
p.add_argument("--n", type=int, default=2000)
p.add_argument("--episodes", default="0:4500")
p.add_argument("--device", default="cuda:1")
p.add_argument("--tag", default="nce")
a = p.parse_args()

g = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = g["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]; RI = g["raw_index"][:]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r"); re_ = st["episode_ends"][:]; rs = np.r_[0, re_[:-1]]
pool = np.arange(*(int(v) for v in a.episodes.split(":")))


def targets(eps, T):
    r = RI[s5[eps] + T]
    c = st["com_offset"].get_orthogonal_selection((rs[eps],)).astype(float)
    bp = st["bar_pos"].get_orthogonal_selection((r,)).astype(float)
    ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((r,)).astype(float))
    cv = 100 * c * np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1, -1)
    yaw = np.arctan2(ax[:, 1], ax[:, 0])
    return cv, np.abs(cv), np.stack([np.cos(2 * yaw), np.sin(2 * yaw)], 1)


def probes():
    return dict(linear=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 8))),
                nonlinear=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3, early_stopping=True,
                                                                       max_iter=500, random_state=0)),
                kNN=make_pipeline(StandardScaler(), KNeighborsRegressor(15)))


def r2(pred, y):
    y2, p2 = y.reshape(len(y), -1), pred.reshape(len(y), -1)
    return float(np.mean(1 - ((p2 - y2) ** 2).mean(0) / y2.var(0)))


out = ROOT / f"figures/ogbar_b/probe_suff_{a.tag}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
if not out.exists():
    out.write_text("ckpt,train_step,model_step,n_eps,probe,c_view_r2,abs_c_r2,sign_acc,yaw_r2\n")
dev = torch.device(a.device)
for ck_path in a.ckpts:
    m, ck = smt_from_checkpoint(ROOT / ck_path, map_location=dev)
    m.to(dev)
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
        cv, ac, yw = targets(eps, T)
        kf = KFold(5, shuffle=True, random_state=0)
        for name, est in probes().items():
            pc = cross_val_predict(est, z, cv, cv=kf)
            pa = cross_val_predict(probes()[name], z, ac, cv=kf)
            py = cross_val_predict(probes()[name], z, yw, cv=kf)
            row = (r2(pc, cv), r2(pa, ac), float((np.sign(pc) == np.sign(cv)).mean()), r2(py, yw))
            print(f"{ck_path} train-step {ck.get('step')} model step {T} ({len(eps)} eps) {name:9s}: "
                  f"c_view R2 {row[0]:.3f}  |c| R2 {row[1]:.3f}  sign acc {row[2]:.3f}  yaw R2 {row[3]:.3f}", flush=True)
            with out.open("a") as f:
                f.write(f"{ck_path},{ck.get('step')},{T},{len(eps)},{name}," + ",".join(f"{v:.4f}" for v in row) + "\n")
    del m
    torch.cuda.empty_cache()

"""Per-episode CoM probe of an OGBar SMT checkpoint, the way the Oct run was probed (belief_midframe_ogbar.py):
one teacher z per episode at step 0 / middle / last, ridge (alpha by inner CV), 5-fold CV across episodes. R^2 for
c, c_view (c signed by which image side the bar's +x end is on) and |c|, on the run's training episodes and held-out
4,500-4,999. Privileged labels, evaluation only (user 2026-11-22).

    pixi run python scripts/probe_com_episode_og.py logdir/smt_sd3/<run>/latest.pt [--device cuda:1] [--n-train 400]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x  # noqa: E402
from world_model.models.smt_sd3.data import EpisodeAnchors  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--device", default="cuda:1")
p.add_argument("--n-train", type=int, default=400)
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()
dev = torch.device(a.device)
model, ck = smt_from_checkpoint(ROOT / a.ckpt)
model = model.to(dev).eval()
data = EpisodeAnchors(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", 0,
                      action_key=ck["config"]["arguments"].get("action_key") or "action")
c5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
ri = c5["raw_index"][:]; s5 = np.r_[0, c5["episode_ends"][:-1]]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r"); rs_ = np.r_[0, st["episode_ends"][:-1]]
com = st["com_offset"]
tr = ck["config"]["arguments"].get("train_episodes") or "0:4500"
lo, hi = (int(v) for v in tr.split(":"))
rng = np.random.default_rng(0)
train_eps = np.arange(lo, hi) if hi - lo <= a.n_train else np.sort(rng.choice(np.arange(lo, hi), a.n_train, replace=False))
print(f"ckpt {a.ckpt} step {ck['step']} train_episodes {tr}")


def zs(eps, where):
    t = np.array([{"start": 0, "mid": data.lengths[e] // 2, "last": data.lengths[e] - 2}[where] for e in eps])
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(eps), a.batch):
            b = {k: v.to(dev) for k, v in data.gather(eps[i:i + a.batch], t[i:i + a.batch]).items()}
            x = model.norm_latent(b["latents"]); act = model.norm_action(b["action"])
            out.append(model.teacher_z(x, model.incoming(act), b["t"][:, None])[:, 0].float().cpu().numpy())
    return np.concatenate(out).reshape(len(eps), -1), t


print("| episodes | step | R² c | R² c_view | R² abs c |")
print("|---|---|---|---|---|")
for name, eps in ((f"train ({len(train_eps)})", train_eps), ("held-out (500)", np.arange(4500, 5000))):
    c = np.array([float(com[rs_[e]]) for e in eps])
    for where in ("start", "mid", "last"):
        Z, t = zs(eps, where)
        rows = ri[s5[eps] + t]
        bp = st["bar_pos"].get_orthogonal_selection((rows,)).astype(np.float64)
        ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((rows,)).astype(np.float64))
        sgn = np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1.0, -1.0)
        r = []
        for y in (c, c * sgn, np.abs(c)):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 8)))
            pr = cross_val_predict(m, Z, y, cv=KFold(5, shuffle=True, random_state=0))
            r.append(1 - ((pr - y) ** 2).mean() / y.var())
        print(f"| {name} | {where} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} |", flush=True)

"""Can the held bar's tilt be read linearly from (pooled) SD3 latents? (OGBar v4, 2026-11-24; the SD3 version of the
DINO check scripts/tilt_probe_tokens.py from the other machine: all patches 0.94, 4x4 average 0.95, learned pool 0.84.)

Frames: every 5th raw frame inside probe holds (the bar held up, tilted by its CoM) of training episodes 0..N-1, up to
--max-frames. Labels (privileged, read-out only): image-plane tilt angle in degrees (ogbar.tilt.image_tilt, + = image-
right end higher) on side-on frames (projected bar length >= 70 % of its maximum), and |tilt| on all held frames.
Features from the SD3 latent (16 x 8 x 8): full (1,024), 4x4 average pool (256), 2x2 average pool (64), global mean (16),
and the best single 8x8 cell (16) as a "one head copies one cell" reference. Ridge (alphas 1e-2..1e5, standardised
features), 5-fold GroupKFold by episode; R^2 of the out-of-fold predictions.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, image_tilt, probe_events, project, quat_axis_x  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=400)
p.add_argument("--max-frames", type=int, default=6000)
a = p.parse_args()
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
cr = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="r")
ends = st["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
rows, grp = [], []
for ep in range(a.episodes):
    for q in probe_events(st, ep, starts, SN, GN):
        f = np.arange(q["hold_start"], q["hold_end"] + 1, 5)
        rows += list(starts[ep] + f); grp += [ep] * len(f)
rows, grp = np.array(rows), np.array(grp)
if len(rows) > a.max_frames:
    keep = np.sort(np.random.default_rng(0).choice(len(rows), a.max_frames, replace=False))
    rows, grp = rows[keep], grp[keep]
bp = st["bar_pos"].get_orthogonal_selection((rows,)).astype(np.float64)
bq = st["bar_quat"].get_orthogonal_selection((rows,)).astype(np.float64)
tilt = image_tilt(bp, bq)
ax = quat_axis_x(bq)
plen = np.linalg.norm(project(bp + HALF_LENGTH * ax) - project(bp - HALF_LENGTH * ax), axis=1)
side = plen >= 0.7 * plen.max()
lat = torch.from_numpy(cr["latents"].get_orthogonal_selection((rows,)).astype(np.float32))      # (N, 16, 8, 8)
feats = {"full latent (1,024)": lat.flatten(1),
         "4x4 average pool (256)": F.adaptive_avg_pool2d(lat, 4).flatten(1),
         "2x2 average pool (64)": F.adaptive_avg_pool2d(lat, 2).flatten(1),
         "global mean (16)": lat.mean((2, 3))}


def r2(X, y, m):
    X, y, g = X[m], y[m], grp[m]
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        pred[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 8))).fit(X[tr], y[tr]).predict(X[te])
    return 1 - ((pred - y) ** 2).mean() / y.var()


allm = np.ones(len(rows), bool)
# best single cell (what one attention head could copy exactly)
cells = lat.flatten(2).transpose(1, 2).numpy()                                                     # (N, 64, 16)
best = max(range(64), key=lambda c: r2(cells[:, c], np.abs(tilt), allm))
feats[f"best single 8x8 cell #{best} (16)"] = torch.from_numpy(cells[:, best])
print(f"{len(rows)} held frames from {len(np.unique(grp))} episodes; side-on {side.sum()}; |tilt| mean "
      f"{np.abs(tilt).mean():.1f} deg, sd of tilt on side-on {tilt[side].std():.1f} deg")
print("| features | R² of the image-plane angle (side-on frames) | R² of abs tilt (all held frames) |")
print("|---|---|---|")
for name, X in feats.items():
    X = X.numpy()
    print(f"| {name} | {r2(X, tilt, side):.3f} | {r2(X, np.abs(tilt), allm):.3f} |", flush=True)

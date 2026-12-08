"""How much of the SD3 64 px latent does the bar (and its tilt) move? OGBar v4, k5 steps (what the SMT sees), 2026-11-24.
The SD3 counterpart of the Oct DINO numbers (docs/OGBAR_SMT.md): bar on 8-9 % of the 256 patches, 18 % of the
step-to-step change in DINO tokens, 24 % at lift onsets.

Latent x = SD3 latent (16 x 8 x 8 = 1,024 numbers), standardised per channel with training statistics (as the SMT).
- norms: ||x||_2 per frame, ||x_{t+1} - x_t||_2 per k5 step (all steps / steps holding a lift onset / probe-hold steps)
- bar cells: the 8 x 8 cells (8 x 8 px each) the projected bar segment passes through (privileged pose, read-out only)
- share of the change: sum over bar cells of |dx|^2 / total |dx|^2, all steps and lift-onset steps
- tilt share of the latent (held frames): R^2 of all 1,024 numbers jointly (variance-weighted) from bar pose alone
  (position, yaw) vs pose + tilt features (tilt, |tilt|); the gain is the part of the latent that only the tilt explains.
"""
import sys
from pathlib import Path

import numpy as np
import zarr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, image_tilt, probe_events, project, quat_axis_x  # noqa: E402

N_EP = 100
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
g5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
gr = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="r")
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
er = st["episode_ends"][:].astype(np.int64); sr = np.r_[0, er[:-1]]
RI = g5["raw_index"][:]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
lat_all = g5["latents"][: e5[N_EP - 1]].astype(np.float32)                                  # (M, 16, 8, 8)
mu = lat_all.mean((0, 2, 3), keepdims=True); sd = lat_all.std((0, 2, 3), keepdims=True)
X = (lat_all - mu) / sd
onset = gr["lift_onset"][:].astype(bool)
raw = RI[: e5[N_EP - 1]]
bp = st["bar_pos"].get_orthogonal_selection((raw,)).astype(np.float64)
bq = st["bar_quat"].get_orthogonal_selection((raw,)).astype(np.float64)
ax = quat_axis_x(bq)
A, B = project(bp + HALF_LENGTH * ax), project(bp - HALF_LENGTH * ax)
s_ = np.linspace(0, 1, 64)[None, :, None]
pts = A[:, None] + s_ * (B - A)[:, None]                                                     # (M, 64, 2) pixels
cell = np.zeros((len(raw), 8, 8), bool)
ok = (pts >= 0) & (pts < 64)
for i in range(len(raw)):
    p = pts[i][ok[i].all(1)].astype(int) // 8
    cell[i, p[:, 1], p[:, 0]] = True                                                         # v = row, u = column
tilt = image_tilt(bp, bq)
yaw = np.arctan2(ax[:, 1], ax[:, 0])

dx2, on_step, hold_step, barshare, epi = [], [], [], [], []
held = np.zeros(len(raw), bool)
for ep in range(N_EP):
    a, b = s5[ep], e5[ep]
    for q in probe_events(st, ep, sr, SN, GN):
        j0, j1 = q["hold_start"] // 5 + 1, q["hold_end"] // 5
        held[a + j0:a + j1 + 1] = True
    d = (X[a + 1:b] - X[a:b - 1]) ** 2                                                         # (L-1, 16, 8, 8)
    bc = cell[a:b - 1] | cell[a + 1:b]                                                       # bar cells at either end
    dx2.append(d.sum((1, 2, 3)))
    barshare.append((d.sum(1) * bc).sum((1, 2)))
    r0 = RI[a:b - 1]
    on_step.append(np.array([onset[r:r + 5].any() for r in r0]))
    hold_step.append(held[a:b - 1] & held[a + 1:b])
    epi.append(np.full(b - a - 1, ep))
dx2, barshare, on_step, hold_step = map(np.concatenate, (dx2, barshare, on_step, hold_step))
norm = np.sqrt((X.reshape(len(X), -1) ** 2).sum(1))
print(f"{N_EP} training episodes, {len(X)} k5 frames, {len(dx2)} steps; standardised SD3 latent, 1,024 numbers")
print("| quantity | all steps | lift-onset steps | probe-hold steps |")
print("|---|---|---|---|")
print(f"| frame norm ||x||_2 (mean ± sd) | {norm.mean():.1f} ± {norm.std():.1f} | | |")
print(f"| step change ||x_t+1 - x_t||_2 (mean) | {np.sqrt(dx2).mean():.2f} | {np.sqrt(dx2[on_step]).mean():.2f} | "
      f"{np.sqrt(dx2[hold_step]).mean():.2f} |")
print(f"| step change / frame norm | {np.sqrt(dx2).mean() / norm.mean():.3f} | {np.sqrt(dx2[on_step]).mean() / norm.mean():.3f} | "
      f"{np.sqrt(dx2[hold_step]).mean() / norm.mean():.3f} |")
print(f"| bar cells (of 64) | {cell.sum((1, 2)).mean():.1f} ({100 * cell.mean():.1f} %) | | |")
print(f"| share of the change in bar cells | {100 * barshare.sum() / dx2.sum():.1f} % | "
      f"{100 * barshare[on_step].sum() / dx2[on_step].sum():.1f} % | {100 * barshare[hold_step].sum() / dx2[hold_step].sum():.1f} % |")
print(f"| steps | {len(dx2)} | {on_step.sum()} | {hold_step.sum()} |")

# tilt's own share of the latent on held frames: variance of all 1,024 numbers explained by pose vs pose + tilt
H = np.flatnonzero(held)
Y = X[H].reshape(len(H), -1); grp = np.repeat(np.arange(N_EP), np.diff(np.r_[0, e5[:N_EP]]))[H]
P = np.c_[bp[H], np.sin(yaw[H]), np.cos(yaw[H]), (A[H] + B[H]) / 2]
Tf = np.c_[np.radians(tilt[H]), np.abs(np.radians(tilt[H]))]
def r2(F):
    pred = np.zeros_like(Y)
    for tr, te in GroupKFold(5).split(F, Y, grp):
        pred[te] = Ridge(1e-3).fit(F[tr], Y[tr]).predict(F[te])
    return 1 - ((pred - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
r_pose, r_both = r2(P), r2(np.c_[P, Tf])
print(f"\nheld frames {len(H)}: variance of the whole latent explained (linear, 5-fold by episode): pose {r_pose:.3f}, "
      f"pose + tilt {r_both:.3f}, tilt adds {r_both - r_pose:.3f}; tilt alone {r2(Tf):.3f}")

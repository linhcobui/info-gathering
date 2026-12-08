"""Can a WEIGHTED 2-norm on the SD3 latent measure bar-tilt error, or does it need a nonlinear map? (user 2026-11-28)

A weighted 2-norm d(x, x') = (x - x')^T W (x - x') with W = L^T L is the plain 2-norm after a LINEAR map L. So it can
track the tilt difference |a(x) - a(x')| only as well as tilt is LINEARLY readable from the latent; a nonlinear metric
(a learned g, d = |g(x) - g(x')|) is needed when only a nonlinear read-out works. Privileged tilt is used here for the
diagnostic only.

Data: OGBar v4 k5 latent cache (what the SMT / WM see), training episodes 0..N-1, frames during probe holds (bar
lifted, tilt visible). x = standardised SD3 latent (16 x 8 x 8 = 1,024 numbers). a = image tilt in degrees (the recall
eval's quantity), read out as (cos 2a, sin 2a) so +-90 deg wrap is harmless (as the pixel TiltReader).

(1) GLOBAL read-out of a from one latent, 5-fold by episode: linear (ridge), MLP (512, 256), 15-NN on standardised x,
    and a small CNN over the 16-channel 8 x 8 latent. Mean |angle error| (deg) and R^2 of (cos 2a, sin 2a).
(2) LOCAL (what a prediction error looks like): pairs of held frames from different episodes whose bar sits at the same
    image place (midpoint within 3 px) and the same world yaw (within 5 deg mod 180), so they differ mainly by tilt.
    How well does each distance rank the pairs by |a_i - a_j| (Spearman rho; held-out folds by episode)?
      isotropic   ||x_i - x_j||^2            (the current MSE)
      weighted    ||L (x_i - x_j)||^2, L = the fold's linear read-out (rank 2)
      nonlinear   |angle(g(x_i)) - angle(g(x_j))|, g = the fold's CNN read-out
Output: printed tables + figures/ogbar_b/diag_tilt_metric.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, image_tilt, probe_events, project, quat_axis_x  # noqa: E402

N_EP, DEV = int(sys.argv[1]) if len(sys.argv) > 1 else 600, "cuda:1"
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
g5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
er = st["episode_ends"][:].astype(np.int64); sr = np.r_[0, er[:-1]]
RI = g5["raw_index"][:]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
held, epi = [], []
for ep in range(N_EP):
    for q in probe_events(st, ep, sr, SN, GN):
        j0, j1 = q["hold_start"] // 5 + 1, q["hold_end"] // 5
        held += list(range(s5[ep] + j0, s5[ep] + j1 + 1)); epi += [ep] * (j1 - j0 + 1)
H, grp = np.array(held), np.array(epi)
lat = g5["latents"].get_orthogonal_selection((H,)).astype(np.float32)                         # (n, 16, 8, 8)
mu = lat.mean((0, 2, 3), keepdims=True); sd = lat.std((0, 2, 3), keepdims=True)
Xc = (lat - mu) / sd
X = Xc.reshape(len(H), -1)
raw = RI[H]
bp = st["bar_pos"].get_orthogonal_selection((raw,)).astype(np.float64)
bq = st["bar_quat"].get_orthogonal_selection((raw,)).astype(np.float64)
a = image_tilt(bp, bq)
ax = quat_axis_x(bq)
mid = (project(bp + HALF_LENGTH * ax) + project(bp - HALF_LENGTH * ax)) / 2
yaw = np.degrees(np.arctan2(ax[:, 1], ax[:, 0])) % 180
Y = np.c_[np.cos(np.radians(2 * a)), np.sin(np.radians(2 * a))]
ang = lambda y: np.degrees(np.arctan2(y[:, 1], y[:, 0])) / 2
aerr = lambda p, t: np.abs((p - t + 90) % 180 - 90)
print(f"{N_EP} training episodes, {len(H)} held frames; image tilt sd {a.std():.1f} deg, |tilt| mean {np.abs(a).mean():.1f} deg")


class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
                            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
                            nn.Linear(128 * 16, 256), nn.SiLU(), nn.Linear(256, 2))

    def forward(s, x):
        return s.f(x)


def fit_cnn(xtr, ytr):
    torch.manual_seed(0)
    m = CNN().to(DEV); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    xt, yt = torch.from_numpy(xtr).to(DEV), torch.from_numpy(ytr).float().to(DEV)
    for it in range(4000):
        i = torch.randint(0, len(xt), (256,), device=DEV)
        loss = (m(xt[i]) - yt[i]).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


models = dict(linear=lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 7))),
              MLP=lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(512, 256), alpha=1e-3,
                                                                       early_stopping=True, max_iter=300, random_state=0)),
              kNN=lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(15)))
pred = {k: np.zeros_like(Y) for k in [*models, "CNN"]}
folds = list(GroupKFold(5).split(X, Y, grp))
lin_maps, cnns = [], []
for tr, te in folds:
    for k, f in models.items():
        m = f().fit(X[tr], Y[tr]); pred[k][te] = m.predict(X[te])
        if k == "linear":
            lin_maps.append(m)
    c = fit_cnn(Xc[tr], Y[tr]); cnns.append(c)
    with torch.no_grad():
        pred["CNN"][te] = c(torch.from_numpy(Xc[te]).to(DEV)).cpu().numpy()
res = {"n_frames": int(len(H)), "global": {}, "local": {}}
print("\n(1) global read-out of image tilt from ONE latent (held frames, 5-fold by episode)")
print("| read-out | mean abs angle error (deg) | median (deg) | within 5 deg | R^2 (cos 2a, sin 2a) |\n|---|---|---|---|---|")
print(f"| predict the mean tilt | {aerr(np.full_like(a, ang(Y.mean(0, keepdims=True))[0]), a).mean():.1f} | | | 0 |")
for k, p in pred.items():
    e = aerr(ang(p), a)
    r2 = float(np.mean(1 - ((p - Y) ** 2).mean(0) / Y.var(0)))
    res["global"][k] = dict(mae=float(e.mean()), med=float(np.median(e)), w5=float((e <= 5).mean()), r2=r2)
    print(f"| {k} | {e.mean():.1f} | {np.median(e):.1f} | {(e <= 5).mean():.2f} | {r2:.3f} |")

# (2) pose-matched pairs across episodes, both frames in the same test fold
rng = np.random.default_rng(0)
rows = []
for fi, (tr, te) in enumerate(folds):
    te = np.asarray(te)
    for _ in range(40):
        i, j = rng.choice(te, 4000), rng.choice(te, 4000)
        ok = (grp[i] != grp[j]) & (np.linalg.norm(mid[i] - mid[j], axis=1) < 3) & \
             (np.abs((yaw[i] - yaw[j] + 90) % 180 - 90) < 5)
        rows += [(fi, u, v) for u, v in zip(i[ok], j[ok])]
P = np.array(rows)
print(f"\n(2) {len(P)} pose-matched pairs (same image place within 3 px, same yaw within 5 deg, different episodes)")
da = aerr(a[P[:, 1]], a[P[:, 2]])
D = X[P[:, 1]] - X[P[:, 2]]
iso = (D ** 2).sum(1)
wtd, nl = np.zeros(len(P)), np.zeros(len(P))
for fi in range(5):
    s = P[:, 0] == fi
    if not s.any():
        continue
    lm = lin_maps[fi]; L = lm[-1].coef_ / lm[0].scale_                                         # (2, 1024) linear map
    wtd[s] = ((D[s] @ L.T) ** 2).sum(1)
    with torch.no_grad():
        gi = cnns[fi](torch.from_numpy(Xc[P[s, 1]]).to(DEV)).cpu().numpy()
        gj = cnns[fi](torch.from_numpy(Xc[P[s, 2]]).to(DEV)).cpu().numpy()
    nl[s] = aerr(ang(gi), ang(gj))
print("| distance | Spearman rho with |tilt_i - tilt_j| |\n|---|---|")
for k, d in (("isotropic ||dx||^2 (current MSE)", iso), ("weighted ||L dx||^2 (linear, rank 2)", wtd),
             ("nonlinear |g(x_i) - g(x_j)| (CNN)", nl)):
    rho = float(spearmanr(d, da).correlation)
    res["local"][k] = rho
    print(f"| {k} | {rho:.3f} |")
from sklearn.metrics import roc_auc_score
small = da <= 15
print(f"\nfine regime: {small.sum()} pairs with |tilt_i - tilt_j| <= 15 deg; AUC = P(distance ranks a 5-15 deg pair above a "
      "0-2 deg pair)")
print("| distance | Spearman rho (<= 15 deg pairs) | AUC 0-2 vs 5-15 deg |\n|---|---|---|")
lo, hi = da <= 2, (da >= 5) & (da <= 15)
for k, d in (("isotropic", iso), ("weighted (linear)", wtd), ("nonlinear (CNN)", nl)):
    rho = float(spearmanr(d[small], da[small]).correlation)
    auc = float(roc_auc_score(np.r_[np.zeros(lo.sum()), np.ones(hi.sum())], np.r_[d[lo], d[hi]]))
    res["local"][f"fine_{k}"] = dict(rho=rho, auc=auc, n_lo=int(lo.sum()), n_hi=int(hi.sum()))
    print(f"| {k} | {rho:.3f} | {auc:.3f} |")
res["local"]["n_pairs"] = int(len(P)); res["local"]["tilt_diff_mean"] = float(da.mean())
out = ROOT / "figures/ogbar_b/diag_tilt_metric.json"
out.write_text(json.dumps(res, indent=1))
print(out)

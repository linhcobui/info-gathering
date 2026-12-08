"""Oct-style step-0 memorisation check on v4 (2026-11-24): teacher z at model step 0 (frame 0 only) for training episodes
0-399; |r| of the top 5 PCs of standardised z with c_view at frame 0, and a 5-fold ridge R2 (c privileged, eval only)."""
import sys, numpy as np, torch, zarr
from pathlib import Path
ROOT = Path("/home/linhco/info-gathering"); sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import smt_from_checkpoint
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
g = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r"); e = g["episode_ends"][:]; s = np.r_[0, e[:-1]]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r"); re_ = st["episode_ends"][:]; rs = np.r_[0, re_[:-1]]
eps = np.arange(400)
c = st["com_offset"].get_orthogonal_selection((rs[eps],)).astype(float)
bp = st["bar_pos"].get_orthogonal_selection((rs[eps],)).astype(float); ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((rs[eps],)).astype(float))
cv = c * np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1, -1)
for run in sys.argv[1:]:
    m, ck = smt_from_checkpoint(ROOT / run, map_location="cuda:0"); m.cuda()
    with torch.no_grad():
        x = m.norm_latent(torch.from_numpy(g["latents"][s[eps]]).cuda())[:, None]
        z = m.teacher_z(x, torch.zeros(len(eps), 1, m.A, device="cuda"), torch.zeros(len(eps), 1, dtype=torch.long, device="cuda"))[:, 0].float().cpu().numpy()
    zs = (z - z.mean(0)) / (z.std(0) + 1e-6)
    P = PCA(5).fit_transform(zs)
    r = [abs(np.corrcoef(P[:, k], cv)[0, 1]) for k in range(5)]
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 5, 8)), z, cv, cv=KFold(5, shuffle=True, random_state=0))
    print(f"{run} step {ck.get('step')}: z0 spread {z.var(0).mean():.4f}; |r(PC1..5, c_view)| {np.round(r, 2)}; ridge R2 {1 - ((pred - cv) ** 2).mean() / cv.var():.2f}")

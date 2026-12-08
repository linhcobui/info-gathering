"""Is the hidden CoM offset c a principal component of an OGBar k5 memory? (user 2026-11-22; c privileged, eval only)

    pixi run python scripts/pca_com_z_og.py smt_z/<run>

PCA of z over every 2nd k5 step of the episodes; correlation of each of the top 10 PCs with c, for held-out episodes
4,500-4,999 (PCA fitted on them) and training episodes 0-499 (PCA fitted on those), split by probe holds ended so far.
Also the share of z's variance that is between episodes (z constant within an episode -> 1).
"""
import sys
from pathlib import Path

import numpy as np
import zarr
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import probe_events  # noqa: E402

key = sys.argv[1]
c5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e = c5["episode_ends"][:]; s = np.r_[0, e[:-1]]; L = e - s
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r"); rs_ = np.r_[0, st["episode_ends"][:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"]); com = st["com_offset"]
Zall = c5[key]
for name, eps_r in (("held-out 4500-4999", range(4500, 5000)), ("training 0-499", range(0, 500))):
    rows, cs, ep_, nev = [], [], [], []
    for ep in eps_r:
        he = sorted(q["hold_end"] for q in probe_events(st, ep, rs_, SN, GN)); c = float(com[rs_[ep]])
        for j in range(0, L[ep], 2):
            rows.append(s[ep] + j); cs.append(c); ep_.append(ep); nev.append(int(np.searchsorted(he, 5 * j, side="right")))
    rows, cs, ep_, nev = map(np.array, (rows, cs, ep_, nev))
    Z = Zall.get_orthogonal_selection((rows,)).astype(np.float32)
    pca = PCA(10).fit(Z); P = pca.transform(Z)
    mu = np.stack([Z[ep_ == k].mean(0) for k in np.unique(ep_)]); between = mu.var(0).sum() / Z.var(0).sum()
    print(f"\n{name}: {len(rows)} steps; variance between episodes / total = {between:.2f}; "
          f"explained variance of PC1-10 = {np.round(pca.explained_variance_ratio_, 3).tolist()}")
    print("| PC | corr with c, all | no probe yet | after 1 | after ≥ 2 |")
    print("|---|---|---|---|---|")
    for k in range(10):
        r = [np.corrcoef(P[m, k], cs[m])[0, 1] for m in (nev >= 0, nev == 0, nev == 1, nev >= 2)]
        print(f"| {k + 1} | " + " | ".join(f"{x:+.2f}" for x in r) + " |")
    best = np.argmax([abs(np.corrcoef(P[:, k], cs)[0, 1]) for k in range(10)])
    # linear fit on all 10 PCs (in-sample, upper bound for this many dims)
    A = np.c_[P, np.ones(len(P))]; w = np.linalg.lstsq(A, cs, rcond=None)[0]
    print(f"best PC = {best + 1}; in-sample R² of c on the 10 PCs = {1 - ((A @ w - cs) ** 2).mean() / cs.var():.3f}")

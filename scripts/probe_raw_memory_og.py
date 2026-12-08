"""Probe a per-raw-frame OGBar memory (raw cache smt_z/<key>) for the hidden CoM on --episodes (default held-out 4,500-4,999)
(privileged labels, evaluation only; 2026-11-23). One row every 10 raw frames plus the frame before every probe lift
(the recall eval's question time). Ridge (alpha by inner CV), 5-fold by episode; R² for c_view (c signed by which
image side the bar's +x end is on) and |c|, split by how many probe holds have ended.

    pixi run python scripts/probe_raw_memory_og.py smt_z/<key> [smt_z/<key2> ...]
"""
import sys
from pathlib import Path

import numpy as np
import zarr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, probe_events, project, quat_axis_x  # noqa: E402

cr = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="r")
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
e = st["episode_ends"][:]; s = np.r_[0, e[:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
import argparse  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("keys", nargs="+"); ap.add_argument("--episodes", default="4500:5000")
A = ap.parse_args()
rows, cs, eps, nev, pre = [], [], [], [], []
for ep in range(*(int(v) for v in A.episodes.split(":"))):
    pr = sorted(probe_events(st, ep, s, SN, GN), key=lambda q: q["lift_start"])
    he = sorted(q["hold_end"] for q in pr); c = float(st["com_offset"][s[ep]])
    qs = {q["lift_start"] - 1 for q in pr[1:]}
    for r in sorted(set(range(0, e[ep] - s[ep], 10)) | qs):
        rows.append(s[ep] + r); cs.append(c); eps.append(ep); pre.append(r in qs)
        nev.append(int(np.searchsorted(he, r, side="right")))
rows, cs, eps, nev, pre = map(np.array, (rows, cs, eps, nev, pre))
bp = st["bar_pos"].get_orthogonal_selection((rows,)).astype(np.float64)
ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((rows,)).astype(np.float64))
sgn = np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1.0, -1.0)
print(f"{len(rows)} rows, {pre.sum()} recall questions")
print("| memory | target | R² all | no probe yet | after ≥ 1 probe | at recall questions |")
print("|---|---|---|---|---|---|")
for key in A.keys:
    Z = cr[key].get_orthogonal_selection((rows,)).astype(np.float32)
    for tn, y in (("c_view", cs * sgn), ("|c|", np.abs(cs))):
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(Z, y, eps):
            p[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 8))).fit(Z[tr], y[tr]).predict(Z[te])
        r2 = lambda m: 1 - ((p[m] - y[m]) ** 2).mean() / y[m].var()
        print(f"| {key} | {tn} | {r2(np.ones(len(y), bool)):.2f} | {r2(nev == 0):.2f} | {r2(nev >= 1):.2f} | {r2(pre):.2f} |",
              flush=True)

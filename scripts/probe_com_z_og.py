"""Probe an OGBar k5 memory for the hidden CoM offset c (privileged, evaluation only; 2026-11-22).

    pixi run python scripts/probe_com_z_og.py smt_z/<run> [smt_z/<run2> ...]

Held-out episodes 4,500-4,999 of data/cache/ogbar_v4_k5_sd3_64px.zarr. Features standardised on the training folds.
Read-outs, 5-fold cross-validated by episode: ridge (alpha picked by inner CV over 1e-2..1e4) and a 2-layer MLP.
R^2 (0 = no better than the mean c, 1 = exact) at:
  all          every 2nd k5 step
  no probe     steps before any probe hold has ended (no evidence about c yet; ideal R^2 ~ 0)
  after >= 1   steps after at least one probe hold ended
  pre-lift     the step just before each later probe's lift (the recall eval's question time: c only from memory)
Targets: c, c_view (c signed by which image side the bar's +x end is on; the camera cannot tell the ends apart) and |c|.
Sanity rows: the current bar tilt (visible in the frame) from the same memory.
"""
import sys
from pathlib import Path

import numpy as np
import zarr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, probe_events, project, quat_axis_x  # noqa: E402

c5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e = c5["episode_ends"][:]; s = np.r_[0, e[:-1]]; L = e - s; ri = c5["raw_index"][:]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r"); rs_ = np.r_[0, st["episode_ends"][:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"]); com = st["com_offset"]
tilt_all = np.degrees(st["bar_tilt"][:])
rows, cs, eps, nev, pre = [], [], [], [], []
for ep in range(4500, 5000):
    pr = sorted(probe_events(st, ep, rs_, SN, GN), key=lambda q: q["lift_start"])
    he = [q["hold_end"] for q in pr]; c = float(com[rs_[ep]])
    lifts = {(q["lift_start"] - 1) // 5 for q in pr[1:]}                 # k5 step just before each later probe's lift
    for j in range(L[ep]):
        if j % 2 and j not in lifts:
            continue
        rows.append(s[ep] + j); cs.append(c); eps.append(ep); pre.append(j in lifts)
        nev.append(int(np.searchsorted(sorted(he), 5 * j, side="right")))
rows, cs, eps, nev, pre = map(np.array, (rows, cs, eps, nev, pre))
tilt = tilt_all[ri[rows]]


def cv(Z, y, mk):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Z, y, eps):
        sc = StandardScaler().fit(Z[tr]); m = mk().fit(sc.transform(Z[tr][::2]), y[tr][::2]); p[te] = m.predict(sc.transform(Z[te]))
    return p


def r2(p, y, m):
    return 1 - ((p[m] - y[m]) ** 2).mean() / y[m].var()


# c_view (docs/OGBAR_SMT.md, scripts/belief_midframe_ogbar.py): c signed by which side of the image the bar's +x end is
# on at that step. The two ends look identical, so c_view (and |c|) is what a camera-based memory can actually track.
bp = st["bar_pos"].get_orthogonal_selection((ri[rows],)).astype(np.float64)
ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((ri[rows],)).astype(np.float64))
plus_right = project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0]
TARGETS = (("c", cs), ("c_view", cs * np.where(plus_right, 1.0, -1.0)), ("|c|", np.abs(cs)))
READOUTS = (("ridge", lambda: RidgeCV(alphas=np.logspace(-2, 4, 7))),
            ("MLP", lambda: MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=200, early_stopping=True, random_state=0)))

print(f"held-out steps {len(rows)}; pre-lift questions {int(pre.sum())}; c sd {cs.std() * 100:.1f} cm")
print("| memory | read-out | target | R² all | no probe yet | after ≥ 1 probe | pre-lift (recall question) |")
print("|---|---|---|---|---|---|---|")
al = np.ones(len(rows), bool)
for key in sys.argv[1:]:
    Z = c5[key][:][rows].astype(np.float32)
    for name, mk in READOUTS:
        for tname, y in TARGETS + (("current tilt (sanity)", tilt),):
            p = cv(Z, y, mk)
            print(f"| {key} | {name} | {tname} | {r2(p, y, al):.2f} | {r2(p, y, nev == 0):.2f} | {r2(p, y, nev >= 1):.2f} | "
                  f"{r2(p, y, pre):.2f} |", flush=True)

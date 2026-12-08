"""DIAGNOSTIC ONLY (privileged; 2026-11-22, docs/OGBAR_B_OBJECTIVE.md): an oracle memory for the OGBar WM.

Writes smt_z/oracle_cview (N, 2) into data/cache/ogbar_v4_train_sd3_64px.zarr: per raw frame [c_view, |c|] in units of
c's spread, c_view = the true CoM offset signed by which image side the bar's +x end is on (what a camera can track).
A WM fine-tuned on it (scripts/og_oracle_chain.sh) is the ceiling of what ANY memory of c can do for the tilt recall
eval with this WM recipe. Never part of the method.
"""
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, project, quat_axis_x  # noqa: E402

st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
cr = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="a")
ends = st["episode_ends"][:]; starts = np.r_[0, ends[:-1]]
assert np.array_equal(ends, cr["episode_ends"][:]), "store and cache episodes differ"
N = int(ends[-1])
c_ep = st["com_offset"].get_orthogonal_selection((starts,)).astype(np.float64)
c = np.repeat(c_ep, ends - starts); csd = c_ep.std()
out = np.zeros((N, 2), np.float16)
for i in range(0, N, 1 << 20):
    sl = slice(i, min(N, i + (1 << 20)))
    bp = st["bar_pos"][sl].astype(np.float64); ax = quat_axis_x(st["bar_quat"][sl].astype(np.float64))
    sgn = np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1.0, -1.0)
    out[sl, 0] = c[sl] * sgn / csd; out[sl, 1] = np.abs(c[sl]) / csd
a = cr.create_dataset("smt_z/oracle_cview", data=out, chunks=(1 << 20, 2), overwrite=True)
a.attrs.update(run="oracle_cview", step=0, definition=__doc__.strip().splitlines()[0], c_sd_m=float(csd))
print("wrote smt_z/oracle_cview", out.shape, "c sd", csd)

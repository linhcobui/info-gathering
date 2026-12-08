"""Lift onsets of the OGBar v4 store from the ACTIONS only (no privileged labels; 2026-11-23,
docs/OGBAR_B_OBJECTIVE.md). A lift = gripper closed (action[4] > 0.5) and moving up (dz = action[2] > 0.15) for 3
frames in a row; its onset is the first such frame. Every lift of the bar tilts it according to the hidden CoM, so these
are the moments a memory of c pays off. Writes `lift_onset` (N,) uint8 into data/cache/ogbar_v4_train_sd3_64px.zarr.
The detector is checked against the privileged probe lift starts (evaluation only).
"""
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import probe_events  # noqa: E402

st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
cr = zarr.open_group(ROOT / "data/cache/ogbar_v4_train_sd3_64px.zarr", mode="a")
e = st["episode_ends"][:]; s = np.r_[0, e[:-1]]
A = cr["action"][:]
up = (A[:, 4] > 0.5) & (A[:, 2] > 0.15)
first = np.zeros(len(A), bool); first[s] = True
run3 = up & np.r_[up[1:], False] & np.r_[up[2:], False, False]
prev = np.r_[False, up[:-1]] & ~first
onset = run3 & ~prev
for k in (1, 2):                                       # no run may continue across an episode end
    onset &= ~np.isin(np.arange(len(A)), e - k)
cr.create_dataset("lift_onset", data=onset.astype(np.uint8), chunks=(1 << 20,), overwrite=True).attrs.update(
    definition=__doc__.strip().splitlines()[0], rule="gripper > 0.5 and dz > 0.15 for 3 frames; first frame")
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
hit, n = 0, 0
for ep in range(0, 5000, 25):
    on = np.flatnonzero(onset[s[ep]:e[ep]])
    for q in probe_events(st, ep, s, SN, GN):
        n += 1; hit += bool(len(on) and np.abs(on - q["lift_start"]).min() <= 2)
print(f"{onset.sum()} onsets ({onset.sum() / len(e):.1f} per episode); probe lift starts found within 2 frames: {hit}/{n}")

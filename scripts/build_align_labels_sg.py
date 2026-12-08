"""Class labels for align + uniformity from oracle control 2's tests (docs/TRIPLETLOSS_TESTS.md 10.3).

Every real END lift o of shellgame_train04s episodes < 6,700 whose lift reveals the ball (reward at o+1 = 1) -> one
label at t = o-1 (the frame the triplet runs read z at): cls = the lifted cup position = where the ball is now. These are
exactly the anchors / positives of oracle control 2 (scripts/build_triplets_oracle_sg.py --mode reward1).
Writes outputs/triplet_tests/align_oracle2/align_labels.json.
"""
import json
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
act = st["action"][:]; phase = st["phase"][:]; ball = st["ball_slot"][:]
rew = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")["reward"][:]
code = np.where(act.any(1), act.argmax(1) + 1, 0)
out, bad = [], 0
for ep in range(6700):
    lo, hi = int(s0[ep]), int(ends[ep])
    ph, c = phase[lo:hi], code[lo:hi]
    for o in np.flatnonzero((ph == 4) & (c > 0) & np.r_[True, c[1:] != c[:-1]]):
        if o >= 1 and o + 1 < hi - lo and rew[lo + o + 1] == 1:
            k = int(c[o] - 1)
            bad += int(ball[lo + o - 1] != k)
            out.append(dict(ep=ep, t=int(o - 1), cls=k))
p = ROOT / "outputs/triplet_tests/align_oracle2/align_labels.json"
p.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(p, "w"))
print(f"{len(out)} labels; classes {np.bincount([r['cls'] for r in out]).tolist()}; label != true ball at t: {bad}")

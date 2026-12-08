"""DIAGNOSTIC ONLY (privileged; user go 2026-11-22): re-create the Oct v3 CoM leak in the OGBar k5 cache.

Writes `action_leak26` = the 25-d k5 action + one extra number per step: the true CoM offset c (in units of its
spread over the store) during 10 consecutive k5 steps (= 50 raw steps, about one slide-in's grip + carry) starting
at a random step in [L/4, L/2] of every episode, 0 elsewhere. In v3 the slide-in grip point WAS the true CoM in most
episodes, so the actions revealed c mid-episode. Question: does z then also hold c at step 0 on training episodes
(memorisation), as the Oct run did? Never used as a method.

    pixi run python scripts/add_com_leak_og.py
"""
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
c5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r+")
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
e = c5["episode_ends"][:]; s = np.r_[0, e[:-1]]; L = e - s
rs_ = np.r_[0, st["episode_ends"][:-1]]
c = st["com_offset"].get_orthogonal_selection((rs_,)).astype(np.float64)
csd = c.std()
act = c5["action"][:].astype(np.float32)
leak = np.zeros((len(act), 1), np.float32)
rng = np.random.default_rng(0)
for ep in range(len(e)):
    a0 = int(rng.integers(L[ep] // 4, max(L[ep] // 2, L[ep] // 4 + 1)))
    leak[s[ep] + a0: min(s[ep] + a0 + 10, e[ep]), 0] = c[ep] / csd
out = np.concatenate([act, leak], 1)
c5.create_dataset("action_leak26", data=out, chunks=c5["action"].chunks[:1] + (26,), overwrite=True)
c5["action_leak26"].attrs.update(note=__doc__.strip().splitlines()[0], c_sd_m=float(csd))
print(out.shape, "leak steps", int((leak != 0).sum()), "c sd (m)", csd)

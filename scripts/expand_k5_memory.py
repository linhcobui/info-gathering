"""Expand a per-k5-step memory array (e.g. smt_z/<run> written by cache_smt_memory.py into a frameskip-5 cache) to
every raw frame of the matching k=1 cache, for train_sd3fm.py --memory-key (2026-11-24).

Raw frame f of an episode gets the memory of k5 step f // 5, which has seen raw frames 0, 5, .., <= f (causal).
    pixi run python scripts/expand_k5_memory.py --k5 data/cache/drawercube_v3red_k5_sd3_64px.zarr \
        --raw data/cache/drawercube_v3red_train_sd3_64px.zarr --key smt_z/<run>
"""
import argparse
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--k5", required=True); p.add_argument("--raw", required=True); p.add_argument("--key", required=True)
a = p.parse_args()
g5 = zarr.open_group(ROOT / a.k5, mode="r"); gr = zarr.open_group(ROOT / a.raw, mode="a")
K = int(g5.attrs["frameskip"])
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
er = gr["episode_ends"][:].astype(np.int64); sr = np.r_[0, er[:-1]]
assert len(e5) == len(er), "episode counts differ"
Z5 = g5[a.key][:]
assert np.array_equal(g5["raw_index"][s5], sr), "k5 step 0 is not raw frame 0 of each episode"
rows = np.concatenate([s5[e] + np.minimum(np.arange(er[e] - sr[e]) // K, e5[e] - s5[e] - 1) for e in range(len(er))])
out = gr.create_dataset(a.key, data=Z5[rows], chunks=(65536, Z5.shape[1]), overwrite=True)
out.attrs.update({**dict(g5[a.key].attrs), "expanded_from_k5": a.k5})
print("wrote", a.key, out.shape, "into", a.raw)

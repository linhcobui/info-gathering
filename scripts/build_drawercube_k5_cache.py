"""Frameskip-5 SD3 latent cache of the all-red cube-drawer store for SMT stage 1 (2026-11-24, user: P_z->future+reward
on the cube-drawer, no reward array; same recipe as scripts/build_ogbar_k5_cache.py).

Per episode with L raw frames: model step j = raw frame 5j (j = 0 .. (L-1)//5); action of step j = the 5 raw actions
5j .. 5j+4 concatenated (25-d, zeros past the episode end). Writes data/cache/drawercube_v3red_k5_sd3_64px.zarr:
latents (N5, 16, 8, 8) fp16, action (N5, 25) fp32, episode_ends, raw_index (N5,) = the raw frame of each step.
"""
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
K = 5
SRC = "data/cache/drawercube_v3red_train_sd3_64px.zarr"
src = zarr.open_group(ROOT / SRC, mode="r")
ends = src["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
act = src["action"][:].astype(np.float32)
raw_idx, A, ends5 = [], [], []
n = 0
for s, e in zip(starts, ends):
    L = e - s
    j = np.arange((L - 1) // K + 1)
    raw_idx.append(s + K * j)
    a = np.zeros((len(j), K, act.shape[1]), np.float32)
    for k in range(K):
        ok = K * j + k < L
        a[ok, k] = act[s + K * j[ok] + k]
    A.append(a.reshape(len(j), -1))
    n += len(j); ends5.append(n)
raw_idx = np.concatenate(raw_idx); A = np.concatenate(A)
out = zarr.open_group(ROOT / "data/cache/drawercube_v3red_k5_sd3_64px.zarr", mode="w")
lat = out.create_dataset("latents", shape=(len(raw_idx), 16, 8, 8), dtype="f2", chunks=(4096, 16, 8, 8))
for i in range(0, len(raw_idx), 200_000):
    lat[i:i + 200_000] = src["latents"].get_orthogonal_selection((raw_idx[i:i + 200_000],))
    print(f"{min(i + 200_000, len(raw_idx))}/{len(raw_idx)}", flush=True)
out.create_dataset("action", data=A, chunks=(65536, A.shape[1]))
out.create_dataset("episode_ends", data=np.array(ends5, np.int64))
out.create_dataset("raw_index", data=raw_idx, chunks=(65536,))
out.attrs.update({**dict(src.attrs), "frameskip": K, "source_cache": SRC, "complete": True,
                  "frame_action_alignment": "step j = raw frame 5j; action j = raw actions 5j..5j+4 concatenated"})
print("steps", len(raw_idx), "episodes", len(ends5), "max len", int(np.diff(np.r_[0, ends5]).max()))

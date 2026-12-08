"""Frameskip-5 copy of the OGBar v4 SD3 latent cache, for SMT stage 1 / the bottleneck / DMT on the CoM bar
(the carried-b recipe of docs/CARRIED_B.md ported to OGBar; user 2026-11-21).

Per episode with L raw frames: model step j = raw frame 5j (j = 0 .. (L-1)//5); action of step j = the 5 raw actions
5j .. 5j+4 concatenated (25-d, zeros past the episode end; never subsampled, docs memory rule "frameskip 5");
reward of step j = `success` of raw frame 5j (the task reward: bar seated in the slot; the only reward the env has).
Writes data/cache/ogbar_v4_k5_sd3_64px.zarr: latents (N5, 16, 8, 8) fp16, action (N5, 25) fp32, reward (N5,) uint8,
episode_ends, raw_index (N5,) = the raw frame of each step (to map a k5 memory back to raw frames).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
K = 5
_p = argparse.ArgumentParser()
_p.add_argument("--src", default="data/cache/ogbar_v4_train_sd3_64px.zarr")
_p.add_argument("--store", default="data/ogbar_v4_train.zarr")
_p.add_argument("--out", default="data/cache/ogbar_v4_k5_sd3_64px.zarr")
_a = _p.parse_args()
src = zarr.open_group(ROOT / _a.src, mode="r")
st = zarr.open_group(ROOT / _a.store, mode="r")
ends = src["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
assert np.array_equal(ends, st["episode_ends"][:]), "cache and store disagree"
act = src["action"][:].astype(np.float32); succ = st["success"][:].astype(np.uint8)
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
out = zarr.open_group(ROOT / _a.out, mode="w")
lat = out.create_dataset("latents", shape=(len(raw_idx), 16, 8, 8), dtype="f2", chunks=(4096, 16, 8, 8))
for i in range(0, len(raw_idx), 200_000):
    lat[i:i + 200_000] = src["latents"].get_orthogonal_selection((raw_idx[i:i + 200_000],))
    print(f"{min(i + 200_000, len(raw_idx))}/{len(raw_idx)}", flush=True)
out.create_dataset("action", data=A, chunks=(65536, A.shape[1]))
out.create_dataset("reward", data=succ[raw_idx], chunks=(65536,))
out.create_dataset("episode_ends", data=np.array(ends5, np.int64))
out.create_dataset("raw_index", data=raw_idx, chunks=(65536,))
out.attrs.update({**dict(src.attrs), "frameskip": K, "source_cache": _a.src,
                  "reward": "success of raw frame 5j", "complete": True,
                  "frame_action_alignment": "step j = raw frame 5j; action j = raw actions 5j..5j+4 concatenated"})
print("steps", len(raw_idx), "episodes", len(ends5), "reward frac", float(succ[raw_idx].mean()),
      "max len", int(np.diff(np.r_[0, ends5]).max()))

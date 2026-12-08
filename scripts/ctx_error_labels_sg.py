"""P_ctx's (or P_z->future's) expected latent error on shell-game 0-4 training episodes: the label source for the error classifier
(scripts/train_error_classifier_sg.py, docs/TRIPLETLOSS_TESTS.md §2).

For every chunk start s (stride 1, s = 8 .. L-16) of each chosen episode, P_ctx (sg04s_sd3fm_h8f16_s0, 60k EMA)
predicts frames s..s+15 open loop from real frames s-8..s-1 and the real actions, --samples draws.
err[s, j] = mean over draws of the 2-norm over the 1,024 SD3 latent numbers of (predicted - real) at frame s+j.
Output: <out> npz with ep, start, err (rows = chunks).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import expected_error_diff_sg as E  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n-episodes", type=int, default=1000)
p.add_argument("--samples", type=int, default=4)
p.add_argument("--device", default="cuda:1")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--model", choices=["P_ctx", "P_future"], default="P_ctx",
               help="P_future = P_z->future (sg04s_sd3fm_psmt_s0, memory = cached SMT teacher z of the last context frame)")
p.add_argument("--out", default=None, help="default outputs/error_classifier_sg/{ctx,future}_errors.npz")
a = p.parse_args()

dev = torch.device(a.device)
model, cfg = E.load(E.RUNS[a.model], dev)
a.out = a.out or f"outputs/error_classifier_sg/{'ctx' if a.model == 'P_ctx' else 'future'}_errors.npz"
mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
cache = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")
ends = cache["episode_ends"][:]
st0 = np.r_[0, ends[:-1]]
ns = zarr.open_group(ROOT / E.STORE, mode="r")["n_swaps"][:]
pool = np.flatnonzero(ns >= 1)                                  # 0-swap episodes are too short
eps = np.sort(np.random.default_rng(a.seed).choice(pool, a.n_episodes, replace=False))
rows_ep, rows_s, rows_err = [], [], []
for i, ep in enumerate(eps):
    s0, L = int(st0[ep]), int(ends[ep] - st0[ep])
    lat = torch.from_numpy(cache["latents"][s0:s0 + L].astype(np.float32))
    act = torch.from_numpy((cache["action"][s0:s0 + L].astype(np.float32) - mean) / std)
    mem = (torch.from_numpy(cache[cfg["memory"]["key"]][s0:s0 + L].astype(np.float32)) if cfg.get("memory")
           else None)
    starts = list(range(8, L - E.H + 1))
    gen = torch.Generator(dev).manual_seed(int(ep))
    le, _ = E.errors(model, cfg, lat, act, mem, starts, a.samples, gen, dev, None, None, batch=512, ball=False)
    rows_ep.append(np.full(len(starts), ep))
    rows_s.append(np.array(starts))
    rows_err.append(le.mean(1).numpy().astype(np.float32))
    if i % 50 == 0:
        print(f"{i}/{len(eps)} episodes", flush=True)
out = ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, ep=np.concatenate(rows_ep), start=np.concatenate(rows_s), err=np.concatenate(rows_err),
         episodes=eps, samples=a.samples)
print(out)

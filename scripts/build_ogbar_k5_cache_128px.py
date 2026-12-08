"""128 px SD3 k5 cache of OGBar v4 for arm A3 (2026-11-24): a bigger decoder target (16 x 16 x 16 = 4,096 numbers per
frame instead of 1,024) for the gaussian-sized-decoder test.

Episodes 0-399 (training) + 4900-4999 (only the trainer's own monitoring: --holdout-last 100), kept in that order, so
cache episode i = store episode i for i < 400 (the probes read training episodes 0-399 by index). Frames: raw frame 5j of
the 512 px H.264 videos (data/ogbar_v4_train_512px/epNNNNN.mp4, 20 fps), box-averaged 4 x 4 to 128 px (the store's
64 px frames are the 8 x 8 box mean of the same 512 px renders; the mp4 adds mild compression), encoded with the frozen
SD3 VAE as scripts/cache_sd3_latents.py (posterior mode, shift + scale, FP32 compute, FP16 storage).
Actions, reward, raw_index (global raw frame index in data/ogbar_v4_train.zarr) are copied from the 64 px k5 cache.
Output: data/cache/ogbar_v4_k5_sd3_128px_ep400.zarr. Resumable per episode (attrs n_eps_done).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.encoders.sd3_vae import encode_frames, load_vae  # noqa: E402

EPS = list(range(400)) + list(range(4900, 5000))
src = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = src["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
L = np.array([e5[ep] - s5[ep] for ep in EPS]); ends = np.cumsum(L); starts = np.r_[0, ends[:-1]]
out_p = ROOT / "data/cache/ogbar_v4_k5_sd3_128px_ep400.zarr"
if out_p.exists():
    out = zarr.open_group(out_p, mode="r+")
else:
    out = zarr.open_group(out_p, mode="w")
    out.create_dataset("latents", shape=(int(ends[-1]), 16, 16, 16), dtype="f2", chunks=(1024, 16, 16, 16))
    rows = np.concatenate([np.arange(s5[ep], e5[ep]) for ep in EPS])
    for k in ("action", "reward", "raw_index", "loss_weight_tilt5"):
        out.create_dataset(k, data=src[k].get_orthogonal_selection((rows,)))
    out.create_dataset("episode_ends", data=ends.astype(np.int64))
    out.attrs.update({**dict(src.attrs), "image_size": 128, "latent_shape": [16, 16, 16], "complete": False,
                      "episodes": "store episodes 0-399 then 4900-4999, in this order", "n_eps_done": 0,
                      "frames": "512 px mp4 (data/ogbar_v4_train_512px), raw frame 5j, 4x4 box mean to 128 px",
                      "source_cache": "data/cache/ogbar_v4_k5_sd3_64px.zarr (actions, reward, raw_index)"})
vae = load_vae(device="cuda:0")
for i in range(int(out.attrs["n_eps_done"]), len(EPS)):
    ep = EPS[i]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / f"data/ogbar_v4_train_512px/ep{ep:05d}.mp4"),
                          "-vf", "select=not(mod(n\\,5))", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 512, 512, 3)
    assert len(fr) == L[i], (ep, len(fr), L[i])
    fr = fr.reshape(-1, 128, 4, 128, 4, 3).astype(np.float32).mean((2, 4)).round().astype(np.uint8)
    with torch.no_grad():
        z = torch.cat([encode_frames(vae, fr[j:j + 128]) for j in range(0, len(fr), 128)])
    out["latents"][starts[i]:ends[i]] = z.cpu().numpy().astype(np.float16)
    out.attrs["n_eps_done"] = i + 1
    if i % 25 == 0:
        print(f"{i + 1}/{len(EPS)} episodes", flush=True)
out.attrs["complete"] = True
print("done", out_p, int(ends[-1]), "steps")

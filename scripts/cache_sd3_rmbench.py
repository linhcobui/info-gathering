"""Head-camera SD3-VAE latents for the 50 RMBench observe_and_pickup demos (decoder inputs, docs/RMBENCH_OBSERVE_METHOD.md).

    pixi run -e rmbench python scripts/cache_sd3_rmbench.py frames   # JPEG -> 64x64 RGB (PIL BOX)  -> head_rgb64.npy
    pixi run python scripts/cache_sd3_rmbench.py encode              # frozen SD3 VAE -> head_sd3_64.npy (N,16,8,8) fp16

Rows line up 1:1 with data/rmbench/op_dino (same episode order and episode_ends).
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "data/rmbench/op_dino")   # optional 2nd arg: cache dir

if sys.argv[1] == "frames":
    import h5py
    from PIL import Image
    sys.path.insert(0, str(ROOT / "submodules/rmbench/data"))
    from decode_image_bit import decode_image_bit
    meta = json.load(open(OUT / "meta.json"))
    paths = meta.get("paths") or [os.path.join(meta["source"], f) for f in meta["files"]]
    frames = []
    for f in paths:
        with h5py.File(ROOT / f, "r") as h:
            frames += [np.asarray(Image.fromarray(decode_image_bit(b)).resize((64, 64), Image.BOX))
                       for b in h["vision/cam_head/colors"][:]]
    frames = np.stack(frames)
    assert len(frames) == meta["n_frames"], (len(frames), meta["n_frames"])
    np.save(OUT / "head_rgb64.npy", frames)
    print(frames.shape)
else:
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from world_model.encoders.sd3_vae import encode_frames, load_vae
    dev = os.environ.get("SD3_DEVICE", "cuda:0")
    vae = load_vae(device=dev)
    rgb = np.load(OUT / "head_rgb64.npy")
    with torch.no_grad():
        z = np.concatenate([encode_frames(vae, rgb[s:s + 256]).cpu().numpy() for s in range(0, len(rgb), 256)])
    np.save(OUT / "head_sd3_64.npy", z.astype(np.float16))
    print(z.shape, float(z.mean()), float(z.std()))

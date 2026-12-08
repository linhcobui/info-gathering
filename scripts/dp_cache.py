"""Inputs for the Diffusion Policy runs on press_button (docs/PRESS_BUTTON.md §6), in the row order of
data/rmbench/pb50_dino (the 50 released demos, all of them).

    images  (rmbench env):  pixi run -e rmbench python scripts/dp_cache.py images
        -> data/rmbench/pb50_head.npy  uint8 (N, 3, 240, 320): cam_head, decoded as XPolicyLab DP's process_data.py
           does (decode_image_bit, INTER_AREA resize to 320x240, which is the identity for these 240x320 frames)
    memory  (default env):  pixi run python scripts/dp_cache.py memory --run pb_klh48sv_s0 --stage 09
        -> outputs/pb_mem/<run>/dmt_<stage>/carried_b_pb50.npy  float32 (N, d_mem): the carried memory b_t of the
           frozen DMT updater on each demo (version 1 of the DP + memory runs)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/rmbench/pb50_dino"


def images():
    import cv2
    import h5py
    sys.path.insert(0, str(ROOT / "submodules/rmbench/data"))
    from decode_image_bit import decode_image_bit
    meta = json.load(open(CACHE / "meta.json"))
    N = meta["n_frames"]
    out = np.lib.format.open_memmap(ROOT / "data/rmbench/pb50_head.npy", "w+", np.uint8, (N, 3, 240, 320))
    row = 0
    for p, T in zip(meta["paths"], meta["episode_lengths"]):
        with h5py.File(ROOT / p, "r") as h:
            bits = h["vision/cam_head/colors"][:]
            assert len(bits) == T
            for j, b in enumerate(bits):
                im = cv2.resize(decode_image_bit(b), (320, 240), interpolation=cv2.INTER_AREA)
                out[row + j] = np.moveaxis(im, -1, 0)
        row += T
        print(p, T, flush=True)
    out.flush()
    assert row == N


def memory(a):
    import torch
    sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
    from pb_dmt import carried, load_updater
    from pb_mem import OUT, PBData, load_ckpt
    _, ck = load_ckpt(OUT / a.run / f"stage_{a.stage}.pt", a.device)
    D = PBData(CACHE, a.device, stats=ck["stats"])
    upd = load_updater(OUT / a.run / f"dmt_{a.stage}" / "updater.pt", a.device)
    with torch.no_grad():
        b = carried(upd, D).cpu().numpy().astype(np.float32)
    np.save(OUT / a.run / f"dmt_{a.stage}" / "carried_b_pb50.npy", b)
    print("carried b", b.shape, "std", float(b.std()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["images", "memory"])
    ap.add_argument("--run", default="pb_klh48sv_s0")
    ap.add_argument("--stage", default="09")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    images() if a.what == "images" else memory(a)

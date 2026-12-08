"""Cache frozen DINOv2 ViT-S/14 patch tokens for every frame of the 50 RMBench observe_and_pickup demos, all four
cameras, plus actions and proprio (docs/RMBENCH_OBSERVE_METHOD.md).

Writes data/rmbench/op_dino/:
    <cam>_patch.npy   (N, 256, 384) float16   x_norm_patchtokens of the 240x320 frame resized to 224x224
    <cam>_cls.npy     (N, 384)      float16
    action.npy        (N, 14)       float32   [left 6 joints, left gripper, right 6 joints, right gripper] (qpos targets)
    qpos.npy          (N, 14)       float32   same layout, measured state
    episode_ends.npy  (E,)          int64     cumulative frame counts (episode e = rows ends[e-1]:ends[e])
    meta.json

    pixi run -e rmbench python scripts/cache_dino_rmbench.py        (rmbench env: has cv2 + h5py; GPU 0 or 1)
    pixi run -e rmbench python scripts/cache_dino_rmbench.py --manifest data/rmbench/op_manifest.json --out data/rmbench/op200_dino
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RMB = ROOT / "submodules/rmbench"
sys.path.insert(0, str(RMB / "data"))
from decode_image_bit import decode_image_bit  # noqa: E402

HUB_DIR = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
CAMS = ["cam_head", "cam_third_view", "cam_left_wrist", "cam_right_wrist"]
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def vec(g):
    return np.concatenate([g["left_arm_joint_states"][:], g["left_ee_joint_states"][:],
                           g["right_arm_joint_states"][:], g["right_ee_joint_states"][:]], 1).astype(np.float32)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(RMB / "data/demo_clean/observe_and_pickup/aloha_agilex/data"))
    p.add_argument("--manifest", default=None, help="verified-episode list (scripts/rmbench_manifest.py); overrides --src")
    p.add_argument("--out", default=str(ROOT / "data/rmbench/op_dino"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    if a.manifest:
        files = [str(ROOT / e["path"]) for e in json.load(open(a.manifest))["episodes"]]
    else:
        files = sorted(glob.glob(os.path.join(a.src, "episode_*.hdf5")))
    lens = [h5py.File(f, "r")["state/left_arm_joint_states"].shape[0] for f in files]
    N, ends = sum(lens), np.cumsum(lens)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = torch.hub.load(str(HUB_DIR), "dinov2_vits14", source="local").to(a.device).eval()
    mean, std = MEAN.to(a.device), STD.to(a.device)
    patch = {c: np.lib.format.open_memmap(out / f"{c}_patch.npy", "w+", np.float16, (N, 256, 384)) for c in CAMS}
    cls = {c: np.lib.format.open_memmap(out / f"{c}_cls.npy", "w+", np.float16, (N, 384)) for c in CAMS}
    act, qpos = np.zeros((N, 14), np.float32), np.zeros((N, 14), np.float32)
    row = 0
    for e, f in enumerate(files):
        with h5py.File(f, "r") as h:
            T = lens[e]
            act[row:row + T], qpos[row:row + T] = vec(h["action"]), vec(h["state"])
            for c in CAMS:
                imgs = np.stack([decode_image_bit(b) for b in h[f"vision/{c}/colors"][:]])  # RGB uint8 (T,240,320,3)
                assert imgs.shape[1:] == (240, 320, 3), imgs.shape
                for s in range(0, T, a.batch):
                    x = torch.from_numpy(imgs[s:s + a.batch]).to(a.device).permute(0, 3, 1, 2).float() / 255
                    x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
                    o = model.forward_features((x - mean) / std)
                    patch[c][row + s:row + s + len(x)] = o["x_norm_patchtokens"].half().cpu().numpy()
                    cls[c][row + s:row + s + len(x)] = o["x_norm_clstoken"].half().cpu().numpy()
        row += T
        print(f"episode {e} ({T} frames) done", flush=True)
    for c in CAMS:
        patch[c].flush(); cls[c].flush()
    np.save(out / "action.npy", act); np.save(out / "qpos.npy", qpos); np.save(out / "episode_ends.npy", ends)
    json.dump(dict(source=os.path.relpath(a.src, ROOT), files=[os.path.basename(f) for f in files],
                   paths=[os.path.relpath(f, ROOT) for f in files], manifest=a.manifest, n_frames=int(N),
                   episode_lengths=lens, cameras=CAMS, model="dinov2_vits14 (torch.hub local)",
                   preprocess="240x320 RGB -> bilinear antialias 224x224, ImageNet norm, fp32 compute, fp16 store",
                   action_layout="left 6 joints, left gripper, right 6 joints, right gripper"),
              open(out / "meta.json", "w"), indent=1)
    print("done", N, "frames")


if __name__ == "__main__":
    main()

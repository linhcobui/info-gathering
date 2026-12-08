"""Copy a frozen-memory WM checkpoint (config memory = key A) to logdir/sd3fm/<out>/final_ema.pt reading memory key B
instead (same dim), e.g. the episode-code WM fed the DMT-carried b that regresses those codes (2026-11-24).
Usage: swap_memory_key.py SRC_RUN_DIR NEW_KEY OUT_NAME"""
import copy
import sys
from pathlib import Path

import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
src, key, name = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
ck = torch.load(ROOT / src / "final_ema.pt", map_location="cpu", weights_only=False)
cfg = copy.deepcopy(ck["config"])
arr = zarr.open_group(ROOT / cfg["data"]["cache"], mode="r")[key]
assert arr.shape[1] == cfg["memory"]["dim"], (arr.shape, cfg["memory"]["dim"])
cfg["memory"] = dict(key=key, dim=int(arr.shape[1]), source=dict(arr.attrs), wm_from=str(src))
cfg["arguments"] = dict(cfg["arguments"], memory_key=key)
o = ROOT / "logdir/sd3fm" / name; o.mkdir(parents=True, exist_ok=True)
torch.save(dict(ema=ck["ema"], config=cfg, step=ck["step"]), o / "final_ema.pt")
print("wrote", o / "final_ema.pt", "memory", key)

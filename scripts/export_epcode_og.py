"""Episode-code fit test (OGBar, 2026-11-23, docs/OGBAR_B_OBJECTIVE.md): turn a --episode-code WM run into a frozen-memory
WM that scripts/ogbar_recall_eval.py and scripts/probe_raw_memory_og.py can use.

1. Writes smt_z/<run> (N raw frames, code_dim) into the run's cache: row = the EMA code of the frame's episode
   (constant over the episode). Only the training episodes' codes were trained; held-out rows are their random init.
2. Writes logdir/sd3fm/<run>_frozen/final_ema.pt: the MemoryAdaLNWM part of the EMA weights, config memory = that key.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("--checkpoint", default="final_ema.pt")
a = p.parse_args()
run = a.run if a.run.is_absolute() else ROOT / a.run
ck = torch.load(run / a.checkpoint, map_location="cpu", weights_only=False)
cfg = json.loads((run / "config.json").read_text()) if "config" not in ck else ck["config"]
ema = {k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()}
codes = ema["codes.weight"].float().numpy()
g = zarr.open_group(ROOT / cfg["data"]["cache"], mode="a")
ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
assert len(ends) == len(codes), (len(ends), codes.shape)
rows = np.repeat(codes, ends - starts, 0).astype(np.float16)
key = f"smt_z/{run.name}"
hold = int(cfg["arguments"]["holdout_last"])
attrs = dict(run=str(a.run), step=int(ck.get("step", cfg.get("total_steps", 0))),
             definition="episode code (auto-decoder, label-free) of the frame's episode (scripts/export_epcode_og.py); "
                        f"trained for episodes 0:{len(ends) - hold}, random init after")
out = g.create_dataset(key, data=rows, chunks=(1 << 19, rows.shape[1]), overwrite=True)
out.attrs.update(attrs)
cfg2 = copy.deepcopy(cfg)
cfg2["memory"] = dict(key=key, dim=int(codes.shape[1]), source=attrs)
cfg2["arguments"] = dict(cfg2["arguments"], memory_key=key, episode_code=0)
wm = {k.removeprefix("wm."): v for k, v in ema.items() if k.startswith("wm.")}
o = ROOT / "logdir/sd3fm" / f"{run.name}_frozen"; o.mkdir(parents=True, exist_ok=True)
torch.save(dict(ema=wm, config=cfg2, step=attrs["step"]), o / "final_ema.pt")
print(f"wrote {key} {rows.shape} and {o / 'final_ema.pt'}; code norms train {np.linalg.norm(codes[:len(ends)-hold],axis=1).mean():.3f} "
      f"held-out {np.linalg.norm(codes[len(ends)-hold:],axis=1).mean():.3f}", flush=True)

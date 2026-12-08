"""Freeze the fine-tuned (EMA) memory encoder of a DP imprint run as a PBMemory stage file, so scripts/pb_dmt.py can
train a carried GRU updater on it (docs/PRESS_BUTTON.md §5.4).

    pixi run python scripts/dp_export_encoder.py --dp dp_imprint_s0
    -> outputs/pb_mem/<run>_<dp>/stage_ft.pt   (then: pb_dmt.py --run <run>_<dp> --stage ft)
"""
import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--dp", required=True)
ap.add_argument("--ckpt", default="final.pt")
a = ap.parse_args()
ck = torch.load(ROOT / "outputs/pb_dp" / a.dp / a.ckpt, map_location="cpu", weights_only=False)
st = torch.load(ROOT / "outputs/pb_mem" / ck["run"] / f"stage_{ck['stage']}.pt", map_location="cpu", weights_only=False)
out = ROOT / "outputs/pb_mem" / f"{ck['run']}_{a.dp}"
out.mkdir(parents=True, exist_ok=True)
torch.save(dict(model=ck["encoder"], cfg=ck["encoder_cfg"], stats=st["stats"],
                extra=dict(source=f"outputs/pb_dp/{a.dp}/{a.ckpt} (EMA encoder)", base_stage=ck["stage"])),
           out / "stage_ft.pt")
print("wrote", out / "stage_ft.pt")

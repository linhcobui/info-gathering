"""Target b* of the OGBar carried-b pipeline, read directly (no carrying), for a "target only" eval (2026-11-24).

b*_t = mu(h(z_t)) of outputs/com_bottleneck/<bottleneck> on the frozen SMT z (smt_z/<smt> in the k5 cache), exactly the
DMT target in scripts/com_post_updater_og.py. Writes smt_z/bstar_<bottleneck> into the k5 cache; then
scripts/expand_k5_memory.py puts it on raw frames for the WM.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--bottleneck", default="outputs/com_bottleneck/og_b8_infomog")
p.add_argument("--smt", default="ogv4k5_smt_reward_unif0p1_s0")
p.add_argument("--dim", type=int, default=8)
a = p.parse_args()
K5 = ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr"
g = zarr.open_group(K5, mode="a")
hsd = torch.load(ROOT / a.bottleneck / "net.pt", map_location="cpu")
h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * a.dim))
h.load_state_dict({k[2:]: v for k, v in hsd.items() if k.startswith("h.")})
Zc = torch.from_numpy(g[f"smt_z/{a.smt}"][:])
with torch.no_grad():
    BT = torch.cat([h(Zc[i:i + 65536].float()).chunk(2, -1)[0] for i in range(0, len(Zc), 65536)]).numpy()
key = f"smt_z/bstar_{Path(a.bottleneck).name}"
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
g.create_dataset(key, data=BT.astype(np.float16), chunks=(65536, a.dim), overwrite=True).attrs.update(
    dict(run=a.bottleneck, step=0, git_commit=commit, d=a.dim, smt=a.smt,
         definition=f"target b* = mu(h(z)) of {a.bottleneck} on smt_z/{a.smt}, read directly (scripts/cache_bstar_og.py)"))
print("wrote", key, BT.shape, "per-dim var", BT.var(0).round(3))

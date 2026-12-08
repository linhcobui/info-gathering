"""Stage-2 targets from the stage-1.5 fine-tune (docs/CARRIED_B.md): b*_t = mu(h(z_t)) with the FINE-TUNED SMT teacher
and h inside a train_sd3fm.py --smt-finetune --smt-b-dim run (EMA weights), for every frame of the given latent caches,
stored as smt_z/<run name>_bstar (N, b_dim) float16. z_t = teacher over frames 0..t only.

    pixi run python scripts/cache_ft_b_targets.py --run logdir/sd3fm/<run> --device cuda:0 --cache data/cache/...zarr
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "submodules/adaptive_wm"))
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--checkpoint", default="final_ema.pt")
p.add_argument("--cache", nargs="+", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--episodes-per-batch", type=int, default=64)
p.add_argument("--ends-per-call", type=int, default=16)
a = p.parse_args()
dev = torch.device(a.device)
run = ROOT / a.run
cfg = json.loads((run / "config.json").read_text())
from world_model.models.smt_sd3.finetune import SmtFinetuneWM  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from eval_shellgame_sd3 import model_config_from_checkpoint  # noqa: E402

smt0, _ = smt_from_checkpoint(ROOT / cfg["smt_finetune"]["run"] / "final.pt")
model = SmtFinetuneWM(model_config_from_checkpoint(cfg["model"]), smt0, mode="posterior",
                      b_dim=int(cfg["smt_finetune"]["b_dim"]))
ck = torch.load(run / a.checkpoint, map_location="cpu", weights_only=False)
model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
model = model.to(dev).eval()
s = model.smt
key = f"smt_z/{run.name}_bstar"
for cache in a.cache:
    g = zarr.open_group(str(ROOT / cache), mode="a")
    ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
    lat_all = torch.from_numpy(g["latents"][:]); act_all = torch.from_numpy(g["action"][:].astype(np.float32))
    B = np.zeros((int(ends[-1]), model.b_dim), np.float16)
    order = np.argsort(lengths)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(order), a.episodes_per_batch):
            eps = order[i:i + a.episodes_per_batch]; T = int(lengths[eps].max()); W = max(s.window, T)
            idx = starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])
            x = s.norm_latent(lat_all[torch.from_numpy(idx)].to(dev))
            prev = s.incoming(s.norm_action(act_all[torch.from_numpy(idx)].to(dev)))
            for t0 in range(0, T, a.ends_per_call):
                e = torch.arange(t0, min(T, t0 + a.ends_per_call), device=dev)[None].expand(len(eps), -1)
                z = s.teacher_z(x, prev, e, window=W)                          # (b, n, d)
                b = model.b_of(z.reshape(-1, z.shape[-1])).reshape(z.shape[0], z.shape[1], -1).float().cpu().numpy()
                for r, ep in enumerate(eps):
                    n = max(0, min(int(lengths[ep]), t0 + a.ends_per_call) - t0)
                    B[starts[ep] + t0:starts[ep] + t0 + n] = b[r, :n]
            print(f"{cache}: {min(i + a.episodes_per_batch, len(order))}/{len(order)} episodes", flush=True)
    arr = g.create_dataset(key, data=B, chunks=(65536, model.b_dim), overwrite=True)
    arr.attrs.update(dict(run=str(a.run), checkpoint=a.checkpoint, step=int(ck["step"]),
                          definition="mu(h(z_t)) of the fine-tuned SMT teacher (frames 0..t) and h (EMA)"))
    print(f"{cache}: {key} {B.shape}", flush=True)

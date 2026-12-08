"""Turn an OGBar SMT-fine-tuned WM (train_sd3fm.py --smt-finetune ... --smt-cache <k5> --smt-frameskip 5) into a
frozen-memory WM that scripts/ogbar_recall_eval.py can score (docs/OGBAR_B_OBJECTIVE.md, 2026-11-22).

    pixi run python scripts/export_smtft_og.py logdir/sd3fm/<run> [--device cuda:0]

1. With the run's EMA SMT (teacher + posterior), the memory of every k5 step j of every episode, exactly as in
   training: m_j = f_post(z_{j-1}, x_j, a_{j-1}) (posterior mode; m_0 = teacher z_0) or z_j (teacher mode). Raw frame
   r gets m_{r // k}, so it holds frames <= r only.
2. Writes it to the WM's raw cache as smt_z/<run> (fp16, attrs run / step).
3. Writes logdir/sd3fm/<run>_frozen/final_ema.pt: the WM part of the EMA weights with config memory = that key.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.encoders.sd3_vae import import_adaptive_wm  # noqa: E402
from world_model.models.smt_sd3.finetune import SmtFinetuneWM  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

import_adaptive_wm()
from model import model_config_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--checkpoint", default="final_ema.pt")
p.add_argument("--device", default="cuda:0")
p.add_argument("--episodes", default="4500:5000", help="episodes to fill (the recall eval reads held-out ones; "
               "other rows stay unwritten to save disk)")
a = p.parse_args()
dev = torch.device(a.device)
run = ROOT / a.run
ck = torch.load(run / a.checkpoint, map_location="cpu", weights_only=False)
cfg = ck["config"]; ft = cfg["smt_finetune"]
smt0, _ = smt_from_checkpoint(ROOT / ft["run"] / "final.pt")
smt0.cfg["unif_sample"] = smt0.cfg.get("unif_sample", 512)
model = SmtFinetuneWM(model_config_from_checkpoint(cfg["model"]), smt0, mode=ft["mode"])
model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
model = model.to(dev).eval()
s = model.smt
k = int(ft.get("smt_frameskip") or 1)
g5 = zarr.open_group(ROOT / ft["smt_cache"], mode="r")
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
craw = zarr.open_group(ROOT / cfg["data"]["cache"], mode="a")
er = craw["episode_ends"][:].astype(np.int64); sr = np.r_[0, er[:-1]]
lat5, act5 = g5["latents"], g5["action"]
N = int(er[-1]); d = s.cfg["d_model"]
key = f"smt_z/{run.name}"
if key in craw and craw[key].shape == (N, d) and craw[key].attrs.get("step") == int(ck["step"]):
    out = craw[key]                                   # same checkpoint: add rows for more episodes
else:
    out = craw.create_dataset(key, shape=(N, d), chunks=(65536, d), dtype=np.float16, overwrite=True)
buf = np.zeros((0, d), np.float16); buf0 = 0
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    E0, E1 = (int(v) for v in a.episodes.split(":"))
    buf0 = int(sr[E0])
    for ep in range(E0, E1):
        L = int(e5[ep] - s5[ep])
        x = s.norm_latent(torch.from_numpy(lat5[s5[ep]:e5[ep]]).to(dev))[None]
        av = s.norm_action(torch.from_numpy(act5[s5[ep]:e5[ep]].astype(np.float32)).to(dev))[None]
        z = s.teacher_z(x, s.incoming(av), torch.arange(L, device=dev)[None], window=max(s.window, L))[0]
        if ft["mode"] == "posterior":
            m = torch.cat([z[:1], s.posterior(z[:-1], x[0, 1:], av[0, :-1])], 0)
        else:
            m = z
        r = np.arange(er[ep] - sr[ep])
        rows = m.float().cpu().numpy()[np.minimum(r // k, L - 1)].astype(np.float16)
        buf = np.concatenate([buf, rows]) if len(buf) else rows
        if len(buf) >= 1 << 19 or ep == E1 - 1:
            out[buf0:buf0 + len(buf)] = buf; buf0 += len(buf); buf = np.zeros((0, d), np.float16)
        if ep % 500 == 0:
            print(f"{ep}/{len(e5)}", flush=True)
assert buf0 == int(er[E1 - 1])
attrs = dict(run=str(a.run), step=int(ck["step"]), definition=f"memory of the SMT fine-tuned with the WM ({ft['mode']} "
             f"mode), k5 step r // {k} expanded to raw frames (scripts/export_smtft_og.py); rows filled only for episodes "
             + ",".join(sorted(set(out.attrs.get("filled", "").split(",") + [a.episodes]) - {""})),
             filled=",".join(sorted(set(out.attrs.get("filled", "").split(",") + [a.episodes]) - {""})))
out.attrs.update(attrs)
cfg2 = copy.deepcopy(cfg)
cfg2["smt_finetune"] = None
cfg2["memory"] = dict(key=key, dim=d, source=attrs)
cfg2["arguments"] = dict(cfg2["arguments"], memory_key=key, smt_finetune=None)
wm = {kk.removeprefix("_orig_mod.").removeprefix("wm."): v for kk, v in ck["ema"].items()
      if kk.removeprefix("_orig_mod.").startswith("wm.")}
o = ROOT / "logdir/sd3fm" / f"{run.name}_frozen"; o.mkdir(parents=True, exist_ok=True)
torch.save(dict(ema=wm, config=cfg2, step=ck["step"]), o / "final_ema.pt")
print(f"wrote {key} ({N} x {d}) and {o / 'final_ema.pt'}", flush=True)

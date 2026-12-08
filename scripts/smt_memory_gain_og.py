"""Memory gain of an OGBar SMT checkpoint on TRAINING vs held-out episodes (does z help the decoder where it could have
memorised?; user 2026-11-22). Memory gain = decoder MSE with another anchor's z minus with the anchor's own z (> 0: z
is used), over all scored future frames and over the frames where the bar tilt changed by > 5 deg (privileged weight
array loss_weight_tilt5; evaluation only), plus the reward-head BCE gain.

    pixi run python scripts/smt_memory_gain_og.py logdir/smt_sd3/<run>/latest.pt [--device cuda:0]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.data import EpisodeAnchors  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--device", default="cuda:0")
p.add_argument("--anchors", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--cache", default=None, help="default: the run's own training cache")
a = p.parse_args()
dev = torch.device(a.device)
model, ck = smt_from_checkpoint(ROOT / a.ckpt)
model = model.to(dev).eval()
data = EpisodeAnchors(ROOT / (a.cache or ck["config"]["arguments"]["cache"]), 0, weight_key="loss_weight_tilt5",
                      action_key=ck["config"]["arguments"].get("action_key") or "action")
args = ck["config"]["arguments"]
tr = args.get("train_episodes") or "0:4500"
lo, hi = (int(v) for v in tr.split(":"))
res = {"ckpt": a.ckpt, "step": int(ck["step"]), "train_episodes": tr}
for name, eps in [("train", np.arange(lo, hi))] + ([("held-out", np.arange(4500, 5000))] if len(data.lengths) >= 5000 else []):
    rs = np.random.default_rng(0)
    ep = rs.choice(eps, a.anchors); t = np.array([rs.integers(0, data.lengths[e] - 1) for e in ep])
    acc = {k: [] for k in ("own", "other", "own_w", "other_w", "bce_own", "bce_other")}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(ep), a.batch):
            b = {k: v.to(dev) for k, v in data.gather(ep[i:i + a.batch], t[i:i + a.batch]).items()}
            x = model.norm_latent(b["latents"]); act = model.norm_action(b["action"])
            tt, L = b["t"], b["length"]
            z = model.teacher_z(x, model.incoming(act), tt[:, None])[:, 0]
            fi = (tt[:, None] + torch.arange(model.H, device=dev)[None] + 1).clamp(max=x.shape[1] - 1)    # reward: x_{t+j+1}
            ti = model.future_index(tt, x.shape[1])[0] if hasattr(model, "future_index") else fi    # (B, H*K) targets
            tgt = torch.gather(x, 1, ti[..., None].expand(-1, -1, x.shape[-1]))
            wt = torch.gather(b["weight"], 1, ti)
            rt = torch.gather(b["reward"], 1, fi)
            for key, zz in (("own", z), ("other", z.roll(1, 0))):
                out = model.decode(zz, x, act, tt, L, True)
                pred, valid, rl = out[:3]
                vr = ((tt[:, None] + torch.arange(model.H, device=dev)[None] + 1) < L[:, None]).float()
                err = (pred.float() - tgt.float()).pow(2).mean(-1); vf = valid.float(); hw = (wt > 1).float() * vf
                acc[key].append(float((err * vf).sum() / vf.sum())); acc[key + "_w"].append(float((err * hw).sum() / hw.sum().clamp(min=1)))
                bce = F.binary_cross_entropy_with_logits(rl.float(), rt.float(), reduction="none")
                acc["bce_" + key].append(float((bce * vr).sum() / vr.sum()))
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    res[name] = dict(memory_gain=m["other"] - m["own"], memory_gain_tilt_frames=m["other_w"] - m["own_w"],
                     reward_bce_gain=m["bce_other"] - m["bce_own"], decoder_own=m["own"], decoder_tilt_frames_own=m["own_w"])
print(json.dumps(res, indent=1))

"""How much of what the future decoder takes from z is a clock? (2026-12-07, user: "certain actions happen correlated with
later in the episode")  For held-out play anchors (episode i, step t) the frozen decoder predicts the future frames from
  own        mu of episode i at t (the normal case)
  same-t     mu of ANOTHER episode at the SAME step t   (keeps the clock, loses the episode's own memory)
  other-t    mu of another episode at a random other step (loses both)
  zero       mu of the stage at its mean over anchors    (no memory at all)
Squared error per future frame (mean over latent features, over the valid future frames of the horizon, then over anchors).
clock share = (err other-t - err same-t) / (err other-t - err own): the part of the memory's value that only needs t.

    OGBAR_VER=v5 pixi run python scripts/z_time_swap_test.py --ckpt logdir/smt_sd3/ogv5_gkl11w_clubt0_s0/final.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.data import EpisodeAnchors  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", action="append", required=True)
p.add_argument("--cache", default="data/cache/ogbar_v5_k5_sd3_64px.zarr")
p.add_argument("--batches", type=int, default=40); p.add_argument("--batch", type=int, default=48)
p.add_argument("--device", default="cuda:0"); p.add_argument("--out", default="outputs/com_post/z_time_swap_test")
a = p.parse_args()
dev = torch.device(a.device)
data = EpisodeAnchors(ROOT / a.cache, holdout_last=500)
val = np.arange(4500, 5000); Lv = data.lengths[val]
rng = np.random.default_rng(0)


@torch.no_grad()
def mu_at(m, ep, t):
    b = data.gather(ep, t); x = m.norm_latent(b["latents"].to(dev)); act = m.norm_action(b["action"].to(dev))
    z = m.teacher_z(x, m.incoming(act), torch.as_tensor(t, device=dev)[:, None])[:, 0]
    return (m.mem_gain * z.float()) if m.gauss else z, x, act, b["length"].to(dev)


@torch.no_grad()
def err(m, z, x, act, t, L):
    pred, valid = m.decode(z.to(x.dtype), x, act, t, L)
    tgt_i, _ = m.future_index(t, x.shape[1])
    tgt = torch.gather(x, 1, tgt_i.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    vf = valid.float(); e = (pred.float() - tgt).pow(2).mean(-1)
    return ((e * vf).sum(1) / vf.sum(1).clamp(min=1)).cpu().numpy()


res, lines = {}, ["| checkpoint | own | same-t (other episode) | other-t (other episode) | no memory (mean mu) | clock share |",
                  "|---|---|---|---|---|---|"]
for ck in a.ckpt:
    m, _ = smt_from_checkpoint(ROOT / ck, map_location="cpu"); m = m.to(dev).eval()
    E = {k: [] for k in ("own", "same_t", "other_t", "zero")}
    for _ in range(a.batches):
        i = rng.choice(val, a.batch); t = np.array([rng.integers(0, data.lengths[e] - 1) for e in i])
        j = np.array([rng.choice(val[(Lv - 1 > tt) & (val != e)]) for e, tt in zip(i, t)])          # same step exists
        k = rng.choice(val, a.batch); tk = np.array([rng.integers(0, data.lengths[e] - 1) for e in k])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zi, x, act, L = mu_at(m, i, t); zj = mu_at(m, j, t)[0]; zk = mu_at(m, k, tk)[0]
            tt = torch.as_tensor(t, device=dev)
            E["own"].append(err(m, zi, x, act, tt, L)); E["same_t"].append(err(m, zj, x, act, tt, L))
            E["other_t"].append(err(m, zk, x, act, tt, L))
            E["zero"].append(err(m, zi.mean(0, keepdim=True).expand_as(zi), x, act, tt, L))
    r = {k: float(np.concatenate(v).mean()) for k, v in E.items()}
    r["clock_share"] = (r["other_t"] - r["same_t"]) / max(1e-9, r["other_t"] - r["own"])
    res[ck] = r
    lines.append(f"| {ck} | {r['own']:.4f} | {r['same_t']:.4f} | {r['other_t']:.4f} | {r['zero']:.4f} | {r['clock_share']:.2f} |")
    print(lines[-1], flush=True)
hdr = ["# Clock test: decoder error with z swapped between episodes, same vs other step", "",
       f"Held-out play episodes 4500-4999, {a.batches * a.batch} anchors (uniform over steps); future head over its full "
       "horizon; error = squared error per standardised latent feature, mean over valid future frames, then anchors; "
       "mu (no noise sample) fed through the frozen decoder.", ""]
Path(ROOT / f"{a.out}.md").write_text("\n".join(hdr + lines) + "\n"); Path(ROOT / f"{a.out}.json").write_text(json.dumps(res, indent=1))

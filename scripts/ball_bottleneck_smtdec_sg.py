"""Step 1, version 2 (docs/TRIPLETLOSS_TESTS.md 11): the bottleneck b = h(z) decoded by the FROZEN SMT future decoder.

Version 1 (scripts/ball_bottleneck_sg.py) trained its own small GRU reward decoder; b stayed near-empty (KL 0.1-0.6 nats,
reveal accuracy ~ memoryless): the GRU never learned to track swaps through the future frames. Here the decoder is the
P_z->future + reward model's own causal decoder + reward head, frozen, which already tracks swaps and sees the present
and future frames (teacher forced): its input z_t is replaced by u(b_t). Trained: h (z_t -> mu, log sigma, d dims) and
u (b -> 512). Loss = the SMT's own future loss (latent MSE over the future frames + reward BCE, weight 1) + beta * KL
(nats per sample, ramped up over the first 30 % of steps). Episodes 0-6,699; read-out as in version 1 on the static
frames of the 150 monitor episodes (6,700-7,199).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.data import EpisodeAnchors  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--smt", default="sg04s_smt_reward_unif0p1_s0")
p.add_argument("--beta", type=float, default=0.01)
p.add_argument("--dim", type=int, default=8)
p.add_argument("--steps", type=int, default=8000)
p.add_argument("--batch", type=int, default=48)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=float, default=0.3)
p.add_argument("--device", default="cuda:1")
a = p.parse_args()
dev = torch.device(a.device)
name = f"smtdec_b{a.dim}_beta{a.beta:g}"
run = ROOT / "outputs/ball_bottleneck" / name; run.mkdir(parents=True, exist_ok=True)

smt, _ = smt_from_checkpoint(ROOT / f"logdir/smt_sd3/{a.smt}/final.pt")
smt = smt.to(dev).eval().requires_grad_(False)
data = EpisodeAnchors(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", 0)
Zc = torch.from_numpy(zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
                      [f"smt_z/{a.smt}"][:])
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
EVAL_EPS = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]


class HU(nn.Module):
    def __init__(s, dim):
        super().__init__()
        s.h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * dim))
        s.u = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))

    def enc(s, z):
        mu, lv = s.h(z.float()).chunk(2, -1)
        return mu, lv.clamp(-8, 4)


net = HU(a.dim).to(dev)


def losses(b, zz):
    x = smt.norm_latent(b["latents"]); act = smt.norm_action(b["action"])
    t, L = b["t"], b["length"]
    pred, valid, r_logit = smt.decode(zz, x, act, t, L, True)
    W = smt.window
    fi = (t[:, None] + torch.arange(W, device=dev)[None] + 1).clamp(max=x.shape[1] - 1)
    tgt = torch.gather(x, 1, fi[..., None].expand(-1, -1, x.shape[-1]))
    vf = valid.float(); n = vf.sum(1).clamp(min=1)
    mse = (((pred.float() - tgt.float()).pow(2).mean(-1) * vf).sum(1) / n).mean()
    r_t = torch.gather(b["reward"].float(), 1, fi)
    bce = ((F.binary_cross_entropy_with_logits(r_logit.float(), r_t, reduction="none") * vf).sum(1) / n).mean()
    return mse, bce, r_logit


L_all = data.lengths
tr_eps = np.arange(6700)
cum = np.r_[0, np.cumsum(L_all[tr_eps] - 1)]
rs = np.random.default_rng(0)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
t0 = time.time()
for step in range(1, a.steps + 1):
    k = rs.integers(0, cum[-1], a.batch); e = np.searchsorted(cum, k, side="right") - 1
    ep, t = tr_eps[e], k - cum[e]
    b = {kk: v.to(dev) for kk, v in data.gather(ep, t).items()}
    z = Zc[torch.from_numpy(s0[ep] + t)].to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mu, lv = net.enc(z)
        bb = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        mse, bce, _ = losses(b, net.u(bb))
    kl = 0.5 * (mu.float().pow(2) + lv.float().exp() - 1 - lv.float())
    loss = mse + bce + a.beta * min(1.0, step / (a.warmup * a.steps)) * kl.sum(1).mean()
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % 250 == 0:
        print(json.dumps(dict(step=step, mse=round(float(mse), 5), bce=round(float(bce), 5),
                              kl_nats=round(float(kl.detach().sum(1).mean()), 3),
                              kl_per_dim=[round(float(x), 2) for x in kl.detach().mean(0)], s=round(time.time() - t0))),
              flush=True)

# ---- read-out
net.eval()
rows = []
for ep in EVAL_EPS:
    lo, hi = int(s0[ep]), int(ends[ep])
    rgb = st["rgb"][lo:hi].astype(np.float32)
    d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
    moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
    for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved)):
        rows.append((lo + t, ep, int(st["ball_slot"][lo + t]), int(st["ball_start"][ep])))
rows = np.array(rows)
with torch.no_grad():
    mu, _ = net.enc(Zc[torch.from_numpy(rows[:, 0])].to(dev))
B = mu.float().cpu().numpy(); Zr = Zc[torch.from_numpy(rows[:, 0])].float().numpy()
ball, ep_, start = rows[:, 2], rows[:, 1], rows[:, 3]


def knn(X, y, metric):
    if metric == "cos":
        X = X / np.linalg.norm(X, axis=1, keepdims=True); D = -(X @ X.T)
    else:
        sq = (X ** 2).sum(1); D = sq[:, None] + sq[None] - 2 * X @ X.T
    D[ep_[:, None] == ep_[None]] = np.inf
    nn_ = np.argpartition(D, 10, axis=1)[:, :10]
    return float((np.array([np.bincount(y[r], minlength=3).argmax() for r in nn_]) == y).mean())


def linear(X, y):
    from sklearn.linear_model import LogisticRegression
    tr = np.isin(ep_, EVAL_EPS[:100])
    return float(LogisticRegression(max_iter=3000).fit(X[tr], y[tr]).score(X[~tr], y[~tr]))


rev = {"b": [0, 0], "z": [0, 0]}
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for ep in EVAL_EPS:
        lo, hi = int(s0[ep]), int(ends[ep])
        ph = st["phase"][lo:hi]; c = st["action"][lo:hi]
        lifts = np.flatnonzero((ph == 4) & c.any(1) & np.r_[True, (c[1:] != c[:-1]).any(1)])
        if not len(lifts):
            continue
        b = {kk: v.to(dev) for kk, v in data.gather(np.full(len(lifts), ep), lifts - 1).items()}
        z = Zc[torch.from_numpy(lo + lifts - 1)].to(dev)
        truth = b["reward"][torch.arange(len(lifts)), torch.from_numpy(lifts + 1).to(dev)] > 0.5
        for key, zz in (("b", net.u(net.enc(z)[0])), ("z", z.to(torch.bfloat16))):
            _, _, rl = losses(b, zz)
            rev[key][0] += int(((rl[:, 1] > 0) == truth).sum()); rev[key][1] += len(lifts)
res = dict(beta=a.beta, dim=a.dim, smt=a.smt, steps=a.steps, n_frames=int(len(rows)), decoder="frozen SMT",
           b=dict(knn_ball_now=knn(B, ball, "euclid"), knn_ball_start=knn(B, start, "euclid"),
                  linear_ball_now=linear(B, ball), reveal_acc_monitor=rev["b"][0] / rev["b"][1]),
           z_ref=dict(knn_ball_now=knn(Zr, ball, "cos"), knn_ball_start=knn(Zr, start, "cos"),
                      linear_ball_now=linear(Zr, ball), reveal_acc_monitor=rev["z"][0] / rev["z"][1]),
           kl_per_dim_eval=[round(float(x), 3) for x in (0.5 * mu.float().pow(2)).mean(0).cpu()])
json.dump(res, open(run / "metrics.json", "w"), indent=1)
np.savez(run / "eval.npz", b=B, z=Zr, ball=ball, ep=ep_, start=start)
torch.save(net.state_dict(), run / "net.pt")
print(json.dumps(res))

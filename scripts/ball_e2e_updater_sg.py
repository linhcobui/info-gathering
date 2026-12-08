"""The fix for the carried memory b (user go 2026-11-20; docs/CARRIED_B.md "Diagnostics"): train the carried updater
END TO END through the frozen SMT decoder with the KL bottleneck. No b* target, no copy of z.

Carried state (8-d), stochastic only for decoding:
    mu_t = mu_{t-1} + f_mu(mu_{t-1}, e(x_{t-2}), e(x_{t-1}), e(x_t), a_{t-1}),   mu_{-1} = learned start vector
    log sigma_t = f_sig(same input);  b_t = mu_t + sigma_t * eps  (decoding only; mu is what is carried and cached)
Loss at K random anchors t per episode: the frozen P_z->future + reward decoder + reward head (sg04s_smt_reward_unif0p1_s0)
with u(b_t) in place of z_t: latent MSE over the future frames + reward BCE (means over the future frames, as in
scripts/ball_bottleneck_smtdec_sg.py), + beta * KL(N(mu_t, sigma_t^2) || N(0, I)) averaged over every frame (nats),
beta ramped up over the first 30 % of steps. u starts from the step-1 bottleneck (smtdec_b8_beta0.001) and trains.
Whole episodes are unrolled (BPTT through every frame). Episodes 0-6,699; read-outs on 6,700-7,199 and eval v2.

  train: fit; read-outs: ball cup from mu by a 15-NN fitted on mu of the held-out static frames (true cups; evaluation
         only), on those frames (leave-one-episode-out is not needed: fitted and scored on different splits below), the
         real-lift stores, and eval v2 by swap count 0-10.
  cache: mu_t for every frame of the given latent caches as smt_z/<name>.
"""
import argparse
import json
import subprocess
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
p.add_argument("cmd", choices=["train", "cache"])
p.add_argument("--smt", default="sg04s_smt_reward_unif0p1_s0")
p.add_argument("--init-u", default="outputs/ball_bottleneck/smtdec_b8_beta0.001/net.pt")
p.add_argument("--name", default="be2e_b8_s0")
p.add_argument("--beta", type=float, default=0.001)
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--episodes", type=int, default=32, help="episodes per step")
p.add_argument("--anchors", type=int, default=4, help="decoded anchors per episode")
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=float, default=0.3)
p.add_argument("--device", default="cuda:0")
p.add_argument("--cache", nargs="+", default=[])
a = p.parse_args()
dev = torch.device(a.device)
OUT = ROOT / "outputs/ball_post" / a.name
OUT.mkdir(parents=True, exist_ok=True)
D = 8
CACHE = ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr"

data = EpisodeAnchors(CACHE, 0)
LAT = data.latents
lm = LAT[:200000].float().mean((0, 2, 3)).view(1, 16, 1, 1); ls = LAT[:200000].float().std((0, 2, 3)).view(1, 16, 1, 1)


class Enc(nn.Module):
    def __init__(s, d=128):
        super().__init__()
        s.register_buffer("lm", lm); s.register_buffer("ls", ls)
        s.c = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                            nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, d))

    def forward(s, x):
        sh = x.shape[:-3]
        return s.c(((x.float() - s.lm) / s.ls).reshape(-1, 16, 8, 8)).reshape(*sh, -1)


class E2E(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = Enc()
        s.mu0 = nn.Parameter(torch.zeros(D))
        s.f = nn.Sequential(nn.Linear(D + 3 * 128 + 3, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                            nn.Linear(256, 2 * D))
        s.u = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))

    def run(s, lat, act):
        """lat (B, T, 16, 8, 8) raw, act (B, T, 3) -> mu, log sigma (B, T, D)."""
        e = s.enc(lat)
        e2 = torch.cat([e[:, :1], e[:, :1], e], 1)
        ap = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)
        mu = s.mu0.expand(lat.shape[0], -1)
        mus, lss = [], []
        for t in range(lat.shape[1]):
            d, lsg = s.f(torch.cat([mu, e2[:, t], e2[:, t + 1], e2[:, t + 2], ap[:, t]], -1)).chunk(2, -1)
            mu = mu + d
            mus.append(mu); lss.append(lsg.clamp(-8, 4))
        return torch.stack(mus, 1), torch.stack(lss, 1)


net = E2E().to(dev)


def carried(lat_all, act_all, starts, lengths, chunk=256):
    N = int(starts[-1] + lengths[-1]); B = np.zeros((N, D), np.float32)
    order = np.argsort(lengths)
    with torch.no_grad():
        for i in range(0, len(order), chunk):
            eps = order[i:i + chunk]; T = int(lengths[eps].max())
            idx = starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])
            mu, _ = net.run(lat_all[torch.from_numpy(idx)].to(dev), act_all[torch.from_numpy(idx)].to(dev))
            for r, ep in enumerate(eps):
                B[starts[ep]:starts[ep] + lengths[ep]] = mu[r, :lengths[ep]].float().cpu().numpy()
    return B


if a.cmd == "cache":
    ck = torch.load(OUT / "e2e.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for cache in a.cache:
        c = zarr.open_group(str(ROOT / cache), mode="a")
        e_ = c["episode_ends"][:].astype(np.int64); s_ = np.r_[0, e_[:-1]]
        B = carried(torch.from_numpy(c["latents"][:]), torch.from_numpy(c["action"][:].astype(np.float32)), s_, e_ - s_)
        arr = c.create_dataset(f"smt_z/{a.name}", data=B.astype(np.float16), chunks=(65536, D), overwrite=True)
        arr.attrs.update(dict(run=f"outputs/ball_post/{a.name}", checkpoint="e2e.pt", step=int(ck["step"]),
                              git_commit=commit, d=D, definition="mu_t carried by the end-to-end ball updater over "
                              "frames 0..t (scripts/ball_e2e_updater_sg.py)"))
        print(f"{cache}: smt_z/{a.name} {B.shape}", flush=True)
    sys.exit()

# ---- train
smt, _ = smt_from_checkpoint(ROOT / f"logdir/smt_sd3/{a.smt}/final.pt")
smt = smt.to(dev).eval().requires_grad_(False)
if a.init_u:
    sd = torch.load(ROOT / a.init_u, map_location="cpu")
    net.u.load_state_dict({k[2:]: v for k, v in sd.items() if k.startswith("u.")})
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
L_all = data.lengths; tr_eps = np.arange(6700); rs = np.random.default_rng(0); t0 = time.time()


def step_loss(eps, beta):
    b = {k: v.to(dev) for k, v in data.gather(eps, np.zeros(len(eps), np.int64)).items()}
    W = b["latents"].shape[1]
    mu, lsg = net.run(b["latents"], b["action"])                                   # (B, W, D)
    Lb = b["length"]
    v = (torch.arange(W, device=dev)[None] < Lb[:, None]).float()
    kl = 0.5 * (mu.float().pow(2) + (2 * lsg.float()).exp() - 1 - 2 * lsg.float()).sum(-1)
    kl = (kl * v).sum() / v.sum()
    K = a.anchors
    t = torch.stack([torch.from_numpy(rs.integers(0, int(L) - 1, K)) for L in Lb.cpu().numpy()]).to(dev)   # (B, K)
    bi = torch.arange(len(eps), device=dev)[:, None].expand(-1, K).reshape(-1); tf = t.reshape(-1)
    m, s_ = mu[bi, tf], lsg[bi, tf]
    zz = net.u(m + s_.exp() * torch.randn_like(m))
    x = smt.norm_latent(b["latents"][bi]); act = smt.norm_action(b["action"][bi])
    pred, valid, r_logit = smt.decode(zz, x, act, tf, Lb[bi], True)
    fi = (tf[:, None] + torch.arange(smt.window, device=dev)[None] + 1).clamp(max=x.shape[1] - 1)
    tgt = torch.gather(x, 1, fi[..., None].expand(-1, -1, x.shape[-1]))
    vf = valid.float(); n = vf.sum(1).clamp(min=1)
    mse = (((pred.float() - tgt.float()).pow(2).mean(-1) * vf).sum(1) / n).mean()
    r_t = torch.gather(b["reward"][bi].float(), 1, fi)
    bce = ((F.binary_cross_entropy_with_logits(r_logit.float(), r_t, reduction="none") * vf).sum(1) / n).mean()
    return mse + bce + beta * kl, dict(mse=float(mse), bce=float(bce), kl_nats=float(kl))


for step in range(1, a.steps + 1):
    beta = a.beta * min(1.0, step / (a.warmup * a.steps))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, m = step_loss(rs.choice(tr_eps, a.episodes, replace=False), beta)
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if step % 250 == 0 or step == a.steps:
        print(json.dumps(dict(step=step, **{k: round(v, 5) for k, v in m.items()}, s=round(time.time() - t0))), flush=True)
torch.save(dict(model=net.state_dict(), step=a.steps, args=vars(a)), OUT / "e2e.pt")

# ---- read-outs (true ball cups used for evaluation only)
net.eval()
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; starts = np.r_[0, ends[:-1]]
sel = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
gi, ball, epi = [], [], []
for ep in sel:
    lo, hi = int(starts[ep]), int(ends[ep])
    rgb = st["rgb"][lo:hi].astype(np.float32)
    d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
    moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
    for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved)):
        gi.append(lo + t); ball.append(int(st["ball_slot"][lo + t])); epi.append(ep)
gi, ball, epi = np.array(gi), np.array(ball), np.array(epi)
s_ = starts[sel]; l_ = (ends - starts)[sel]
cat = np.concatenate([np.arange(s, s + l) for s, l in zip(s_, l_)])
Bm = carried(LAT[cat], data.action[cat], np.r_[0, np.cumsum(l_)[:-1]], l_)
loc = {g_: i for i, g_ in enumerate(cat)}
Bs = Bm[[loc[x] for x in gi]]
fit = np.isin(epi, sel[:100])                                       # fit the read-out on 100 episodes, score on 50
clf = KNeighborsClassifier(15).fit(Bs[fit], ball[fit])
res = dict(name=a.name, beta=a.beta, steps=a.steps, static_frames_scored=int((~fit).sum()),
           ball_static_heldout=float(clf.score(Bs[~fit], ball[~fit])),
           kl_per_dim=[round(float(x), 3) for x in (0.5 * Bs ** 2).mean(0)])
for side in ("seen", "unseen"):
    G = zarr.open_group(ROOT / f"data/shellgame_lifts_{side}.zarr", mode="r")
    C = zarr.open_group(ROOT / f"data/cache/shellgame_lifts_{side}_sd3_64px.zarr", mode="r")
    e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]; L2 = G["context_len"][:].astype(np.int64)
    Bl = carried(torch.from_numpy(C["latents"][:]), torch.from_numpy(C["action"][:].astype(np.float32)), s2, e_ - s2)
    res[f"lifts_{side}"] = float(clf.score(Bl[s2 + L2 - 1], G["final_slot"][:]))
G = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
C = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr", mode="r")
e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]
keep = np.flatnonzero(G["n_swaps"][:] <= 10)
Bl = carried(torch.from_numpy(C["latents"][:]), torch.from_numpy(C["action"][:].astype(np.float32)), s2, e_ - s2)
ok = clf.predict(Bl[s2[keep] + G["context_len"][:][keep] - 1]) == G["final_slot"][:][keep]
tn, tp = st["n_swaps"][:], st["swap_pairs"][:]
train_seq = {tuple(map(tuple, tp[i][:tn[i]])) for i in range(len(tn))}
n = G["n_swaps"][:][keep]; sp = G["swap_pairs"][:][keep]
seen = np.array([tuple(map(tuple, sp[i][:n[i]])) in train_seq for i in range(len(keep))])
dep = {"0-4 seen": ok[seen & (n <= 4)].mean(), "4 unseen": ok[~seen & (n == 4)].mean()}
for k in range(5, 11):
    dep[str(k)] = ok[n == k].mean()
dep["5-10"] = ok[n >= 5].mean()
res["depth_eval_v2"] = {k: round(float(v), 3) for k, v in dep.items()}
json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))

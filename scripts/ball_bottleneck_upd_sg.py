"""Update penalty on the 8-d bottleneck b (docs/UPDATE_PENALTY.md, quick version; user, 2026-11-21).

Starts from the stage-1 bottleneck (scripts/ball_bottleneck_smtdec_sg.py, beta 0.001: b_t = mu(h(z_t)) decoded by the
FROZEN SMT future decoder + reward head through u) and adds the cost of the memory's step:

    C = mean over anchors of sqrt(|mu(h(z_{t+1})) - mu(h(z_t))|^2 + eps) / sqrt(d)     (unsquared length, d = 8)
    loss = latent MSE + coef_reward * reward BCE + beta * KL (stage 1: coef_reward 1) + lambda * C
--watch picks the held-out losses the stop rule reads (default all three; reward-only run: bce,reveal_bce).

The KL's posterior noise gives the step length its unit (docs/UPDATE_PENALTY.md 2.4). Nothing privileged is trained on.

lambda schedule (docs/UPDATE_PENALTY.md 3), learning rate constant throughout:
  - baseline stage at lambda = 0 (S steps, 4 held-out evaluations -> mean and spread of each watched loss);
  - stages k = 0, 1, ...: lambda_k = lambda_0 * r^k, S steps each, one held-out evaluation at the end;
    lambda_0 is set so lambda_0 * C = 1 % of (MSE + BCE) at the start;
  - watched on held-out anchors (episodes 6,700-7,199): latent MSE, reward BCE, and reward BCE at reveal frames only
    (the frame right after a lift starts, found from the actions);
  - stop at the first stage k where any watched loss > mean + max(3 spread, tol * mean) at k and k+1;
    lambda* = lambda_{k-1}; restore the end of stage k-1 and train on at lambda* for --continue-steps.
Diagnostics (true cup and phase read only here, for evaluation), for the start net and the result:
  ball read-outs at static frames of the 150 monitor episodes, time-bin read-out (8-frame bins of t, 15-NN), reveal
  accuracy, and the update profile: mean step length by the phase of the arriving frame.
Writes outputs/ball_bottleneck/<name>/: net.pt (same format as stage 1, so ball_post_updater_sg.py --bottleneck reads
it), stages.jsonl, metrics.json, net_stage<k>.pt (last 3 before the stop); figures/ball_bottleneck/<name>_profile.png.
"""
import argparse
import copy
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
sys.path.insert(0, str(ROOT / "scripts"))
from world_model.models.smt_sd3.data import EpisodeAnchors  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--smt", default="sg04s_smt_reward_unif0p1_s0")
p.add_argument("--init", default="outputs/ball_bottleneck/smtdec_b8_beta0.001/net.pt")
p.add_argument("--name", default="smtdec_b8_beta0.001_upd")
p.add_argument("--beta", type=float, default=0.001)
p.add_argument("--dim", type=int, default=8)
p.add_argument("--batch", type=int, default=48)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--stage-steps", type=int, default=1000)
p.add_argument("--ratio", type=float, default=2.0)
p.add_argument("--max-stages", type=int, default=24)
p.add_argument("--lam0", type=float, default=0.0, help="0 = calibrate: lambda_0 * C = 1 %% of MSE + BCE at the start")
p.add_argument("--tol", type=float, default=0.02)
p.add_argument("--continue-steps", type=int, default=3000)
p.add_argument("--eval-anchors", type=int, default=3072)
p.add_argument("--coef-reward", type=float, default=1.0, help="weight of the reward BCE in the training loss")
p.add_argument("--watch", default="mse,bce,reveal_bce", help="held-out losses the stop rule watches")
p.add_argument("--cost", choices=["abs", "rel"], default="abs", help="rel: step length / spread of b over the batch "
               "(scale-free, docs/UPDATE_PENALTY.md 6.2 option 1)")
p.add_argument("--noise", choices=["kl", "fixed"], default="kl", help="fixed: b = mu RMS-normalised per vector, decoder "
               "reads b + sigma * noise with sigma fixed, no KL (option 2)")
p.add_argument("--sigma", type=float, default=0.3)
p.add_argument("--shape", choices=["length", "l0", "peak"], default="length", help="cost of one step of relative length "
               "d = |db| / spread (with --cost rel): length = d; l0 = 1 - exp(-(d/eps)^2) (counts moves, size free once "
               "moving); peak = (d/eps) exp(1 - d/eps) (dearest at d = eps, cheaper for bigger jumps: 0 or huge)")
p.add_argument("--eps", type=float, default=0.1)
p.add_argument("--penalty", choices=["step", "club", "mix", "mog"], default="step", help="what lambda multiplies: step = the "
               "step cost above; club = CLUB upper bound of I(history; b) with the encoder's own Gaussian q(b|z) "
               "(Cheng et al. 2020; too loose here: ~51 nats vs KL ~1.5, dominated by small-sigma outliers); mix = "
               "E[log q(b_i|z_i) - log mean_{j != i} q(b_i|z_j)], the batch's other posteriors as the marginal (the "
               "minibatch aggregate-posterior estimate of I, as in beta-TCVAE; <= log(B-1)); mog = rate E[log q(b|z) - log p(b)] with a learned mixture-of-Gaussians marginal p "
               "(>= I(history; b), tight when p = the aggregate posterior; no Gaussian-shape pressure, so blobs are free)")
p.add_argument("--mog-k", type=int, default=16)
p.add_argument("--warm-steps", type=int, default=0, help="lambda = 0 steps before the baseline (to adapt u to a new b)")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()
dev = torch.device(a.device)
torch.manual_seed(0)
run = ROOT / "outputs/ball_bottleneck" / a.name; run.mkdir(parents=True, exist_ok=True)
log = open(run / "stages.jsonl", "w")

smt, _ = smt_from_checkpoint(ROOT / f"logdir/smt_sd3/{a.smt}/final.pt")
smt = smt.to(dev).eval().requires_grad_(False)
data = EpisodeAnchors(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", 0)
Zc = torch.from_numpy(zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
                      [f"smt_z/{a.smt}"][:])
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]
EVAL_EPS = json.load(open(ROOT / "figures/triplet_tests/tsne_triplet_static.json"))["episodes"]
PHASE = st["phase"][:]; BALL = st["ball_slot"][:]


class HU(nn.Module):                                   # same as scripts/ball_bottleneck_smtdec_sg.py
    def __init__(s, dim):
        super().__init__()
        s.h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * dim))
        s.u = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))

    def enc(s, z):
        mu, lv = s.h(z.float()).chunk(2, -1)
        return mu, lv.clamp(-8, 4)


net = HU(a.dim).to(dev)
net.load_state_dict(torch.load(ROOT / a.init, map_location="cpu"))
init_state = copy.deepcopy(net.state_dict())


class MoG(nn.Module):                                  # learned marginal p(b) for --penalty mog
    def __init__(s, k, d):
        super().__init__()
        s.logit = nn.Parameter(torch.zeros(k)); s.m = nn.Parameter(torch.randn(k, d)); s.ls = nn.Parameter(torch.zeros(k, d))

    def logp(s, b):                                    # (B, d) -> (B,)
        b = b.float()[:, None]
        comp = -0.5 * (((b - s.m) / s.ls.exp()).pow(2) + 2 * s.ls + np.log(2 * np.pi)).sum(-1)
        return torch.logsumexp(comp + torch.log_softmax(s.logit, 0), 1)


if a.penalty == "mog":
    net.prior = MoG(a.mog_k, a.dim).to(dev)


def log_q(bb, mu, lv):
    """log q(b_i | z_j) for all pairs (B, B), the encoder's diagonal Gaussian."""
    bb, mu, lv = bb.float()[:, None], mu.float()[None], lv.float()[None]
    return -0.5 * (((bb - mu).pow(2) / lv.exp()) + lv + np.log(2 * np.pi)).sum(-1)


def info(mu, lv, bb):
    """estimate of I(history; b) on a batch (nats)."""
    L = log_q(bb, mu, lv)
    B = L.shape[0]; off = ~torch.eye(B, dtype=torch.bool, device=L.device)
    if a.penalty == "club":
        return L.diagonal().mean() - L[off].mean()
    if a.penalty == "mix":
        lm = torch.logsumexp(L.masked_fill(~off, float("-inf")), 1) - np.log(B - 1)
        return (L.diagonal() - lm).mean()
    return (L.diagonal() - net.prior.logp(bb)).mean()


def losses(b, zz):
    """latent MSE, reward BCE, reward BCE at reveal frames, reward logits (the SMT's own future loss)."""
    x = smt.norm_latent(b["latents"]); act = smt.norm_action(b["action"])
    t, L = b["t"], b["length"]
    pred, valid, r_logit = smt.decode(zz, x, act, t, L, True)
    W = smt.window
    fi = (t[:, None] + torch.arange(W, device=dev)[None] + 1).clamp(max=x.shape[1] - 1)
    tgt = torch.gather(x, 1, fi[..., None].expand(-1, -1, x.shape[-1]))
    vf = valid.float(); n = vf.sum(1).clamp(min=1)
    mse = (((pred.float() - tgt.float()).pow(2).mean(-1) * vf).sum(1) / n).mean()
    r_t = torch.gather(b["reward"].float(), 1, fi)
    bce_all = F.binary_cross_entropy_with_logits(r_logit.float(), r_t, reduction="none")
    bce = ((bce_all * vf).sum(1) / n).mean()
    lift = b["action"].abs().sum(-1) > 0
    onset = lift & ~torch.cat([torch.zeros_like(lift[:, :1]), lift[:, :-1]], 1)
    rv = (torch.gather(onset, 1, (fi - 1).clamp(min=0)) & valid.bool()).float()
    return mse, bce, (bce_all * rv).sum() / rv.sum().clamp(min=1), r_logit


def code(z):
    """b's mean (and log variance): mu(h(z)), RMS-normalised per vector when --noise fixed."""
    mu, lv = net.enc(z)
    if a.noise == "fixed":
        mu = mu * torch.rsqrt(mu.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(mu.dtype)
    return mu, lv


def spread(mu):
    """sqrt(mean over the batch of |b - mean b|^2)."""
    return (mu.float() - mu.float().mean(0)).pow(2).sum(-1).mean().sqrt()


def cost(mu0, mu1):
    if a.shape == "length":
        c = step_len(mu0, mu1).mean()
        return c * a.dim ** 0.5 / spread(mu0) if a.cost == "rel" else c
    d = step_len(mu0, mu1) * a.dim ** 0.5 / spread(mu0) / a.eps          # relative step in units of eps
    return (1 - torch.exp(-d.pow(2))).mean() if a.shape == "l0" else (d * torch.exp(1 - d)).mean()


def step_len(mu0, mu1):
    return ((mu1.float() - mu0.float()).pow(2).sum(-1) + 1e-8).sqrt() / a.dim ** 0.5


def batch_of(ep, t):
    b = {kk: v.to(dev) for kk, v in data.gather(ep, t).items()}
    return b, Zc[torch.from_numpy(s0[ep] + t)].to(dev), Zc[torch.from_numpy(s0[ep] + t + 1)].to(dev)


# held-out anchors (fixed): episodes 6,700-7,199, t in 0..L-2
L_all = data.lengths
ho = np.arange(6700, 7200); cum_h = np.r_[0, np.cumsum(L_all[ho] - 1)]
kk_ = np.random.default_rng(1).choice(cum_h[-1], a.eval_anchors, replace=False)
eh = np.searchsorted(cum_h, kk_, side="right") - 1
HO_EP, HO_T = ho[eh], kk_ - cum_h[eh]


def evaluate():
    net.eval(); acc = np.zeros(3); n = 0; M0, M1 = [], []; P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(HO_EP), 96):
            b, z0, z1 = batch_of(HO_EP[i:i + 96], HO_T[i:i + 96])
            mu0, lv0 = code(z0); mu1, _ = code(z1)
            mse, bce, rev, _ = losses(b, net.u(mu0))
            if a.penalty != "step":
                P.append(float(info(mu0, lv0, mu0 + torch.randn_like(mu0) * (0.5 * lv0).exp())))
            m = len(z0); acc += m * np.array([float(mse), float(bce), float(rev)]); n += m
            M0.append(mu0.float()); M1.append(mu1.float())
    net.train()
    M0, M1 = torch.cat(M0), torch.cat(M1)
    out = dict(zip(["mse", "bce", "reveal_bce"], (acc / n).tolist()))
    out.update(C=float(step_len(M0, M1).mean()), spread=float(spread(M0)),
               Cu=float(cost(M0, M1)) if a.penalty == "step" else float(np.mean(P)))
    return out


tr_eps = np.arange(6700)
cum = np.r_[0, np.cumsum(L_all[tr_eps] - 1)]
rs = np.random.default_rng(0)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
t0 = time.time(); gstep = 0


def train(steps, lam):
    global gstep
    for _ in range(steps):
        k = rs.integers(0, cum[-1], a.batch); e = np.searchsorted(cum, k, side="right") - 1
        b, z0, z1 = batch_of(tr_eps[e], k - cum[e])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, lv = code(z0); mu1, _ = code(z1)
            sig = a.sigma if a.noise == "fixed" else (0.5 * lv).exp()
            bb = mu + torch.randn_like(mu) * sig
            mse, bce, _, _ = losses(b, net.u(bb))
        kl = 0.5 * (mu.float().pow(2) + lv.float().exp() - 1 - lv.float())
        beta = a.beta if a.noise == "kl" else 0.0
        pen = cost(mu, mu1) if a.penalty == "step" else info(mu, lv, bb)
        loss = mse + a.coef_reward * bce + beta * kl.sum(1).mean() + lam * pen
        if a.penalty == "mog":                     # fit the marginal to the codes at every lambda (only p moves here)
            loss = loss - net.prior.logp(bb.detach()).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); gstep += 1


def record(**kw):
    kw.update(step=gstep, s=round(time.time() - t0)); log.write(json.dumps(kw) + "\n"); log.flush(); print(json.dumps(kw), flush=True)


# ---- baseline stage (lambda = 0): noise floor of the watched losses
start = evaluate(); record(stage="start", lam=0.0, **start)
if a.warm_steps:
    train(a.warm_steps, 0.0); record(stage="warm", lam=0.0, **evaluate())
base = []
for q in range(4):
    train(a.stage_steps // 4, 0.0); base.append(evaluate()); record(stage="base", lam=0.0, **base[-1])
WATCH = a.watch.split(",")
mu_ = {w: float(np.mean([r[w] for r in base])) for w in WATCH}
sd_ = {w: float(np.std([r[w] for r in base], ddof=1)) for w in WATCH}
thr = {w: mu_[w] + max(3 * sd_[w], a.tol * mu_[w]) for w in WATCH}
lam0 = a.lam0 or 0.01 * (base[-1]["mse"] + a.coef_reward * base[-1]["bce"]) / base[-1]["Cu"]
record(stage="floor", lam0=lam0, mean=mu_, spread=sd_, threshold=thr)

# ---- ramp
saved = {-1: (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()), 0.0)}
flags, stop_k = [], None
for k in range(a.max_stages):
    lam = lam0 * a.ratio ** k
    train(a.stage_steps, lam); r = evaluate()
    over = [w for w in WATCH if r[w] > thr[w]]
    flags.append(bool(over)); record(stage=k, lam=lam, over=over, **r)
    saved[k] = (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()), lam)
    if len(flags) >= 2 and flags[-1] and flags[-2]:
        stop_k = k - 1; break
k_star = (stop_k - 1) if stop_k is not None else a.max_stages - 1
for k in [k for k in saved if k_star - 2 <= k <= k_star and k >= 0]:
    torch.save(saved[k][0], run / f"net_stage{k}.pt")
sd, od, lam_star = saved[k_star]
net.load_state_dict(sd); opt.load_state_dict(od)
record(stage="stop", first_flag=stop_k, k_star=k_star, lam_star=lam_star)
train(a.continue_steps, lam_star); final = evaluate(); record(stage="final", lam=lam_star, **final)
torch.save(net.state_dict(), run / "net.pt")

# ---- diagnostics (true cup, phase: evaluation only)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

rows, all_frames = [], []
for ep in EVAL_EPS:
    lo, hi = int(s0[ep]), int(ends[ep])
    rgb = st["rgb"][lo:hi].astype(np.float32)
    d = np.r_[np.inf, np.abs(np.diff(rgb, axis=0)).mean((1, 2, 3))]
    moved = np.flatnonzero(np.isfinite(d) & (d >= 0.05))[0]
    for t in np.flatnonzero((d < 0.05) & (np.arange(hi - lo) > moved)):
        rows.append((lo + t, ep, int(BALL[lo + t]), t))
    for t in range(hi - lo - 1):                        # step t -> t+1, labelled by the arriving frame t+1
        all_frames.append((lo + t, ep, int(PHASE[lo + t + 1]), bool(d[t + 1] < 0.05), t))
rows = np.array(rows); all_frames = np.array(all_frames)
ep_r = rows[:, 1]; fit = np.isin(ep_r, EVAL_EPS[:100])
PH = {v: k for k, v in st.attrs["phases"].items()}


GV = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
CV = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr", mode="r")
_e = GV["episode_ends"][:]; _s = np.r_[0, _e[:-1]]; _n = GV["n_swaps"][:]; _k = np.flatnonzero(_n <= 10)
ZV = torch.from_numpy(CV[f"smt_z/{a.smt}"][:][_s[_k] + GV["context_len"][:][_k] - 1]).float()
YV = GV["final_slot"][:][_k]; NV = _n[_k]


def diag():
    net.eval()
    with torch.no_grad():
        B = code(Zc[torch.from_numpy(rows[:, 0])].to(dev))[0].float().cpu().numpy()
        m0 = code(Zc[torch.from_numpy(all_frames[:, 0])].to(dev))[0]
        m1 = code(Zc[torch.from_numpy(all_frames[:, 0] + 1)].to(dev))[0]
        dl = step_len(m0, m1).cpu().numpy()
        spr = float(spread(m0))
        perm = np.random.default_rng(0).permutation(len(rows))
        mu_r, lv_r = code(Zc[torch.from_numpy(rows[perm, 0])].to(dev))
        g_ = torch.Generator(device=dev).manual_seed(0)
        Ic, Im = [], []
        for i in range(0, len(mu_r) - 255, 256):
            m_, l_ = mu_r[i:i + 256].float(), lv_r[i:i + 256].float()
            bb_ = m_ + torch.randn(m_.shape, generator=g_, device=dev) * (0.5 * l_).exp()
            Lq = log_q(bb_, m_, l_); off = ~torch.eye(len(m_), dtype=torch.bool, device=dev)
            Ic.append(float(Lq.diagonal().mean() - Lq[off].mean()))
            Im.append(float((Lq.diagonal() - (torch.logsumexp(Lq.masked_fill(~off, float("-inf")), 1) - np.log(len(m_) - 1))).mean()))
        kln = float((0.5 * (mu_r.float().pow(2) + lv_r.float().exp() - 1 - lv_r.float())).sum(1).mean())
    sq = (B ** 2).sum(1); D = sq[:, None] + sq[None] - 2 * B @ B.T; D[ep_r[:, None] == ep_r[None]] = np.inf
    nn_ = np.argpartition(D, 10, axis=1)[:, :10]
    knn10 = float((np.array([np.bincount(rows[r, 2], minlength=3).argmax() for r in nn_]) == rows[:, 2]).mean())
    tb = rows[:, 3] // 8
    out = dict(ball_10nn_other_eps=knn10,
               ball_15nn_selffit=float(KNeighborsClassifier(15).fit(B[fit], rows[fit, 2]).score(B[~fit], rows[~fit, 2])),
               ball_linear=float(LogisticRegression(max_iter=3000).fit(B[fit], rows[fit, 2]).score(B[~fit], rows[~fit, 2])),
               time_bin_15nn=float(KNeighborsClassifier(15).fit(B[fit], tb[fit]).score(B[~fit], tb[~fit])),
               time_bin_chance=float(np.bincount(tb[~fit]).max() / (~fit).sum()),
               mean_step=float(dl.mean()),
               mean_step_static_frames=float(dl[all_frames[:, 3] == 1].mean()),
               mean_step_moving_frames=float(dl[all_frames[:, 3] == 0].mean()),
               mean_step_by_phase={PH[p_]: float(dl[all_frames[:, 2] == p_].mean()) for p_ in np.unique(all_frames[:, 2])},
               path_share_by_phase={PH[p_]: float(dl[all_frames[:, 2] == p_].sum() / dl.sum())
                                    for p_ in np.unique(all_frames[:, 2])},
               I_club_static_nats=float(np.mean(Ic)), I_mix_static_nats_B256=float(np.mean(Im)), kl_to_standard_normal_nats=kln,
               spread=spr, mean_step_over_spread=float(dl.mean() * a.dim ** 0.5 / spr),
               frac_moving_by_phase={PH[p_]: float((dl[all_frames[:, 2] == p_] * a.dim ** 0.5 / spr > a.eps).mean())
                                     for p_ in np.unique(all_frames[:, 2])},
               rel_step_quantiles=[round(float(q), 3) for q in np.quantile(dl * a.dim ** 0.5 / spr, [.1, .25, .5, .75, .9, .99])],
               kl_mean_part_per_dim=[round(float(x), 3) for x in (0.5 * B ** 2).mean(0)])
    # reveal accuracy on the monitor episodes (as in stage 1): reward of the frame right after an end-lift onset
    right = n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ep in EVAL_EPS:
            lo, hi = int(s0[ep]), int(ends[ep])
            ph = PHASE[lo:hi]; c = st["action"][lo:hi]
            lifts = np.flatnonzero((ph == 4) & c.any(1) & np.r_[True, (c[1:] != c[:-1]).any(1)])
            if not len(lifts):
                continue
            b = {kk: v.to(dev) for kk, v in data.gather(np.full(len(lifts), ep), lifts - 1).items()}
            z = Zc[torch.from_numpy(lo + lifts - 1)].to(dev)
            truth = b["reward"][torch.arange(len(lifts)), torch.from_numpy(lifts + 1).to(dev)] > 0.5
            _, _, _, rl = losses(b, net.u(code(z)[0]))
            right += int(((rl[:, 1] > 0) == truth).sum()); n += len(lifts)
    out["reveal_acc"] = right / n
    # the memory test: ball at the eval-v2 context end (last swap frame), 5-fold 15-NN (scripts/b_probe_eval_v2.py)
    from sklearn.model_selection import cross_val_score
    with torch.no_grad():
        Xv = code(ZV.to(dev))[0].float().cpu().numpy()
    for lo_, hi_ in ((0, 4), (5, 10)):
        m_ = (NV >= lo_) & (NV <= hi_)
        out[f"evalv2_ctx_end_{lo_}-{hi_}"] = float(cross_val_score(KNeighborsClassifier(15), Xv[m_], YV[m_], cv=5).mean())
    net.train()
    return out, dl


final_state = copy.deepcopy(net.state_dict())
net.load_state_dict(init_state, strict=False); d_init, dl_init = diag()
net.load_state_dict(final_state); d_final, dl_final = diag()
res = dict(name=a.name, init=a.init, penalty=a.penalty, cost=a.cost, shape=a.shape, eps=a.eps, noise=a.noise, sigma=a.sigma, beta=a.beta, coef_reward=a.coef_reward, watch=WATCH, lr=a.lr, stage_steps=a.stage_steps, ratio=a.ratio, lam0=lam0,
           lam_star=lam_star, k_star=k_star, first_flag_stage=stop_k, threshold=thr, start_eval=start, final_eval=final,
           diag_init=d_init, diag_final=d_final)
json.dump(res, open(run / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)

# ---- figure: step length per frame, 4 monitor episodes, start net vs result
from figure_style import HIGHLIGHT, INTERESTING, OBVIOUS, RIVAL, apply  # noqa: E402

apply()
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

col = {0: OBVIOUS[2], 1: INTERESTING[1], 2: OBVIOUS[2], 3: HIGHLIGHT, 4: RIVAL, 5: OBVIOUS[2], 6: OBVIOUS[2]}
show = EVAL_EPS[:4]
fig, axs = plt.subplots(2, 4, figsize=(16, 5.6), sharey="row")
for r_, (title, dl) in enumerate([("start: stage-1 b*", dl_init), (f"after the ramp (λ* = {lam_star:.3g})", dl_final)]):
    for c_, ep in enumerate(show):
        m = all_frames[:, 1] == ep
        ax = axs[r_, c_]
        ax.bar(all_frames[m, 4] + 1, dl[m], color=[col[p_] for p_ in all_frames[m, 2]], width=0.9)
        ax.set_title(f"{title}, episode {ep}", fontsize=9)
        ax.set_xlabel("arriving frame t+1"); ax.set_ylabel("|b_{t+1} − b_t| / √8" if c_ == 0 else "")
fig.legend(handles=[Patch(color=HIGHLIGHT, label="swap"), Patch(color=RIVAL, label="end lift"),
                    Patch(color=INTERESTING[1], label="start lift"), Patch(color=OBVIOUS[2], label="other (still or lowering)")],
           loc="lower center", ncol=4, frameon=False)
fig.suptitle("Step length of the bottleneck memory per frame (mean of the posterior), coloured by the phase of the arriving frame",
             fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
out = ROOT / "figures/ball_bottleneck"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / f"{a.name}_profile.png", dpi=150); plt.close(fig)
print("done", flush=True)

"""The carried-b recipe on the CoM bar (OGBar v4, frameskip 5), stages 1 and 1.5 (docs/CARRIED_B.md; user 2026-11-21).

Port of scripts/ball_bottleneck_smtdec_sg.py (stage 1) + scripts/ball_bottleneck_upd_sg.py --penalty mog (min I(h; b)):
  b_t ~ q(b | z_t) = N(mu(h(z_t)), sigma(h(z_t))^2), d = 8, z_t = the frozen SMT teacher memory (P_z->future + reward,
  logdir/smt_sd3/<smt>, cached in data/cache/ogbar_v4_k5_sd3_64px.zarr as smt_z/<smt>); u(b) -> 512 replaces z_t in the
  FROZEN SMT future decoder + reward head.
  stage 1  (--stage1-steps, lr 1e-3, batch 48): loss = latent MSE + reward BCE + beta * KL (beta ramped over 30 %).
  min I    (lr 3e-4 constant, batch 48): loss = MSE + coef_reward * BCE + beta * KL + lambda * I_hat(h; b), I_hat = rate
           against a learned 16-component mixture marginal (fitted every step); lambda = 0 for 4 x 250 steps (noise
           floor of the watched held-out losses), then doubled every --stage-steps; stop at the first stage where a watched
           loss exceeds mean + max(3 spread, 2 %) twice in a row; keep the stage before, train --continue-steps more.
Training episodes 0-4,499; held-out 4,500-4,999 (the recall eval's episodes). Reward = `success` (bar seated).
Diagnostics (privileged, evaluation only): CoM offset c from mu by 15-NN regression (5-fold by episode, held-out
episodes), R^2, at steps before any probe hold has ended, after 1, after >= 2; time-bin read-out.
Writes outputs/com_bottleneck/<name>/: net.pt (h, u), stage1.pt, stages.jsonl, metrics.json.
"""
import os as _os
OGV = _os.environ.get("OGBAR_VER", "v4")   # OGBar store version: v4, or v5 = two-tone bar (2026-12-02)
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
from ogbar.tilt import probe_events  # noqa: E402
from world_model.models.smt_sd3.data import EpisodeAnchors  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--smt", default="ogv4k5_smt_reward_unif0p1_s0")
p.add_argument("--cache", default=f"data/cache/ogbar_{OGV}_k5_sd3_64px.zarr")
p.add_argument("--name", default="og_b8_infomog")
p.add_argument("--dim", type=int, default=8)
p.add_argument("--beta", type=float, default=0.001)
p.add_argument("--stage1-steps", type=int, default=8000)
p.add_argument("--batch", type=int, default=48)
p.add_argument("--coef-reward", type=float, default=10.0)
p.add_argument("--watch", default="mse,bce")
p.add_argument("--stage-steps", type=int, default=1000)
p.add_argument("--max-stages", type=int, default=20)
p.add_argument("--continue-steps", type=int, default=3000)
p.add_argument("--tol", type=float, default=0.02)
p.add_argument("--abs-floor", default="", help="'w=v,..': a watched loss is flagged only above max(threshold, v) "
               "(2026-11-26: OGBar reward BCE sits at ~1e-4, so its 3-sd threshold tripped the ramp on noise)")
p.add_argument("--no-ramp", action="store_true", help="control: stage 1 + the reward x10 fine-tune, no I term")
p.add_argument("--train-episodes", default="0:4500", help="'a:b' episodes the bottleneck trains on (where the SMT z "
               "is meaningful, e.g. 0:400 for a 400-episode SMT)")
p.add_argument("--penalty", choices=["mog", "mix"], default="mog", help="I_hat(h; b): mog = rate against a learned "
               "16-Gaussian marginal; mix = minibatch aggregate posterior (the batch's other q(b|z_j) stand in for the "
               "marginal, beta-TCVAE style; the shell-game 'batch mixture' version, docs/CARRIED_B.md)")
p.add_argument("--monitor-episodes", default="4500:5000", help="'a:b' episodes of the 2,048 fixed monitor anchors the "
               "lambda ramp watches (2026-11-25: training episodes for the fit-first runs)")
p.add_argument("--xt-cond", choices=["none", "full", "pool4"], default="none", help="2026-12-03 (user): also feed the "
               "current frame x_t to the frozen decoder, z_in = u(b) + g(x_t) (g zero-init), so b need not carry the pose the "
               "WM sees anyway; full = the whole 16x8x8 SD3 latent, pool4 = 4x4 average-pooled per channel. x_t only.")
p.add_argument("--xt-ctx", type=int, default=1, help="2026-12-04 (user): --xt-cond / CLUB features cover the last "
               "C k5 frames x_{t-C+1} .. x_t (clamped at frame 0), concatenated; C = 2 spans the WM's 8-raw-frame context")
p.add_argument("--club-lam", type=float, default=0.0, help="2026-12-03 (user): penalise I(b_t; x_t) instead of / besides "
               "I(h; b): fixed weight on CLUB (Cheng et al. 2020) with a Gaussian r(b | x_t) on the --xt-cond features (pool4 "
               "if --xt-cond none), trained by max likelihood on detached b. Use with --no-ramp for 'no min I(Z;H)'.")
p.add_argument("--stop-on", choices=["loss", "value"], default="loss", help="2026-12-03 (user): 'value' = the min I ramp "
               "stops when b's VALUE drops: vmse / vbce = decoder loss with a shuffled b (another monitor anchor's) minus with "
               "its own b, flagged below base mean - max(3 sd, --value-tol x mean); 'loss' = the old rule on mse / bce")
p.add_argument("--value-tol", type=float, default=0.10)
p.add_argument("--reward-key", default="reward", help="cache array the frozen decoder's reward head reads (2026-12-04: "
               "tilt_fut8 = signed bar tilt / 30 deg at step s+7, for a teacher fine-tuned with --reward-loss mse)")
p.add_argument("--reward-loss", choices=["bce", "mse"], default="bce", help="loss of the reward read-out; must match the "
               "teacher's (mse for tilt_fut8). The 'bce' fields of the logs then hold this loss")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()
dev = torch.device(a.device)
torch.manual_seed(0)
run = ROOT / "outputs/com_bottleneck" / a.name; run.mkdir(parents=True, exist_ok=True)
log = open(run / "stages.jsonl", "w")

smt, _ = smt_from_checkpoint(ROOT / f"logdir/smt_sd3/{a.smt}/final.pt")
smt = smt.to(dev).eval().requires_grad_(False)
data = EpisodeAnchors(ROOT / a.cache, 0, reward_key=a.reward_key)
cz = zarr.open_group(ROOT / a.cache, mode="r")
Zc = torch.from_numpy(cz[f"smt_z/{a.smt}"][:])
s0 = data.starts; L_all = data.lengths


C_LAT = int(smt.cfg["latent_channels"]); HW = int(round(smt.cfg["latent_hw"] ** 0.5))
XT_DIM = C_LAT * (HW * HW if a.xt_cond == "full" else 16) * a.xt_ctx
XT_KIND = a.xt_cond if a.xt_cond != "none" else "pool4"


def xt_feat(x, t):
    """x: standardised flat latents (B, S, C*h*w) -> features of x_t (and --xt-ctx - 1 earlier frames) (B, XT_DIM)."""
    out = []
    for c in range(a.xt_ctx):                                  # x_t, x_{t-1}, ... (clamped at frame 0)
        f = x[torch.arange(len(t), device=x.device), (t - c).clamp(min=0)].float()
        if XT_KIND == "pool4":
            f = F.adaptive_avg_pool2d(f.view(-1, C_LAT, HW, HW), 4).flatten(1)
        out.append(f)
    return torch.cat(out, 1)


class HU(nn.Module):
    def __init__(s, dim):
        super().__init__()
        s.h = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * dim))
        s.u = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))
        if a.xt_cond != "none":                                    # g(x_t) -> the z slot, zero at the start
            s.g = nn.Sequential(nn.LayerNorm(XT_DIM), nn.Linear(XT_DIM, 512), nn.GELU(), nn.Linear(512, 512))
            nn.init.zeros_(s.g[-1].weight); nn.init.zeros_(s.g[-1].bias)

    def enc(s, z):
        mu, lv = s.h(z.float()).chunk(2, -1)
        return mu, lv.clamp(-8, 4)


class MoG(nn.Module):
    def __init__(s, k, d):
        super().__init__()
        s.logit = nn.Parameter(torch.zeros(k)); s.m = nn.Parameter(torch.randn(k, d)); s.ls = nn.Parameter(torch.zeros(k, d))

    def logp(s, b):
        b = b.float()[:, None]
        comp = -0.5 * (((b - s.m) / s.ls.exp()).pow(2) + 2 * s.ls + np.log(2 * np.pi)).sum(-1)
        return torch.logsumexp(comp + torch.log_softmax(s.logit, 0), 1)


net = HU(a.dim).to(dev)
prior = MoG(16, a.dim).to(dev)


class CondGauss(nn.Module):
    """r(b | x_t): diagonal Gaussian, the CLUB variational net."""
    def __init__(s, din, d):
        super().__init__()
        s.f = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2 * d))

    def forward(s, x):
        m, lv = s.f(x.float()).chunk(2, -1)
        return m, lv.clamp(-10, 6)


rnet = CondGauss(XT_DIM, a.dim).to(dev) if a.club_lam > 0 else None
ropt = torch.optim.AdamW(rnet.parameters(), lr=1e-3, weight_decay=0.01) if rnet is not None else None


def club(bb, xf):
    """-> (CLUB upper bound on I(b; x_t) in nats, with r frozen; r's NLL on detached b)."""
    m, lv = rnet(xf)
    nll = 0.5 * (((bb.detach().float() - m).pow(2) / lv.exp()) + lv).sum(-1).mean()
    m, iv = m.detach(), (-lv).exp().detach()
    pos = -0.5 * ((bb.float() - m).pow(2) * iv).sum(-1)                                  # log r(b_i | x_i) + const
    neg = -0.5 * ((bb.float()[:, None] - m[None]).pow(2) * iv[None]).sum(-1).mean(1)      # mean_j log r(b_i | x_j)
    return (pos - neg).mean(), nll


def losses(b, zz):
    x = smt.norm_latent(b["latents"]); act = smt.norm_action(b["action"])
    t, L = b["t"], b["length"]
    if a.xt_cond != "none":
        zz = zz + net.g(xt_feat(x, t)).to(zz.dtype)
    pred, valid, r_logit = smt.decode(zz, x, act, t, L, True)
    fi = (t[:, None] + torch.arange(smt.H, device=dev)[None] + 1).clamp(max=x.shape[1] - 1)          # reward: x_{t+j+1}
    ti = smt.future_index(t, x.shape[1])[0]                     # latent targets (B, H*K); = fi when dec_chunk K = 1
    tgt = torch.gather(x, 1, ti[..., None].expand(-1, -1, x.shape[-1]))
    vf = valid.float(); n = vf.sum(1).clamp(min=1)
    mse = (((pred.float() - tgt.float()).pow(2).mean(-1) * vf).sum(1) / n).mean()
    vr = ((t[:, None] + torch.arange(smt.H, device=dev)[None] + 1) < L[:, None]).float(); nr = vr.sum(1).clamp(min=1)
    r_t = torch.gather(b["reward"].float(), 1, fi)
    if a.reward_loss == "mse":
        rl = (r_logit.float() - r_t).pow(2)
    else:
        rl = F.binary_cross_entropy_with_logits(r_logit.float(), r_t, reduction="none")
    bce = ((rl * vr).sum(1) / nr).mean()
    return mse, bce


def rate(mu, lv, bb):
    """I_hat(h; b) on a batch (nats): --penalty mog (learned-mixture rate) or mix (minibatch aggregate posterior)."""
    if a.penalty == "mix":
        Lq = -0.5 * (((bb.float()[:, None] - mu.float()[None]).pow(2) / lv.float().exp()[None]) + lv.float()[None]
                     + np.log(2 * np.pi)).sum(-1)                                                 # log q(b_i | z_j)
        B = Lq.shape[0]; off = ~torch.eye(B, dtype=torch.bool, device=Lq.device)
        lm = torch.logsumexp(Lq.masked_fill(~off, float("-inf")), 1) - np.log(B - 1)
        return (Lq.diagonal() - lm).mean()
    lq = -0.5 * (((bb.float() - mu.float()).pow(2) / lv.float().exp()) + lv.float() + np.log(2 * np.pi)).sum(-1)
    return (lq - prior.logp(bb)).mean()


def batch_of(ep, t):
    b = {k: v.to(dev) for k, v in data.gather(ep, t).items()}
    return b, Zc[torch.from_numpy(s0[ep] + t)].to(dev)


tr_eps = np.arange(*(int(v) for v in a.train_episodes.split(":"))); ho = np.arange(4500, 5000)
mon = np.arange(*(int(v) for v in a.monitor_episodes.split(":")))
cum = np.r_[0, np.cumsum(L_all[tr_eps] - 1)]
cum_h = np.r_[0, np.cumsum(L_all[mon] - 1)]
kk_ = np.random.default_rng(1).choice(cum_h[-1], 2048, replace=False)
eh = np.searchsorted(cum_h, kk_, side="right") - 1
HO_EP, HO_T = mon[eh], kk_ - cum_h[eh]
rs = np.random.default_rng(0)
t0 = time.time(); gstep = 0


def record(**kw):
    kw.update(step=gstep, s=round(time.time() - t0)); log.write(json.dumps(kw) + "\n"); log.flush(); print(json.dumps(kw), flush=True)


def evaluate():
    net.eval(); acc = np.zeros(5); n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(HO_EP), 64):
            b, z = batch_of(HO_EP[i:i + 64], HO_T[i:i + 64])
            mu, lv = net.enc(z)
            mse, bce = losses(b, net.u(mu))
            mse_s, bce_s = losses(b, net.u(mu.roll(1, 0)))          # b of another anchor, same frames / x_t
            m = len(z); acc += m * np.array([float(mse), float(bce), float(rate(mu, lv, mu + torch.randn_like(mu) * (0.5 * lv).exp())),
                                             float(mse_s - mse), float(bce_s - bce)]); n += m
    net.train()
    return dict(zip(["mse", "bce", "I_mog", "vmse", "vbce"], (acc / n).tolist()))


def train(steps, opt, lam, beta_fn, coef_r, fit_prior):
    global gstep
    for k in range(steps):
        kk = rs.integers(0, cum[-1], a.batch); e = np.searchsorted(cum, kk, side="right") - 1
        b, z = batch_of(tr_eps[e], kk - cum[e])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, lv = net.enc(z)
            bb = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            mse, bce = losses(b, net.u(bb))
        kl = 0.5 * (mu.float().pow(2) + lv.float().exp() - 1 - lv.float()).sum(1).mean()
        loss = mse + coef_r * bce + beta_fn(k) * kl
        if lam > 0:
            loss = loss + lam * rate(mu, lv, bb)
        if fit_prior:
            loss = loss - prior.logp(bb.detach()).mean()
        if rnet is not None:
            cl, rnll = club(bb, xt_feat(smt.norm_latent(b["latents"]), b["t"]))
            loss = loss + a.club_lam * cl
            ropt.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True); loss.backward() if rnet is None else (loss + rnll).backward()
        if rnet is not None:
            nn.utils.clip_grad_norm_(rnet.parameters(), 1.0); ropt.step()
        nn.utils.clip_grad_norm_(list(net.parameters()) + list(prior.parameters()), 1.0); opt.step(); gstep += 1
        if gstep % 500 == 0:
            record(stage="train", mse=float(mse), bce=float(bce), kl=float(kl), lam=lam,
                   **({} if rnet is None else dict(club=float(cl), r_nll=float(rnll))))


# ---- stage 1: the KL bottleneck through the frozen SMT decoder
opt1 = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
train(a.stage1_steps, opt1, 0.0, lambda k: a.beta * min(1.0, k / (0.3 * a.stage1_steps)), 1.0, False)
torch.save(net.state_dict(), run / "stage1.pt")
record(stage="stage1_done", **evaluate())

# ---- min I(h; b): ramp
opt = torch.optim.AdamW(list(net.parameters()) + list(prior.parameters()), lr=3e-4, weight_decay=0.01)
const = lambda k: a.beta  # noqa: E731
train(1000, opt, 0.0, const, a.coef_reward, True)                     # fit the marginal, adapt to reward x10
base = []
for q in range(4):
    train(a.stage_steps // 4, opt, 0.0, const, a.coef_reward, True); base.append(evaluate()); record(stage="base", **base[-1])
WATCH = a.watch.split(",") if a.stop_on == "loss" else ["vmse", "vbce"]
mu_ = {w: float(np.mean([r[w] for r in base])) for w in WATCH}
sd_ = {w: float(np.std([r[w] for r in base], ddof=1)) for w in WATCH}
if a.stop_on == "loss":
    thr = {w: mu_[w] + max(3 * sd_[w], a.tol * mu_[w]) for w in WATCH}
    for kv in filter(None, a.abs_floor.split(",")):
        w, v = kv.split("="); thr[w] = max(thr[w], float(v))
    is_over = lambda w, v: v > thr[w]  # noqa: E731
else:                                   # b's value must not drop
    thr = {w: mu_[w] - max(3 * sd_[w], a.value_tol * abs(mu_[w])) for w in WATCH}
    is_over = lambda w, v: v < thr[w]  # noqa: E731
lam0 = 0.01 * (base[-1]["mse"] + a.coef_reward * base[-1]["bce"]) / max(base[-1]["I_mog"], 1e-3)
record(stage="floor", lam0=lam0, threshold=thr)
lam_star = 0.0; stop_k = None
if not a.no_ramp:
    saved = {-1: (copy.deepcopy(net.state_dict()), copy.deepcopy(prior.state_dict()), copy.deepcopy(opt.state_dict()), 0.0)}
    flags = []
    for k in range(a.max_stages):
        lam = lam0 * 2 ** k
        train(a.stage_steps, opt, lam, const, a.coef_reward, True); r = evaluate()
        over = [w for w in WATCH if is_over(w, r[w])]
        flags.append(bool(over)); record(stage=k, lam=lam, over=over, **r)
        saved[k] = (copy.deepcopy(net.state_dict()), copy.deepcopy(prior.state_dict()), copy.deepcopy(opt.state_dict()), lam)
        if len(flags) >= 2 and flags[-1] and flags[-2]:
            stop_k = k - 1; break
    k_star = (stop_k - 1) if stop_k is not None else a.max_stages - 1
    sd, pd_, od, lam_star = saved[k_star]
    net.load_state_dict(sd); prior.load_state_dict(pd_); opt.load_state_dict(od)
    record(stage="stop", first_flag=stop_k, k_star=k_star, lam_star=lam_star)
train(a.continue_steps, opt, lam_star, const, a.coef_reward, True)
final = evaluate(); record(stage="final", lam=lam_star, **final)
torch.save(net.state_dict(), run / "net.pt")

# ---- diagnostics (c, probe timing: evaluation only)
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

from ogbar.tilt import HALF_LENGTH, project, quat_axis_x  # noqa: E402

st = zarr.open_group(ROOT / f"data/ogbar_{OGV}_train.zarr", mode="r")
raw_starts = np.r_[0, st["episode_ends"][:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
com = st["com_offset"]
RI = cz["raw_index"][:]


def diag_rows(eps):
    rows, cs, eps_, nev, tt = [], [], [], [], []
    for e in eps:
        he = sorted(p_["hold_end"] for p_ in probe_events(st, e, raw_starts, SN, GN))
        c = float(com[raw_starts[e]])
        for j in range(L_all[e]):
            rows.append(s0[e] + j); cs.append(c); eps_.append(e); tt.append(j)
            nev.append(int(np.searchsorted(he, 5 * j, side="right")))
    rows, cs, eps_, nev, tt = map(np.array, (rows, cs, eps_, nev, tt))
    bp = st["bar_pos"].get_orthogonal_selection((RI[rows],)).astype(np.float64)
    ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((RI[rows],)).astype(np.float64))
    sgn = np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1.0, -1.0)
    return rows, cs, eps_, nev, tt, sgn


DIAG_SETS = {"heldout": diag_rows(ho),
             "train": diag_rows(np.random.default_rng(2).choice(tr_eps, min(300, len(tr_eps)), replace=False))}


def diag(state):
    return {k: diag_set(state, *v) for k, v in DIAG_SETS.items()}


def diag_set(state, rows, cs, eps_, nev, tt, sgn):
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        M = torch.cat([net.enc(Zc[torch.from_numpy(rows[i:i + 65536])].to(dev))[0].float().cpu()
                       for i in range(0, len(rows), 65536)]).numpy()
    pred = np.zeros(len(rows)); tb = np.minimum(tt // 20, 9); ptb = np.zeros(len(rows))
    for tr, te in GroupKFold(5).split(M, cs, eps_):
        sub = tr[::4]
        pred[te] = KNeighborsRegressor(15).fit(M[sub], cs[sub]).predict(M[te])
        ptb[te] = KNeighborsRegressor(15).fit(M[sub], tb[sub]).predict(M[te])
    out = {}
    for tname, y in (("c_view", cs * sgn), ("abs_c", np.abs(cs))):              # camera-trackable targets
        pv = np.zeros(len(rows))
        for tr, te in GroupKFold(5).split(M, y, eps_):
            pv[te] = KNeighborsRegressor(15).fit(M[tr[::4]], y[tr[::4]]).predict(M[te])
        for name, m in [("all", np.ones(len(rows), bool)), ("before_any_probe", nev == 0), ("after_2plus_probes", nev >= 2)]:
            out[f"{tname}_r2_{name}"] = float(1 - ((pv[m] - y[m]) ** 2).mean() / y[m].var())
    for name, m in [("all", np.ones(len(rows), bool)), ("before_any_probe", nev == 0), ("after_1_probe", nev == 1),
                    ("after_2plus_probes", nev >= 2)]:
        out[f"c_r2_{name}"] = float(1 - ((pred[m] - cs[m]) ** 2).mean() / cs[m].var())
        out[f"c_mae_cm_{name}"] = float(np.abs(pred[m] - cs[m]).mean() * 100)
        out[f"n_{name}"] = int(m.sum())
    out["time_bin_r2"] = float(1 - ((ptb - tb) ** 2).mean() / tb.var())
    net.train()
    return out


res = dict(name=a.name, smt=a.smt, train_episodes=a.train_episodes, beta=a.beta, coef_reward=a.coef_reward, watch=WATCH, lam0=lam0, lam_star=lam_star,
           first_flag_stage=stop_k, threshold=thr, final_eval=final,
           diag_stage1=diag(torch.load(run / "stage1.pt")), diag_final=diag(torch.load(run / "net.pt")),
           z_ref=None)
json.dump(res, open(run / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)

"""RMBench observe_and_pickup memory: R0 training, label-free calibration, KL anneal (docs/RMBENCH_OBSERVE_METHOD.md §3–4).

    pixi run python scripts/rmb_mem.py train --name r0_s0 --steps 20000                       # R0 (deterministic)
    pixi run python scripts/rmb_mem.py calib --name r0_s0                                       # -> calib.json in run dir
    pixi run python scripts/rmb_mem.py train --name kl_s0 --init-from r0_s0 --anneal            # KL anneal, stage ckpts

Data: data/rmbench/op_dino (scripts/cache_dino_rmbench.py): all 50 demos, 4 cameras, actions, proprio. Every batch =
16 whole episodes padded to the longest in the batch (masked); the teacher gives m_t at every frame; both heads read
4 anchors t per episode and predict to the episode end. Runs in outputs/rmb_mem/<name>/.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rmbench_mem.model import CHUNK, D_ACT, N_CAM, MemoryModel  # noqa: E402
from world_model.models.smt_prelim.blocks import uniformity_loss  # noqa: E402

CAMS = ["cam_head", "cam_third_view", "cam_left_wrist", "cam_right_wrist"]
OUT = ROOT / "outputs/rmb_mem"


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "calib"])
    p.add_argument("--name", required=True)
    p.add_argument("--cache", default=str(ROOT / "data/rmbench/op_dino"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--eps-per-batch", type=int, default=4)
    p.add_argument("--anchors", type=int, default=8, help="anchors t per episode per step")
    p.add_argument("--n-patch-steps", type=int, default=16, help="future steps per anchor scored on patches")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--coef-unif", type=float, default=0.1)
    p.add_argument("--validate-every", type=int, default=1000)
    p.add_argument("--init-from", default=None, help="run name whose final.pt initialises the model")
    p.add_argument("--anneal", action="store_true", help="KL anneal (needs calib.json of --init-from)")
    p.add_argument("--warm", type=int, default=5000)
    p.add_argument("--settle", type=int, default=1000)
    p.add_argument("--stage-steps", type=int, default=1500)
    p.add_argument("--n-stages", type=int, default=16)
    p.add_argument("--lam-factor", type=float, default=2.0)
    p.add_argument("--max-steps-debug", type=int, default=0)
    p.add_argument("--d", type=int, default=128, help="teacher width")
    p.add_argument("--depth", type=int, default=2, help="teacher depth")
    p.add_argument("--d-mem", type=int, default=128)
    p.add_argument("--d-dec", type=int, default=64, help="both heads' width")
    p.add_argument("--depth-dec", type=int, default=2)
    p.add_argument("--no-val", action="store_true", help="debug: skip validation")
    p.add_argument("--t-max", type=int, default=160, help="teacher positions; must be >= the longest episode")
    p.add_argument("--xmi-coef", type=float, default=0.0,
                   help="gamma: extra loss lam * gamma * I(Z; X_table), X_table = head-camera table view (0 = off)")
    p.add_argument("--xmi-c", type=float, default=0.1, help="kernel width as a fraction of the median sq. distance")
    p.add_argument("--xmi-bank", type=int, default=8192, help="frames kept in the memory bank (detached, FIFO)")
    p.add_argument("--xmi-queries", type=int, default=256, help="query frames per step")
    p.add_argument("--xmi-mode", choices=["frame", "layout"], default="frame",
                   help="frame: X = the frame's own table view, compared with any other-episode frame; layout: X = the "
                        "episode's table layout (frame-0 table view), compared only with OTHER episodes at the same "
                        "time step (|dt| <= --xmi-win), so timing / arm state cancel and only the layout is attacked")
    p.add_argument("--xmi-win", type=int, default=2)
    return p.parse_args()


class LazyPatch:
    """Standardised bf16 patches read from the fp16 memmaps on demand (same values as the in-RAM copy); for the
    processes that only need the teacher over each episode once, so the 200-demo cache (~27 GB) is not held twice."""
    def __init__(self, raw, pm, ps):
        self.raw, self.pm, self.ps = raw, pm, ps

    def __len__(self):
        return len(self.raw[0])

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.cpu().numpy()
        x = torch.stack([torch.from_numpy(np.asarray(r[idx])).float() for r in self.raw], -3)
        return ((x - self.pm) / self.ps).to(torch.bfloat16)


class Data:
    def __init__(self, cache, device, lazy=False, stats=None):
        """stats: a checkpoint's D.stats() -> standardise with the training data's statistics (scoring a model on
        another cache) instead of this cache's own."""
        c = Path(cache)
        st = {k: (v.cpu().float() if torch.is_tensor(v) else torch.tensor(v)) for k, v in (stats or {}).items()}
        self.ends = np.load(c / "episode_ends.npy")
        self.starts = np.r_[0, self.ends[:-1]]
        self.len = (self.ends - self.starts).astype(np.int64)
        self.E, self.dev = len(self.len), device
        raw = [np.load(c / f"{k}_patch.npy", mmap_mode="r") for k in CAMS]
        sub = np.random.default_rng(0).choice(len(raw[0]), 1024, replace=False)
        sub.sort()
        self.p_mu = torch.tensor(np.stack([r[sub].astype(np.float32).reshape(-1, 384).mean(0) for r in raw]))
        self.p_sd = torch.tensor(np.stack([r[sub].astype(np.float32).reshape(-1, 384).std(0) for r in raw])) + 1e-4
        if stats:
            self.p_mu, self.p_sd = st["p_mu"], st["p_sd"]
        pm, ps = self.p_mu[:, None], self.p_sd[:, None]
        if lazy:                                                              # DMT / probes: read from disk
            self.patch = LazyPatch(raw, pm, ps)
        else:
            self.patch = torch.empty((len(raw[0]), N_CAM, 256, 384), dtype=torch.bfloat16)   # CPU (GPU is shared)
            for s in range(0, len(raw[0]), 512):                              # standardised once, stored bf16
                x = torch.stack([torch.from_numpy(np.asarray(r[s:s + 512])).float() for r in raw], 1)
                self.patch[s:s + 512] = ((x - pm) / ps).to(torch.bfloat16)
            self.patch = self.patch.pin_memory()
        pooled = []
        for s in range(0, len(self.patch), 512):
            x = self.patch[s:s + 512].float().reshape(-1, N_CAM, 16, 16, 384).permute(0, 1, 4, 2, 3)
            pooled.append(F.avg_pool2d(x.flatten(0, 1), 2).reshape(-1, N_CAM, 384, 64).permute(0, 1, 3, 2))
        pooled = torch.cat(pooled)
        self.pp_mu = pooled.mean((0, 2), keepdim=True)
        self.pp_sd = pooled.std((0, 2), keepdim=True) + 1e-4
        if stats:
            self.pp_mu, self.pp_sd = st["pp_mu"], st["pp_sd"]
        self.pooled = ((pooled - self.pp_mu) / self.pp_sd).to(torch.bfloat16).reshape(-1, N_CAM * 64, 384)   # CPU
        act, q = np.load(c / "action.npy"), np.load(c / "qpos.npy")
        self.a_mu, self.a_sd = act.mean(0), np.maximum(act.std(0), 0.05)
        if stats:
            self.a_mu, self.a_sd = st["a_mu"].numpy(), st["a_sd"].numpy()
        self.act = torch.tensor((act - self.a_mu) / self.a_sd, device=device)
        self.q = torch.tensor((q - self.a_mu) / self.a_sd, device=device)
        sd3 = torch.tensor(np.load(c / "head_sd3_64.npy").astype(np.float32))           # (N, 16, 8, 8)
        sd3 = F.avg_pool2d(sd3, 2).reshape(len(sd3), -1)                                   # (N, 256)
        self.s_mu, self.s_sd = sd3.mean(0), sd3.std(0) + 1e-4
        if stats:
            self.s_mu, self.s_sd = st["s_mu"], st["s_sd"]
        self.sd3 = ((sd3 - self.s_mu) / self.s_sd).to(device)                               # decoder frame input
        self.t_move = np.array([int(np.argmax(np.abs(act[s:e] - act[s]).max(1) > 1e-4))
                                for s, e in zip(self.starts, self.ends)])

    def stats(self):
        return dict(p_mu=self.p_mu, p_sd=self.p_sd, pp_mu=self.pp_mu.cpu(), pp_sd=self.pp_sd.cpu(),
                    a_mu=torch.tensor(self.a_mu), a_sd=torch.tensor(self.a_sd), s_mu=self.s_mu, s_sd=self.s_sd)

    def episodes(self, eps):
        """-> patches (B,T,4,256,384) std bf16, prop (B,T,14), act (B,T,14), length (B,), rows (B,T) global rows."""
        eps = np.asarray(eps)
        L = self.len[eps]
        T = int(L.max())
        rows = self.starts[eps][:, None] + np.minimum(np.arange(T)[None], L[:, None] - 1)
        patches = torch.zeros((len(eps), T, N_CAM, 256, 384), dtype=torch.bfloat16, device=self.dev)
        for j, e in enumerate(eps):                       # episodes are contiguous rows: slice copies, padding = 0
            patches[j, :L[j]] = self.patch[self.starts[e]:self.ends[e]].to(self.dev, non_blocking=True)
        rows = torch.tensor(rows, device=self.dev)
        return patches, self.q[rows], self.act[rows], torch.tensor(L, device=self.dev), rows


def table_feats(D, dim=512):
    """X_table: the head camera's table view = bottom half (rows 4-7 of the 8x8 grid) of the 2x2-pooled, standardised
    DINO patches (shelf and wall are in the top half), 32 x 384 numbers, fixed random projection to `dim`."""
    head = D.pooled[:, :64].float().reshape(-1, 8, 8, 384)[:, 4:].reshape(len(D.pooled), -1)       # (N, 12288)
    P = torch.randn(head.shape[1], dim, generator=torch.Generator().manual_seed(0)) / math.sqrt(dim)
    return torch.cat([head[s:s + 4096] @ P for s in range(0, len(head), 4096)])


class XBank:
    """Monte Carlo estimate of I(Z; X) with a bank of past frames (no learned prior, so nothing can fingerprint):
        I(Z;X) ~ mean_i [ log sum_j w_ij q_j(z_i) - log mean_j q_j(z_i) ],  w_ij = softmax_j(-|x_i - x_j|^2 / tau),
    j over the current batch (with gradient) + the bank (detached), never frame i's own episode; z_i ~ q_i.
    = I(Z;H) - I(Z;H | X) estimated with the same mixture. Bounded by log(#components)."""
    def __init__(self, x_all, size, c, d, dev, t_all=None, win=None, tau_from=None, lay=None):
        """t_all/win: also exclude components more than `win` frames apart in time (layout mode).
        tau_from: features whose pairwise distances set tau (layout mode: one row per episode)."""
        self.x_all, self.size, self.dev = x_all.to(dev), size, dev
        self.t_all = t_all.to(dev) if t_all is not None else None
        self.win = win
        g = torch.Generator().manual_seed(1)
        src = tau_from if tau_from is not None else x_all[torch.randperm(len(x_all), generator=g)[:2000]]
        d2 = torch.cdist(src, src) ** 2
        self.tau = float(c * d2[d2 > 0].median())
        self.mu = torch.zeros(0, d, device=dev); self.lv = torch.zeros(0, d, device=dev)
        self.x = torch.zeros(0, x_all.shape[1], device=dev); self.ep = torch.zeros(0, dtype=torch.long, device=dev)
        self.t = torch.zeros(0, dtype=torch.long, device=dev)
        # lay (n_episodes, dim): layout mode. Baseline = the same estimate with the episodes' layouts shuffled, so both
        # sides have the same weight concentration and the small-neighbourhood bias (estimate < 0 when z ignores X)
        # cancels; the query's own layout is never handed to a component.
        self.lay = lay.to(dev) if lay is not None else None
        self.clamp = True

    def estimate(self, mu, lv, rows_v, ep_v, n_q, gen):
        """mu/lv (M, d) valid frames of the batch (grad), rows_v (M,) data rows, ep_v (M,) episode ids."""
        x = self.x_all[rows_v]
        qi = torch.randperm(len(mu), generator=gen, device=mu.device)[:n_q]
        zi = mu[qi] + (0.5 * lv[qi]).exp() * torch.randn(len(qi), mu.shape[1], device=mu.device, generator=gen)
        Mu, Lv = torch.cat([mu, self.mu]), torch.cat([lv, self.lv])
        X, E = torch.cat([x, self.x]), torch.cat([ep_v, self.ep])
        iv = (-Lv).exp()
        quad = (zi ** 2) @ iv.T - 2 * zi @ (Mu * iv).T + ((Mu ** 2) * iv).sum(-1)[None]
        L = -0.5 * (quad + Lv.sum(-1)[None])                                  # log q_j(z_i) up to a constant
        mask = ep_v[qi][:, None] == E[None]
        if self.t_all is not None:
            T = torch.cat([self.t_all[rows_v], self.t])
            mask = mask | ((self.t_all[rows_v][qi][:, None] - T[None]).abs() > self.win)
        L = L.masked_fill(mask, -float("inf"))
        logw = (-(torch.cdist(x[qi], X) ** 2) / self.tau).masked_fill(mask, -float("inf"))
        logw = logw - torch.logsumexp(logw, 1, keepdim=True)
        if self.lay is not None:                                              # layout mode: permuted-layout baseline
            Eq = ep_v[qi]
            Dl = torch.cdist(self.lay[Eq], self.lay) ** 2 / self.tau          # (Q, n_episodes) layout distances
            lw = (-Dl.gather(1, E[None].expand(len(qi), -1))).masked_fill(mask, -float("inf"))
            real = torch.logsumexp(L + lw - torch.logsumexp(lw, 1, keepdim=True), 1)
            base = 0.0
            for _ in range(8):                                                # 8 layout shuffles
                perm = torch.randperm(len(self.lay), generator=gen, device=E.device)
                src = perm[E][None].expand(len(qi), -1)
                # a component that drew the query's own layout gets the layout the (masked) own episode would have
                src = torch.where(src == Eq[:, None], perm[Eq][:, None], src)
                lwn = (-Dl.gather(1, src)).masked_fill(mask, -float("inf"))
                base = base + torch.logsumexp(L + lwn - torch.logsumexp(lwn, 1, keepdim=True), 1) / 8
            ok = (~mask).any(1)
            est = (real - base)[ok].mean()
            return est.clamp(min=0.0) if self.clamp else est
        n = (~mask).sum(1).float()
        ok = n > 0                                                            # queries with at least one component
        return (torch.logsumexp(L + logw, 1) - torch.logsumexp(L, 1) + n.log())[ok].mean()

    def push(self, mu, lv, rows_v, ep_v):
        self.mu = torch.cat([mu.detach(), self.mu])[:self.size]; self.lv = torch.cat([lv.detach(), self.lv])[:self.size]
        self.x = torch.cat([self.x_all[rows_v], self.x])[:self.size]; self.ep = torch.cat([ep_v, self.ep])[:self.size]
        if self.t_all is not None:
            self.t = torch.cat([self.t_all[rows_v], self.t])[:self.size]


def head_losses(model, D, mem, rows, length, eps_t, rng, n_patch_steps, fixed_ks=None):
    """mem (B, T, d) memory per frame (already sampled / adapted); eps_t list of (b, t) anchors.
    -> dict of per-anchor losses (A,) : obs (5-stream mean), act, act0 (head 2 at j = 0)."""
    dev = mem.device
    b = torch.tensor([x[0] for x in eps_t], device=dev)
    t = torch.tensor([x[1] for x in eps_t], device=dev)
    A = len(eps_t)
    Lb = length[b]
    m = mem[b, t]
    # head 1
    nv = Lb - 1 - t                                                      # future steps x_{t+1} .. x_{L-1}
    K = int(nv.max())
    kk = torch.arange(K, device=dev)
    fr = (t[:, None] + kk[None]).clamp(max=rows.shape[1] - 1)
    acts = D.act[rows[b[:, None], fr]]                                   # a_{t+k}
    tgt_rows = rows[b[:, None], (fr + 1).clamp(max=rows.shape[1] - 1)]   # x_{t+k+1}
    valid = kk[None] < nv[:, None]
    if fixed_ks is not None:
        ks = fixed_ks
    else:
        S = n_patch_steps
        ks = (torch.rand(A, S, device=dev, generator=rng) * nv[:, None]).long()
        ks[:, 0] = 0
    ks = torch.minimum(ks, (nv - 1)[:, None])
    r0 = rows[b, t]
    patch_pred = model.obs_head(m, D.sd3[r0], acts, nv, ks)
    tgt = D.pooled[torch.gather(tgt_rows, 1, ks).cpu()].to(dev).float()                # (A, S, 256, 384)
    se = ((patch_pred.float() - tgt) ** 2).reshape(A, ks.shape[1], N_CAM, 64, 384).mean((1, 3, 4))   # (A, 4)
    obs = se.mean(1)                                                     # 4 cameras, equal weight
    # head 2
    J = int(Lb.sub(t).max())
    jj = torch.arange(J, device=dev)
    fidx = (t[:, None] + jj[None]).clamp(max=rows.shape[1] - 1)
    ft = D.sd3[rows[b[:, None], fidx]]                                   # pooled head SD3 of x_{t+j}
    nvj = Lb - t
    pred = model.act_head(m, ft, nvj)                                    # (A, J, 8, 14)
    cc = torch.arange(CHUNK, device=dev)
    ai = t[:, None, None] + jj[None, :, None] + cc[None, None]           # a_{t+j+c}
    av = (ai < Lb[:, None, None]) & (jj[None, :, None] < nvj[:, None, None])
    tgt_a = D.act[rows[b[:, None, None], ai.clamp(max=rows.shape[1] - 1)]]
    e = ((pred.float() - tgt_a) ** 2).mean(-1) * av
    act = e.sum((1, 2)) / av.sum((1, 2)).clamp(min=1)
    act0 = e[:, 0].sum(1) / av[:, 0].sum(1).clamp(min=1)
    return dict(obs=obs, act=act, act0=act0, se=se)


def rate_kl(mu, lv):
    return 0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv)                      # per dim


def val_anchors(D):
    out = []
    for e in range(D.E):
        ts = set(range(0, int(D.len[e]) - 1, 4)) | set(range(max(0, D.t_move[e] - 8), D.t_move[e] + 1))
        out += [(e, t, bool(D.t_move[e] - 8 <= t <= D.t_move[e])) for t in sorted(ts)]
    return out


@torch.no_grad()
def validate(model, D, sigma=None, noise_seed=0, mem_override=None):
    """Fixed anchors (every 4th frame + the decision frames t_move-8..t_move of every episode), fixed patch steps.
    sigma: if given, read m = mu + sigma * eps (calibration). mem_override: fn(mu, lv, episode ids) -> m."""
    model.eval()
    anchors = val_anchors(D)
    g = torch.Generator(device=D.dev).manual_seed(1234)
    gn = torch.Generator(device=D.dev).manual_seed(noise_seed)
    res = dict(obs=[], act=[], act0=[], dec=[], kl=[])
    by_ep = {}
    for e, t, dec in anchors:
        by_ep.setdefault(e, []).append((t, dec))
    eps = sorted(by_ep)
    for i in range(0, len(eps), 4):
        chunk = eps[i:i + 4]
        with torch.autocast("cuda", torch.bfloat16):
            patches, prop, act, length, rows = D.episodes(chunk)
            mu, lv = model.memory(patches, prop, act, length)
            if mem_override is not None:
                m = mem_override(mu, lv, chunk)
            elif sigma is not None:
                m = mu + sigma * torch.randn(mu.shape, device=mu.device, generator=gn)
            elif lv is not None:
                m = mu + torch.exp(0.5 * lv) * torch.randn(mu.shape, device=mu.device, generator=gn)
            else:
                m = mu
            m = model.read(m)
            at = [(j, t) for j, e in enumerate(chunk) for t, _ in by_ep[e]]
            dflag = [d for e in chunk for _, d in by_ep[e]]
            for s in range(0, len(at), 32):
                part = at[s:s + 32]
                nv = torch.tensor([int(D.len[chunk[j]]) - 1 - t for j, t in part], device=D.dev)
                ks = (torch.rand(len(part), 16, device=D.dev, generator=g) * nv[:, None]).long()
                ks[:, 0] = 0
                out = head_losses(model, D, m, rows, length, part, None, 16, fixed_ks=ks)
                res["obs"].append(out["obs"].float()); res["act"].append(out["act"].float())
                res["act0"].append(out["act0"].float())
            res["dec"].append(torch.tensor(dflag, device=D.dev))
            if lv is not None:
                valid = torch.arange(mu.shape[1], device=D.dev)[None] < length[:, None]
                res["kl"].append(rate_kl(mu, lv)[valid])
    cat = {k: torch.cat(v) for k, v in res.items() if v}
    dec = cat["dec"].bool()
    out = dict(obs=float(cat["obs"].mean()), act=float(cat["act"].mean()), D=float((cat["obs"] + cat["act"]).mean()),
               D_dec=float(cat["act0"][dec].mean()), obs_dec=float(cat["obs"][dec].mean()))
    if "kl" in cat:
        per_dim = cat["kl"].mean(0)
        out.update(KL=float(per_dim.sum()), active=int((per_dim > 0.01).sum()))
    model.train()
    return out


def save(model, D, path, cfg, extra=None, teacher_only=False):
    sd = model.state_dict()
    if teacher_only:
        sd = {k: v for k, v in sd.items() if k.startswith(("teacher.", "gain", "logvar_head."))}
    torch.save(dict(model=sd, cfg=cfg, stats=D.stats(), extra=extra or {}), path)


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    run = OUT / a.name
    run.mkdir(parents=True, exist_ok=True)
    D = Data(a.cache, a.device)
    cfg = dict(d=a.d, d_mem=a.d_mem, heads=4, depth=a.depth, d_dec=a.d_dec, depth_dec=a.depth_dec, t_max=a.t_max)
    calib = None
    if a.anneal:
        calib = json.load(open(OUT / a.init_from / "calib.json"))
        cfg.update(gauss=True, logvar_init=2 * math.log(calib["sigma0"]), adapter=True)
    model = MemoryModel(**cfg).to(a.device)
    if a.init_from:
        ck = torch.load(OUT / a.init_from / "final.pt", map_location=a.device)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith(("logvar_head.", "adapter.")) for k in missing), missing
    json.dump(dict(vars(a), cfg=cfg, calib=calib), open(run / "config.json", "w"), indent=1)
    dec_params = [p for mod in model.decoder_modules() for p in mod.parameters()]
    noise_params = list(model.logvar_head.parameters()) if model.gauss else []
    ad_params = list(model.adapter.parameters()) if model.adapter is not None else []
    mem_params = list(model.teacher.parameters()) + [model.gain]
    opt = torch.optim.AdamW([dict(params=mem_params), dict(params=dec_params), dict(params=noise_params),
                             dict(params=ad_params)], lr=a.lr, weight_decay=1e-4)
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    nprng = np.random.default_rng(a.seed)
    stage_start = a.warm + a.settle
    total = stage_start + a.n_stages * a.stage_steps if a.anneal else a.steps
    if a.max_steps_debug:
        total = a.max_steps_debug
    log = open(run / "log.jsonl", "a")

    def lam(s):
        if not a.anneal or s < stage_start:
            return 0.0
        return calib["beta0"] * a.lam_factor ** ((s - stage_start) // a.stage_steps)

    def lrs(s):
        if a.anneal:
            dec = a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.warm))) if s < a.warm else 0.0
            return [a.lr, dec, a.lr if s >= stage_start else 0.0, a.lr]
        w = min(1.0, (s + 1) / 1000) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / total)))
        return [a.lr * w] * 4

    def alpha(s):
        if not a.anneal:
            return a.coef_unif
        return a.coef_unif * max(0.0, 1 - s / a.warm)

    xbank = None
    if a.xmi_coef > 0:
        assert a.anneal, "the X term is weighted by the KL multiplier lam"
        tf = table_feats(D)
        if a.xmi_mode == "frame":
            xbank = XBank(tf, a.xmi_bank, a.xmi_c, a.d_mem, a.device)
        else:                                                                 # episode layout, same-time comparisons
            ep_of = torch.tensor(np.repeat(np.arange(D.E), D.len))
            t_all = torch.tensor(np.concatenate([np.arange(n) for n in D.len]))
            lay = tf[torch.tensor(D.starts)]                                  # (E, dim) frame-0 table view
            xbank = XBank(lay[ep_of], a.xmi_bank, a.xmi_c, a.d_mem, a.device, t_all=t_all, win=a.xmi_win,
                          tau_from=lay, lay=lay)
        gq = torch.Generator(device=a.device).manual_seed(a.seed + 7)
    t0 = time.time()
    for step in range(total):
        if a.anneal and step == a.warm:
            for p in dec_params:
                p.requires_grad_(False)
        for g, lr in zip(opt.param_groups, lrs(step)):
            g["lr"] = lr
        eps = nprng.choice(D.E, a.eps_per_batch, replace=False)
        with torch.autocast("cuda", torch.bfloat16):
            patches, prop, act, length, rows = D.episodes(eps)
            mu, lv = model.memory(patches, prop, act, length)
            m = mu + torch.exp(0.5 * lv) * torch.randn_like(mu) if lv is not None else mu
            m = model.read(m)
            anchors = [(j, int(t)) for j in range(len(eps))
                       for t in nprng.integers(0, D.len[eps[j]] - 1, a.anchors)]
            out = head_losses(model, D, m, rows, length, anchors, rng, a.n_patch_steps)
            loss = out["obs"].mean() + out["act"].mean()
            ar = torch.tensor([x[0] for x in anchors], device=a.device)
            at = torch.tensor([x[1] for x in anchors], device=a.device)
            al = alpha(step)
            unif = uniformity_loss(mu[ar, at]) if al > 0 else torch.zeros((), device=a.device)
            kl = torch.zeros((), device=a.device)
            if lv is not None:
                valid = torch.arange(mu.shape[1], device=a.device)[None] < length[:, None]
                kl = rate_kl(mu, lv)[valid].sum(-1).mean()
            total_loss = loss + al * unif + lam(step) * kl
        xmi = torch.zeros((), device=a.device)
        if xbank is not None:
            valid = torch.arange(mu.shape[1], device=a.device)[None] < length[:, None]
            mu_v, lv_v = mu.float()[valid], lv.float()[valid]
            rows_v = rows[valid]
            ep_v = torch.tensor(eps, device=a.device)[:, None].expand_as(valid)[valid]
            if len(xbank.mu) >= 1024:
                xmi = xbank.estimate(mu_v, lv_v, rows_v, ep_v, a.xmi_queries, gq)
                if lam(step) > 0:
                    total_loss = total_loss + lam(step) * a.xmi_coef * xmi
            xbank.push(mu_v, lv_v, rows_v, ep_v)
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or a.max_steps_debug:
            rec = dict(step=step, loss=float(loss), obs=float(out["obs"].mean()), act=float(out["act"].mean()),
                       unif=float(unif), kl=float(kl), xmi=float(xmi), lam=lam(step), sec=round(time.time() - t0))
            print(json.dumps(rec), flush=True)
        boundary = a.anneal and step + 1 >= stage_start and (step + 1 - stage_start) % a.stage_steps == 0
        if not a.no_val and ((step + 1) % a.validate_every == 0 or step + 1 == total or boundary):
            v = validate(model, D)
            vs = validate(model, D, mem_override=lambda mu, lv, c: mu.roll(1, 0))     # memory of another episode
            v.update(D_shuf=vs["D"], D_dec_shuf=vs["D_dec"], act_shuf=vs["act"], obs_shuf=vs["obs"])
            v.update(step=step + 1, lam=lam(step), val=True, sec=round(time.time() - t0))
            print(json.dumps(v), flush=True)
            log.write(json.dumps(v) + "\n"); log.flush()
            if boundary:
                k = (step + 1 - stage_start) // a.stage_steps - 1
                tag = "m1" if k < 0 else f"{k:02d}"
                save(model, D, run / f"stage_{tag}.pt", cfg, extra=dict(stage=k, lam=lam(step), val=v))
    save(model, D, run / "final.pt", cfg)
    print("done", run)


def calib(a):
    run = OUT / a.name
    D = Data(a.cache, a.device)
    ck = torch.load(run / "final.pt", map_location=a.device)
    model = MemoryModel(**ck["cfg"]).to(a.device)
    model.load_state_dict(ck["model"])
    base = validate(model, D)
    rows = [dict(sigma=0.0, **base)]
    sigma0 = 0.0
    for s in [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]:
        v = [validate(model, D, sigma=s, noise_seed=k) for k in range(2)]
        r = dict(sigma=s, **{k: float(np.mean([x[k] for x in v])) for k in ("obs", "act", "D", "D_dec")})
        rows.append(r)
        ok = r["D"] < 1.01 * base["D"] and r["D_dec"] < 1.01 * base["D_dec"]
        print(json.dumps(dict(r, ok=ok)), flush=True)
        if ok:
            sigma0 = s
        else:
            break
    sigma0 = max(sigma0, 0.05)
    lv = 2 * math.log(sigma0)
    kl = validate(model, D, mem_override=lambda mu, _lv, _c: mu)        # D at the deterministic read
    with torch.no_grad():
        tot, n = 0.0, 0
        for i in range(0, D.E, 8):
            with torch.autocast("cuda", torch.bfloat16):
                patches, prop, act, length, rows_ = D.episodes(list(range(i, min(D.E, i + 8))))
                mu, _ = model.memory(patches, prop, act, length)
            valid = torch.arange(mu.shape[1], device=D.dev)[None] < length[:, None]
            k = rate_kl(mu.float(), torch.full_like(mu.float(), lv))[valid].sum(-1)
            tot, n = tot + float(k.sum()), n + int(valid.sum())
    KL = tot / n
    beta0 = 0.01 * base["D"] / KL
    out = dict(sigma0=sigma0, logvar0=lv, KL_at_sigma0=KL, D=base["D"], D_dec=base["D_dec"], beta0=beta0, sweep=rows,
               det=kl)
    json.dump(out, open(run / "calib.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "sweep"}))


if __name__ == "__main__":
    a = args_()
    train(a) if a.cmd == "train" else calib(a)

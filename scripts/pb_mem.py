"""RMBench press_button memory: R0 (deterministic), calibration, KL anneal in stairs (docs/PRESS_BUTTON.md).

    pixi run python scripts/pb_mem.py train --name pb_r0_s0 --steps 20000 --device cuda:0
    pixi run python scripts/pb_mem.py calib --name pb_r0_s0 --device cuda:0
    pixi run python scripts/pb_mem.py train --name pb_kl_s0 --init-from pb_r0_s0 --anneal --device cuda:0

Objective: max I(M_t; F | O_{t+1:t+K}) - lam * I(M_t; H_t). F = future actions: the causal action decoder reads one
sample m_t and the frames o_t .. o_{t+j}, and predicts a_{t+j} .. a_{t+j+H-1} at every slot j to the episode end
(src/rmbench_mem/pb_model.py). I(M;H) <= KL(q(m|h) || N(0,I)), annealed in stairs. Every batch = 4 whole episodes,
8 anchors t each. Data: data/rmbench/pb50_dino (the 50 released demos, 4 cameras). Runs in outputs/pb_mem/<name>/.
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
from rmbench_mem.pb_model import D_ACT, PBMemory  # noqa: E402
try:
    from world_model.models.smt_prelim.blocks import uniformity_loss  # noqa: E402
except ImportError:                                  # rmbench env (no tensordict): same function, local copy
    def uniformity_loss(z, t=2.0, sample=512):
        z = z / (z.norm(dim=-1, keepdim=True) + torch.finfo(z.dtype).eps)
        z = z.reshape(-1, z.shape[-1]).float()
        index = torch.randperm(len(z), device=z.device)[:sample]
        return torch.pdist(z[index], p=2).pow(2).mul(-t).exp().mean().log()

CAMS = ["cam_head", "cam_third_view", "cam_left_wrist", "cam_right_wrist"]
OUT = ROOT / "outputs/pb_mem"


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "calib"])
    p.add_argument("--name", required=True)
    p.add_argument("--cache", default=str(ROOT / "data/rmbench/pb50_dino"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--eps-per-batch", type=int, default=4)
    p.add_argument("--anchors", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--coef-unif", type=float, default=0.1)
    p.add_argument("--validate-every", type=int, default=1000)
    p.add_argument("--init-from", default=None)
    p.add_argument("--init-ckpt", default=None, help="checkpoint file of --init-from to start from / calibrate "
                   "(default final.pt)")
    p.add_argument("--view-fixed", type=float, default=None, help="constant view_beta (anneal runs: the value of the "
                   "chosen R0 checkpoint)")
    p.add_argument("--anneal", action="store_true")
    p.add_argument("--warm", type=int, default=5000)
    p.add_argument("--settle", type=int, default=1000)
    p.add_argument("--stage-steps", type=int, default=1500)
    p.add_argument("--n-stages", type=int, default=16)
    p.add_argument("--lam-factor", type=float, default=2.0)
    p.add_argument("--max-steps-debug", type=int, default=0)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--d-mem", type=int, default=128)
    p.add_argument("--d-dec", type=int, default=128)
    p.add_argument("--depth-dec", type=int, default=2)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--t-max", type=int, default=640)
    p.add_argument("--dec-obs", choices=["patch", "prop", "patch_noise"], default="patch",
                   help="decoder observation: 4-camera PatchMLP + proprio, or proprio only (+ training noise)")
    p.add_argument("--dec-noise", type=float, default=0.05, help="std of the decoder's proprio noise (standardised)")
    p.add_argument("--view-bottleneck", type=int, default=0, help="decoder's view of each frame through a Gaussian "
                   "code of this many dims, penalised by view_beta * KL(q(e|o) || N(0,I)) (0 = off)")
    p.add_argument("--view-beta0", type=float, default=3e-8)
    p.add_argument("--view-start", type=int, default=2000)
    p.add_argument("--view-every", type=int, default=500)
    p.add_argument("--view-factor", type=float, default=1.25)
    p.add_argument("--no-teacher-time", action="store_true", help="teacher without the absolute time embedding")
    p.add_argument("--shared-view", action="store_true", help="teacher reads the decoder's rate-limited frame codes")
    p.add_argument("--save-every", type=int, default=0, help="also save ckpt_<step>.pt every this many steps")
    p.add_argument("--dec-img-noise", type=float, default=0.5, help="patch_noise: std of the noise on the decoder's "
                   "standardised DINO patches")
    return p.parse_args()


class PBData:
    """Pooled (8x8) standardised DINO grids of the 4 cameras on the GPU (bf16), actions, proprio."""

    def __init__(self, cache, device, stats=None):
        c = Path(cache)
        self.ends = np.load(c / "episode_ends.npy")
        self.starts = np.r_[0, self.ends[:-1]]
        self.len = (self.ends - self.starts).astype(np.int64)
        self.E, self.dev = len(self.len), device
        N = int(self.ends[-1])
        self.x = torch.empty((N, 4, 64, 384), dtype=torch.bfloat16, device=device)
        mus, sds = [], []
        for k, cam in enumerate(CAMS):
            raw = np.load(c / f"{cam}_patch.npy", mmap_mode="r")
            for s in range(0, N, 1024):
                v = torch.from_numpy(np.asarray(raw[s:s + 1024])).to(device).float()
                v = F.avg_pool2d(v.reshape(-1, 16, 16, 384).permute(0, 3, 1, 2), 2)          # (n, 384, 8, 8)
                self.x[s:s + len(v), k] = v.flatten(2).transpose(1, 2).to(torch.bfloat16)
            sub = self.x[::7, k].float()
            mus.append(sub.mean((0, 1))); sds.append(sub.std((0, 1)) + 1e-4)
        self.p_mu, self.p_sd = torch.stack(mus).cpu(), torch.stack(sds).cpu()                 # (4, 384)
        if stats:
            self.p_mu, self.p_sd = stats["p_mu"].float().cpu(), stats["p_sd"].float().cpu()
        pm, ps = self.p_mu.to(device)[:, None], self.p_sd.to(device)[:, None]
        for s in range(0, N, 1024):
            self.x[s:s + 1024] = ((self.x[s:s + 1024].float() - pm) / ps).to(torch.bfloat16)
        act, q = np.load(c / "action.npy"), np.load(c / "qpos.npy")
        self.a_mu, self.a_sd = act.mean(0), np.maximum(act.std(0), 0.05)
        if stats:
            self.a_mu, self.a_sd = (torch.as_tensor(stats[k]).cpu().numpy() for k in ("a_mu", "a_sd"))
        self.act = torch.tensor((act - self.a_mu) / self.a_sd, device=device, dtype=torch.float32)
        self.q = torch.tensor((q - self.a_mu) / self.a_sd, device=device, dtype=torch.float32)

    def stats(self):
        return dict(p_mu=self.p_mu, p_sd=self.p_sd, a_mu=torch.tensor(self.a_mu), a_sd=torch.tensor(self.a_sd))

    def episodes(self, eps):
        """-> x (B,T,4,64,384), q (B,T,14), act (B,T,14), length (B,), rows (B,T); padded with the last row."""
        eps = np.asarray(eps)
        L = self.len[eps]
        T = int(L.max())
        rows = torch.tensor(self.starts[eps][:, None] + np.minimum(np.arange(T)[None], L[:, None] - 1),
                            device=self.dev)
        return self.x[rows], self.q[rows], self.act[rows], torch.tensor(L, device=self.dev), rows


def act_losses(model, D, m, x, q, rows, length, anchors):
    """m (B, T, d_mem) memory read per frame; anchors list of (b, t) -> per-anchor action MSE over all slots (act)
    and at slot 0 (act0, the policy's own loss)."""
    dev = m.device
    e, kl_e = model.dec.view(x, q)                                       # (B, T, d) decoder frame codes, once
    b = torch.tensor([u[0] for u in anchors], device=dev)
    t = torch.tensor([u[1] for u in anchors], device=dev)
    Lb = length[b]
    nv = Lb - t                                                          # slots j = 0 .. L - t - 1
    J = int(nv.max())
    jj = torch.arange(J, device=dev)
    fidx = (t[:, None] + jj[None]).clamp(max=x.shape[1] - 1)
    pred = model.dec(m[b, t], e[b[:, None], fidx], nv)                   # (A, J, H, 14)
    H = pred.shape[2]
    cc = torch.arange(H, device=dev)
    ai = t[:, None, None] + jj[None, :, None] + cc[None, None]           # a_{t+j+c}
    av = (ai < Lb[:, None, None]) & (jj[None, :, None] < nv[:, None, None])
    tgt = D.act[rows[b[:, None, None], ai.clamp(max=rows.shape[1] - 1)]]
    se = ((pred.float() - tgt) ** 2).mean(-1) * av
    act = se.sum((1, 2)) / av.sum((1, 2)).clamp(min=1)
    act0 = se[:, 0].sum(1) / av[:, 0].sum(1).clamp(min=1)
    valid = torch.arange(x.shape[1], device=dev)[None] < length[:, None]
    return dict(act=act, act0=act0, kl_view=(kl_e * valid).sum() / valid.sum())


def rate_kl(mu, lv):
    return 0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv)


@torch.no_grad()
def validate(model, D, mode="mu", sigma=0.0, seed=0, every=8):
    """Anchors every `every`-th frame of every episode. mode: mu (deterministic read), sample (m ~ q), noise
    (mu + sigma eps), shuf (another episode's mu, deterministic)."""
    model.eval()
    g = torch.Generator(device=D.dev).manual_seed(seed)
    acts, act0s, kls = [], [], []
    for i in range(0, D.E, 4):
        eps = list(range(i, min(D.E, i + 4)))
        with torch.autocast("cuda", torch.bfloat16):
            x, q, a, length, rows = D.episodes(eps)
            mu, lv = model.memory(x, q, a, length)
            if mode == "sample" and lv is not None:
                m = mu + (0.5 * lv).exp() * torch.randn(mu.shape, device=mu.device, generator=g)
            elif mode == "noise":
                m = mu + sigma * torch.randn(mu.shape, device=mu.device, generator=g)
            elif mode == "shuf":                                          # another episode's memory at a random time
                m = mu.roll(1, 0)[:, torch.randint(mu.shape[1], (mu.shape[1],), device=mu.device, generator=g)]
            else:
                m = mu
            m = model.read(m)
            an = [(j, t) for j, e in enumerate(eps) for t in range(0, int(D.len[e]) - 1, every)]
            for s in range(0, len(an), 48):
                o = act_losses(model, D, m, x, q, rows, length, an[s:s + 48])
                acts.append(o["act"].float()); act0s.append(o["act0"].float())
        if lv is not None:
            valid = torch.arange(mu.shape[1], device=D.dev)[None] < length[:, None]
            kls.append(rate_kl(mu, lv)[valid])
    out = dict(act=float(torch.cat(acts).mean()), act0=float(torch.cat(act0s).mean()))
    if kls:
        per_dim = torch.cat(kls).mean(0)
        out.update(KL=float(per_dim.sum()), active=int((per_dim > 0.01).sum()))
    model.train()
    return out


def save(model, D, path, cfg, extra=None):
    torch.save(dict(model=model.state_dict(), cfg=cfg, stats=D.stats(), extra=extra or {}), path)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = PBMemory(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    run = OUT / a.name
    run.mkdir(parents=True, exist_ok=True)
    D = PBData(a.cache, a.device)
    cfg = dict(d=a.d, d_mem=a.d_mem, heads=4, depth=a.depth, d_dec=a.d_dec, depth_dec=a.depth_dec, t_max=a.t_max,
               horizon=a.horizon, dec_obs=a.dec_obs, dec_noise=a.dec_noise,
               dec_img_noise=a.dec_img_noise, dec_bottleneck=a.view_bottleneck,
               teacher_time=not a.no_teacher_time, shared_view=a.shared_view)
    calib = None
    if a.anneal:
        cname = "calib.json" if not a.init_ckpt else f"calib_{Path(a.init_ckpt).stem}.json"
        calib = json.load(open(OUT / a.init_from / cname))
        cfg.update(gauss=True, logvar_init=2 * math.log(calib["sigma0"]), adapter=True)
    model = PBMemory(**cfg).to(a.device)
    if a.init_from:
        ck = torch.load(OUT / a.init_from / (a.init_ckpt or "final.pt"), map_location=a.device, weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith(("logvar_head.", "adapter.")) for k in missing), missing
    json.dump(dict(vars(a), cfg=cfg, calib=calib), open(run / "config.json", "w"), indent=1)
    dec_params = list(model.dec.parameters())
    noise_params = list(model.logvar_head.parameters()) if model.gauss else []
    ad_params = list(model.adapter.parameters()) if model.adapter is not None else []
    mem_params = list(model.teacher.parameters()) + [model.gain]
    opt = torch.optim.AdamW([dict(params=mem_params), dict(params=dec_params), dict(params=noise_params),
                             dict(params=ad_params)], lr=a.lr, weight_decay=1e-4)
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

    def view_beta(s):
        if a.view_fixed is not None:
            return a.view_fixed
        if not a.view_bottleneck or s < a.view_start:
            return 0.0
        return a.view_beta0 * a.view_factor ** ((s - a.view_start) // a.view_every)

    def alpha(s):
        return a.coef_unif * (max(0.0, 1 - s / a.warm) if a.anneal else 1.0)

    t0 = time.time()
    for step in range(total):
        if a.anneal and step == a.warm:
            for p in dec_params:
                p.requires_grad_(False)
        for g, lr in zip(opt.param_groups, lrs(step)):
            g["lr"] = lr
        eps = nprng.choice(D.E, a.eps_per_batch, replace=False)
        with torch.autocast("cuda", torch.bfloat16):
            x, q, act, length, rows = D.episodes(eps)
            mu, lv = model.memory(x, q, act, length)
            m = mu + torch.exp(0.5 * lv) * torch.randn_like(mu) if lv is not None else mu
            m = model.read(m)
            anchors = [(j, int(t)) for j in range(len(eps)) for t in nprng.integers(0, D.len[eps[j]] - 1, a.anchors)]
            out = act_losses(model, D, m, x, q, rows, length, anchors)
            loss = out["act"].mean()
            al = alpha(step)
            ar = torch.tensor([u[0] for u in anchors], device=a.device)
            at = torch.tensor([u[1] for u in anchors], device=a.device)
            unif = uniformity_loss(mu[ar, at]) if al > 0 else torch.zeros((), device=a.device)
            kl = torch.zeros((), device=a.device)
            if lv is not None:
                valid = torch.arange(mu.shape[1], device=a.device)[None] < length[:, None]
                kl = rate_kl(mu, lv)[valid].sum(-1).mean()
            total_loss = loss + al * unif + lam(step) * kl + view_beta(step) * out["kl_view"]
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or a.max_steps_debug:
            print(json.dumps(dict(step=step, act=float(loss), act0=float(out["act0"].mean()), unif=float(unif),
                                  kl=float(kl), lam=lam(step), kl_view=float(out["kl_view"]), view_beta=view_beta(step),
                                  sec=round(time.time() - t0))), flush=True)
        boundary = a.anneal and step + 1 >= stage_start and (step + 1 - stage_start) % a.stage_steps == 0
        if (step + 1) % a.validate_every == 0 or step + 1 == total or boundary:
            v = validate(model, D)
            vs = validate(model, D, mode="shuf")
            v.update(act_shuf=vs["act"], act0_shuf=vs["act0"], step=step + 1, lam=lam(step), val=True,
                     sec=round(time.time() - t0))
            if model.gauss:
                v["act_sample"] = validate(model, D, mode="sample")["act"]
            print(json.dumps(v), flush=True)
            log.write(json.dumps(v) + "\n"); log.flush()
            if a.save_every and (step + 1) % a.save_every == 0:
                save(model, D, run / f"ckpt_{step + 1}.pt", cfg, extra=dict(view_beta=view_beta(step), val=v))
            if boundary:
                k = (step + 1 - stage_start) // a.stage_steps - 1
                tag = "m1" if k < 0 else f"{k:02d}"
                save(model, D, run / f"stage_{tag}.pt", cfg, extra=dict(stage=k, lam=lam(step), val=v))
    save(model, D, run / "final.pt", cfg)
    print("done", run)


def calib(a):
    """sigma0 = largest isotropic read noise R0's decoder tolerates (< 1 % rise in act loss); beta0 = KL weight at
    which lam * KL(sigma0) is 1 % of the act loss."""
    run = OUT / a.name
    model, ck = load_ckpt(run / (a.init_ckpt or "final.pt"), a.device)
    D = PBData(ck.get("cache", a.cache), a.device)
    base = validate(model, D)
    rows, sigma0 = [dict(sigma=0.0, **base)], 0.0
    for s in [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]:
        v = [validate(model, D, mode="noise", sigma=s, seed=k) for k in range(2)]
        r = dict(sigma=s, act=float(np.mean([x["act"] for x in v])), act0=float(np.mean([x["act0"] for x in v])))
        ok = r["act"] < 1.01 * base["act"]
        rows.append(dict(r, ok=ok))
        print(json.dumps(rows[-1]), flush=True)
        if not ok:
            break
        sigma0 = s
    sigma0 = max(sigma0, 0.05)
    lv = 2 * math.log(sigma0)
    with torch.no_grad():
        tot, n = 0.0, 0
        for i in range(0, D.E, 4):
            with torch.autocast("cuda", torch.bfloat16):
                x, q, act, length, _ = D.episodes(list(range(i, min(D.E, i + 4))))
                mu, _ = model.memory(x, q, act, length)
            valid = torch.arange(mu.shape[1], device=D.dev)[None] < length[:, None]
            k = rate_kl(mu.float(), torch.full_like(mu.float(), lv))[valid].sum(-1)
            tot, n = tot + float(k.sum()), n + int(valid.sum())
    KL = tot / n
    out = dict(sigma0=sigma0, logvar0=lv, KL_at_sigma0=KL, act=base["act"], beta0=0.01 * base["act"] / KL, sweep=rows)
    json.dump(out, open(run / ("calib.json" if not a.init_ckpt else f"calib_{Path(a.init_ckpt).stem}.json"), "w"),
              indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "sweep"}))


if __name__ == "__main__":
    a = args_()
    train(a) if a.cmd == "train" else calib(a)

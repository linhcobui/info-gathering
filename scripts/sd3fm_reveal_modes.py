"""Does the SD3-FM world model (dcv3_sd3fm_h8f16_s0) still hold the other drawer contents, and can we sample them?

    pixi run python scripts/sd3fm_reveal_modes.py likelihood --episode 4504
    pixi run python scripts/sd3fm_reveal_modes.py trace --episode 4504
    pixi run python scripts/sd3fm_reveal_modes.py pg --episode 4504 --gamma 0.1 --region drawer

All three start from the same 8 real frames ending at --context-end (default 508: the arm grabs the handle) and use the
real actions up to `first_open` (562 for ep 4504), in autoregressive chunks of 16 frames (509-524, 525-540, 541-556,
557-562), each chunk denoised with the staggered schedule of the training repo.

likelihood: exact log-likelihood under the flow (probability-flow ODE, change of variables, Hutchinson trace with
  Rademacher probes, midpoint rule) of counterfactual futures from scripts/drawercube_counterfactual_reveal.py (same
  actions, same arm/drawer motion, different drawer contents) plus one of the model's own samples. Each chunk is scored
  given the previous 8 frames of the same candidate (teacher forcing), log p(future) = sum over chunks. The flow is
  integrated to tau_max = 1 - 1/64, i.e. each candidate is scored with a tiny Gaussian blur of std 1/64 (the same noise
  draw for every candidate). Prints log p per candidate (nats), the difference to the true future, and the per-chunk split.
trace: one sampled rollout per seed, decoding the model's clean-frame guess x_hat at every denoising step, for the last
  frame of every chunk -> <out>/trace_ep<E>.png.
pg: particle guidance. Batches of 50 rollouts are sampled jointly; at every denoising step each particle's clean guess
  x_hat is pushed away from the others: x_hat_i += gamma * sum_j w_ij (x_hat_i - x_hat_j), w_ij = RBF kernel weights
  (median-heuristic bandwidth) normalised over j != i; computed on the drawer region's latent cells (--region drawer)
  or the whole latent (--region full). gamma 0 = the plain ODE sampler. The slot reader then reads the imagined
  first_open frames (as in scripts/sd3fm_reveal_diversity.py).
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import imageio
import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from world_model.encoders.sd3_vae import decode_latents, import_adaptive_wm, load_vae  # noqa: E402

import_adaptive_wm()
from flow_matching import linking_actions  # noqa: E402
from model import WorldModel, model_config_from_checkpoint  # noqa: E402
from sd3fm_reveal_diversity import NAMES, read_slots, slot_pixels  # noqa: E402


class Setup:
    def __init__(self, a):
        self.dev = dev = torch.device("cuda:0")
        ck = torch.load(Path(a.run) / "final_ema.pt", map_location=dev, weights_only=False)
        cfg = self.cfg = ck["config"]
        self.model = WorldModel(model_config_from_checkpoint(cfg["model"])).to(dev).eval()
        self.model.load_state_dict(ck["ema"])
        for p_ in self.model.parameters():
            p_.requires_grad_(False)
        self.K, self.H, self.N = cfg["flow"]["n_history"], cfg["arguments"]["horizon"], cfg["arguments"]["denoising_steps"]
        mean, std = (np.asarray(cfg["data"]["action_norm"][k], np.float32) for k in ("mean", "std"))
        self.cache = zarr.open_group(cfg["data"]["cache"], mode="r")
        self.g = g = zarr.open_group(a.store, mode="r")
        self.vae = load_vae(self.cache.attrs["vae"], str(dev), self.cache.attrs.get("vae_revision"))
        ends = g["episode_ends"][:]
        self.starts = np.r_[0, ends[:-1]]
        self.L = [json.loads(l) for l in open(Path(a.store) / "episodes.jsonl")]
        ep, h = a.episode, a.context_end
        self.s0 = s0 = int(self.starts[ep])
        self.fo = fo = self.L[ep]["marks"]["first_open"]
        self.act = torch.from_numpy((g["action"][s0:s0 + fo].astype(np.float32) - mean) / std).to(dev)
        self.ctx = torch.from_numpy(self.cache["latents"][s0 + h - self.K + 1:s0 + h + 1].astype(np.float32)).to(dev)
        self.h = h
        self.chunks = [(t, min(t + self.H, fo + 1)) for t in range(h + 1, fo + 1, self.H)]   # [start, stop) frames

    def model_xhat(self, ctx, fut, s_tau, hist_a, fut_a):
        """Clean-frame guess for the future slots. ctx (B,K,1,C,8,8), fut (B,h,1,C,8,8), s_tau (h,) noise levels."""
        B, h = fut.shape[:2]
        win = torch.cat([hist_a, fut_a], 0)
        incoming = torch.cat([torch.zeros_like(win[:1]), win], 0)[None].expand(B, -1, -1)
        q = torch.cat([torch.zeros(B, self.K, 1, device=self.dev), self.qnoise[:B, :h] * (1 - s_tau)[None, :, None]], 1)
        times = torch.cat([torch.ones(B, self.K, device=self.dev), s_tau[None].expand(B, -1)], 1)
        pz, _ = self.model(torch.cat([ctx, fut], 1), q, incoming, times)
        return pz[:, self.K:].float()

    def acts(self, t0, t1):
        """history actions (K-1) and future actions for the chunk [t0, t1) (episode-local frame indices)."""
        return self.act[t0 - self.K:t0 - 1], self.act[t0 - 1:t1 - 1]


def setup_slot_reader(S):
    px = slot_pixels()
    eps = list(range(4500, 4750))
    t = [int(S.starts[i]) + S.L[i]["marks"]["first_open"] for i in eps]
    lat = torch.from_numpy(np.stack([S.cache["latents"][j] for j in t]).astype(np.float32)).to(S.dev)
    rec = np.concatenate([decode_latents(S.vae, lat[k:k + 125]) for k in range(0, len(lat), 125)])
    X = np.stack([read_slots(r.astype(float), px) for r in rec]); Y = np.stack([S.g["content"][j, 0] for j in t]) + 1
    cent = np.stack([X[Y == c].mean(0) for c in range(5)])
    return px, lambda F: np.argmin(((F[..., None, :] - cent) ** 2).sum(-1), -1)


# ---------------------------------------------------------------- sampler (staggered, x-pred, Euler = repo sampler)
def sample(S, B, gen, pg_gamma=0.0, mask=None, trace=False):
    ctx = S.ctx[None, :, None].expand(B, -1, -1, -1, -1, -1).contiguous()
    S.qnoise = torch.randn(B, S.H, 1, device=S.dev, generator=gen)
    out, traces = [], []
    for t0, t1 in S.chunks:
        h = t1 - t0
        hist_a, fut_a = S.acts(t0, t1)
        x = torch.randn(B, h, *ctx.shape[2:], device=S.dev, generator=gen)
        # staggered: frame f starts f/16 of the way behind frame 0 (the repo's schedule at its 16 steps); with
        # S.N = 16k steps the delay is f*k steps, so more steps refine the same schedule shape
        k = S.N // 16
        delays = torch.arange(h, device=S.dev).float() * k
        tr = []
        for step in range(S.N + (h - 1) * k):
            tau = ((step - delays) / S.N).clamp(0, 1); nt = ((step + 1 - delays) / S.N).clamp(0, 1)
            with torch.no_grad():
                xh = S.model_xhat(ctx, x, tau, hist_a, fut_a)
            act = nt > tau
            if pg_gamma and act.any():
                f = (xh[:, act] * (mask if mask is not None else 1)).reshape(B, -1)
                d2 = torch.cdist(f, f) ** 2
                bw = d2[~torch.eye(B, dtype=bool, device=S.dev)].median() / math.log(B) + 1e-8
                k = torch.exp(-d2 / bw) * (1 - torch.eye(B, device=S.dev))
                w = k / k.sum(1, keepdim=True).clamp_min(1e-12)
                push = (f - w @ f).reshape(B, int(act.sum()), *xh.shape[2:])          # sum_j w_ij (f_i - f_j)
                xh[:, act] = xh[:, act] + pg_gamma * push * (mask if mask is not None else 1)
            if trace:
                tr.append((step, tau[-1].item(), xh[:, -1].clone()))
            T, NT = tau.view(1, h, 1, 1, 1, 1), nt.view(1, h, 1, 1, 1, 1)
            x = torch.where(act.view(1, h, 1, 1, 1, 1), x + (NT - T) * (xh - x) / (1 - T).clamp_min(1e-6), x)
        out.append(x); traces.append(tr)
        ctx = torch.cat([ctx, x], 1)[:, -S.K:]
    return torch.cat(out, 1), traces


# ---------------------------------------------------------------- exact likelihood
def chunk_logp(S, ctx, fut, hist_a, fut_a, eps, probes, tau_max, ds):
    """log p of fut (B,h,1,C,8,8) given ctx under the staggered probability-flow ODE (per batch row)."""
    B, h = fut.shape[:2]
    delays = torch.arange(h, device=S.dev).float()

    def F(x, s):
        u = (s - delays) / S.N
        tau = u.clamp(0, tau_max); active = ((u > 0) & (u < tau_max)).float()
        xh = S.model_xhat(ctx, x, tau, hist_a, fut_a)
        return (active / S.N).view(1, h, 1, 1, 1, 1) * (xh - x) / (1 - tau).view(1, h, 1, 1, 1, 1)

    x = tau_max * fut + (1 - tau_max) * eps
    s_end = (h - 1) + S.N * tau_max
    n = int(math.ceil(s_end / ds)); ds = s_end / n
    div_int = torch.zeros(B, device=S.dev, dtype=torch.float64)
    for i in range(n, 0, -1):
        s = i * ds
        with torch.no_grad():
            xm = x - 0.5 * ds * F(x, s)
        xm = xm.detach().requires_grad_(True)
        Fm = F(xm, s - 0.5 * ds)
        (g,) = torch.autograd.grad((Fm * probes).sum(), xm)
        div_int += ((g * probes).flatten(1).sum(1) * ds).double()
        x = (x - ds * Fm).detach()
    D = x[0].numel()
    logp0 = (-0.5 * (x.flatten(1).double() ** 2).sum(1) - 0.5 * D * math.log(2 * math.pi))
    return logp0 - div_int


def cmd_likelihood(S, a):
    cf = np.load(Path(a.out) / f"ep{a.episode}_counterfactuals.npz")
    names, lat, frames = list(cf["names"]), torch.from_numpy(cf["latents"]).to(S.dev), cf["frames"]
    assert frames[7] == a.context_end and frames[-1] == S.fo, (frames[[0, 7, -1]], a.context_end, S.fo)
    # the model's own sample (plain ODE sampler) as an extra candidate
    gen = torch.Generator(S.dev).manual_seed(0)
    smp, _ = sample(S, 1, gen)
    lat = torch.cat([lat, torch.cat([S.ctx[None], smp[:, :, 0]], 1)], 0); names.append("model_sample(ODE)")
    C, R = len(names), a.probes
    rows = {}
    for ds in a.ds:
        gen = torch.Generator(S.dev).manual_seed(1)
        total = torch.zeros(C, R, dtype=torch.float64, device=S.dev); per_chunk = []
        for t0, t1 in S.chunks:
            h = t1 - t0
            i0, i1 = t0 - frames[0], t1 - frames[0]
            ctx = lat[:, i0 - S.K:i0, None].repeat_interleave(R, 0)
            fut = lat[:, i0:i1, None].repeat_interleave(R, 0)
            eps = torch.randn(R, h, *fut.shape[2:], device=S.dev, generator=gen).repeat(C, 1, 1, 1, 1, 1)
            probes = (torch.randint(0, 2, eps.shape[:1] and (R, *eps.shape[1:]), device=S.dev, generator=gen) * 2 - 1
                      ).float().repeat(C, 1, 1, 1, 1, 1)
            S.qnoise = torch.randn(R, S.H, 1, device=S.dev, generator=gen).repeat(C, 1, 1)
            hist_a, fut_a = S.acts(t0, t1)
            lp = torch.cat([chunk_logp(S, ctx[j:j + a.batch], fut[j:j + a.batch], hist_a, fut_a, eps[j:j + a.batch],
                                       probes[j:j + a.batch], 1 - 1 / 64, ds) for j in range(0, C * R, a.batch)])
            lp = lp.view(C, R); per_chunk.append(lp.mean(1)); total += lp
            print(f"ds {ds}: chunk {t0}-{t1 - 1} done", flush=True)
        rows[ds] = (total, torch.stack(per_chunk, 1))
    D = 16 * 8 * 8 * (S.fo - a.context_end)
    print(f"\nlog p(future frames {a.context_end + 1}-{S.fo} | 8 real context frames), nats; {D} latent dims; "
          f"mean over {R} (noise, probe) draws; +- = std over draws. Δ = log p(candidate) - log p(true).")
    for ds, (total, pc) in rows.items():
        m, sd = total.mean(1), total.std(1)
        d = total - total[0:1]
        post = torch.softmax(m[:-1], 0)
        print(f"\nODE step ds={ds}:")
        print(f"  {'candidate':18s} {'log p':>12s} {'Δ vs true':>18s}  {'Δ per chunk':40s} P(cand | 11 contents)")
        for c in range(C):
            pcs = " ".join(f"{(pc[c, k] - pc[0, k]).item():8.1f}" for k in range(pc.shape[1]))
            pp = f"{post[c].item():.3g}" if c < C - 1 else ""
            print(f"  {names[c]:18s} {m[c].item():12.1f} {d[c].mean().item():9.1f} ± {d[c].std().item():6.1f}  "
                  f"{pcs:40s} {pp}")


def cmd_trace(S, a):
    gen = torch.Generator(S.dev).manual_seed(a.seed)
    _, traces = sample(S, a.samples, gen, trace=True)
    up = lambda im: np.kron(im, np.ones((2, 2, 1), np.uint8))
    rgb = S.g["rgb"]
    rows = []
    for b in range(a.samples):
        for (t0, t1), tr in zip(S.chunks, traces):
            act = [(st, tau, xh) for st, tau, xh in tr if 0 < tau or st == len(tr) - 1]
            sel = [xh[b, 0] for st, tau, xh in tr][-S.N:]                      # last frame's 16 active steps
            dec = decode_latents(S.vae, torch.stack(sel))
            real = rgb[S.s0 + t1 - 1]
            rows.append(np.concatenate([up(d) for d in dec] + [np.zeros((128, 6, 3), np.uint8), up(real)], 1))
        rows.append(np.zeros((6, rows[-1].shape[1], 3), np.uint8))
    path = Path(a.out) / f"trace_ep{a.episode}.png"
    imageio.imwrite(path, np.concatenate(rows, 0))
    print(f"rows = sample x chunk (last frame of chunks {[c[1] - 1 for c in S.chunks]}); columns = the model's "
          f"clean guess x_hat at denoising steps 1..{S.N} (tau 0 -> 15/16), last column = real frame -> {path}")


def cmd_pg(S, a):
    px, classify = setup_slot_reader(S)
    mask = None
    if a.region == "drawer":
        mask = torch.zeros(1, 1, 1, 1, 8, 8, device=S.dev)
        for r, c in px:
            mask[..., max(r // 8 - 1, 0):r // 8 + 2, max(c // 8 - 1, 0):c // 8 + 2] = 1
    gen = torch.Generator(S.dev).manual_seed(a.seed)
    frames = []
    for b in range(0, a.samples, a.particles):
        z, _ = sample(S, a.particles, gen, pg_gamma=a.gamma, mask=mask)
        frames.append(decode_latents(S.vae, z[:, -1, 0]))
    frames = np.concatenate(frames)
    lab = classify(np.stack([read_slots(f.astype(float), px) for f in frames]))
    combos = Counter(tuple(sorted(NAMES[c] for c in row if c)) or ("empty drawer",) for row in lab)
    pr = np.array(list(combos.values())) / len(frames)
    print(f"PG gamma={a.gamma} region={a.region}: {len(frames)} samples in joint batches of {a.particles}; "
          f"entropy {-(pr * np.log2(pr)).sum():.2f} bits over {len(combos)} contents; "
          f"P(empty) {combos.get(('empty drawer',), 0) / len(frames):.2f}")
    for k, v in combos.most_common(10):
        print(f"  {v:4d}  {' + '.join(k)}")
    up = lambda im: np.kron(im, np.ones((3, 3, 1), np.uint8))
    tiles = [up(f) for f in frames[:48]]
    sheet = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, 48, 8)], 0)
    imageio.imwrite(Path(a.out) / f"pg_ep{a.episode}_{a.region}_g{a.gamma}.png", sheet)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["likelihood", "trace", "pg"])
    p.add_argument("--run", default="logdir/sd3fm/dcv3_sd3fm_h8f16_s0")
    p.add_argument("--store", default="data/drawercube_v3_train.zarr")
    p.add_argument("--episode", type=int, default=4504)
    p.add_argument("--context-end", type=int, default=508)
    p.add_argument("--out", default="figures/sd3fm_dcv3_imagination")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probes", type=int, default=4)
    p.add_argument("--ds", type=float, nargs="+", default=[0.25])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--particles", type=int, default=50)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--region", choices=["drawer", "full"], default="drawer")
    a = p.parse_args()
    if a.cmd == "trace" and a.samples > 10:
        a.samples = 3
    S = Setup(a)
    {"likelihood": cmd_likelihood, "trace": cmd_trace, "pg": cmd_pg}[a.cmd](S, a)


if __name__ == "__main__":
    main()

"""press_button: flow-matching policy head on top of the frozen memory (docs/PRESS_BUTTON.md §5.4).

Why: the regression decoder (slot 0, MSE) averages futures that differ in timing (hold for 27 frames then press, vs
press now), and in closed loop that average hovers above the button and never presses. A generative head samples one
future instead (Diffusion Policy / flow matching).

Condition c_t = [read(b_t), e_t, e_{t-1}]: b_t = the carried memory (frozen DMT updater on the demos), e = the
decoder's rate-limited frame code (frozen, posterior mean). Target = the chunk a_{t:t+H} (standardised; past the end
of the episode the last action is repeated). Rectified flow: x_tau = (1 - tau) x0 + tau a, x0 ~ N(0, I), the net
predicts a - x0; sampling = 10 Euler steps from x0. Trained on the 50 demos only; EMA 0.999.

    pixi run python scripts/pb_fm.py --run pb_klh48sv_s0 --stage 09 --device cuda:0
    -> outputs/pb_mem/<run>/dmt_<stage>/fm_head.pt
"""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pb_dmt import carried, load_updater  # noqa: E402
from pb_mem import OUT, PBData, load_ckpt  # noqa: E402


class FMHead(nn.Module):
    def __init__(self, d_cond, horizon, d_act=14, hidden=1024, depth=4):
        super().__init__()
        self.H, self.A = horizon, d_act
        self.cond = nn.Sequential(nn.Linear(d_cond, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(horizon * d_act, hidden)
        self.tau = nn.Sequential(nn.Linear(64, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 4 * hidden), nn.GELU(),
                                                   nn.Linear(4 * hidden, hidden)) for _ in range(depth)])
        self.film = nn.ModuleList([nn.Linear(hidden, 2 * hidden) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, horizon * d_act))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)

    @staticmethod
    def temb(tau):
        f = torch.exp(torch.arange(32, device=tau.device) * (-math.log(1000.0) / 32))
        a = tau[:, None] * 1000.0 * f[None]
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, x, tau, c):
        """x (B, H, 14), tau (B,), c (B, d_cond) -> velocity (B, H, 14)."""
        g = self.cond(c) + self.tau(self.temb(tau))
        h = self.inp(x.flatten(1))
        for blk, film in zip(self.blocks, self.film):
            s, b = film(g).chunk(2, -1)
            h = h + blk(h * (1 + s) + b)
        return self.out(h).reshape(-1, self.H, self.A)

    @torch.no_grad()
    def sample(self, c, steps=10, gen=None):
        x = torch.randn(c.shape[0], self.H, self.A, device=c.device, generator=gen)
        for k in range(steps):
            tau = torch.full((c.shape[0],), k / steps, device=c.device)
            x = x + self(x, tau, c) / steps
        return x


@torch.no_grad()
def features(model, upd, D):
    """per-frame condition (N, d_mem + 2 d): [read(b_t), e_t, e_{t-1}] (e_{-1} = e_0 at an episode start)."""
    model.eval()
    b = model.read(carried(upd, D))
    e = torch.zeros(len(D.act), model.dec.m.out_features, device=D.dev)
    for s in range(0, len(D.act), 4096):
        r = torch.arange(s, min(len(D.act), s + 4096), device=D.dev)
        with torch.autocast("cuda", torch.bfloat16):
            e[r] = model.dec.view(D.x[r], D.q[r])[0].float()
    prev = torch.arange(len(D.act), device=D.dev) - 1
    prev[torch.as_tensor(D.starts, device=D.dev)] += 1
    return torch.cat([b, e, e[prev]], -1)


def chunks(D, H):
    idx = torch.arange(len(D.act), device=D.dev)[:, None] + torch.arange(H, device=D.dev)[None]
    ep = np.searchsorted(D.ends, np.arange(len(D.act)), side="right")
    end = torch.as_tensor(D.ends[ep], device=D.dev)[:, None] - 1
    return D.act[torch.minimum(idx, end)]                                  # (N, H, 14), last action repeated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = a.device
    model, ck = load_ckpt(OUT / a.run / f"stage_{a.stage}.pt", dev)
    upd = load_updater(OUT / a.run / f"dmt_{a.stage}" / "updater.pt", dev)
    D = PBData(ROOT / "data/rmbench/pb50_dino", dev, stats=ck["stats"])
    C = features(model, upd, D)
    Y = chunks(D, a.horizon)
    c_mu, c_sd = C.mean(0), C.std(0) + 1e-4
    C = (C - c_mu) / c_sd
    del D
    torch.cuda.empty_cache()
    head = FMHead(C.shape[1], a.horizon).to(dev)
    ema = copy.deepcopy(head).eval()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    for step in range(a.steps):
        lr = a.lr * min(1.0, (step + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        i = torch.randint(len(C), (a.batch,), device=dev)
        y, c = Y[i], C[i]
        x0 = torch.randn_like(y)
        tau = torch.rand(len(i), device=dev)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * y
        loss = ((head(xt, tau, c) - (y - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), head.parameters()):
                pe.lerp_(p, 1e-3)
        if step % 1000 == 0:
            print(json.dumps(dict(step=step, loss=float(loss))), flush=True)
    # open-loop check on the demos: MSE of one sample vs the true chunk (standardised), first 8 / all H steps
    with torch.no_grad():
        i = torch.arange(0, len(C), 7, device=dev)
        s = ema.sample(C[i])
        err = ((s - Y[i]) ** 2).mean((0, 2))
    out = OUT / a.run / f"dmt_{a.stage}"
    torch.save(dict(head=ema.state_dict(), d_cond=C.shape[1], horizon=a.horizon, c_mu=c_mu, c_sd=c_sd),
               out / "fm_head.pt")
    res = dict(fit_sample_mse_first8=float(err[:8].mean()), fit_sample_mse_all=float(err.mean()))
    json.dump(res, open(out / "fm_head.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()

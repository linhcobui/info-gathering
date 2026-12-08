"""Conditional rate of the RMBench memory: how much of z is just the current frame? (docs/RMBENCH_PAUSE.md, analysis only)

    pixi run python scripts/rmb_cond_rate.py --run kl_200_s0 --stages m1 03 08 10 13 15 --device cuda:1

For each annealed stage, the teacher gives a Gaussian memory q(z_t | history) = N(mu_t, exp(lv_t)) at every frame of
all 224 demos. A small prior network p(z_t | x_t) = N(m(x_t), diag s(x_t)^2) is fitted post hoc (teacher frozen) by
minimising the closed-form KL(q || p) averaged over frames, for these prior inputs:

    none     a learned constant Gaussian (no input)          KL ≥ I(Z;H), tighter than KL to N(0,I)
    sd3      the head-camera SD3 token the heads read (256)  KL ≥ I(Z;H | X_t)
    sd3+q    that token + proprio (14)
    dino+q   2x2-pooled DINO of all 4 cameras (mean over patches, 4x384) + proprio

Reported per frame, in nats summed over the memory dimensions, split by phase (shelf visible 0-43, hidden before the
arm moves 44..t_move-1, moving t_move..end), twice: fitted and scored on all 224 episodes ("fit"), and 5-fold over
episodes, scored on the held-out fifth ("held-out"; a prior that memorises episodes from the table layout scores well on
"fit" only). The share of the rate the current frame explains = 1 - KL(x) / KL(none).
Also: linear probes (5-fold over episodes) for the shown object from the residual (mu - prior mean) at frame 60.
Writes outputs/rmb_mem/<run>/cond_rate.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rmb_dmt import load_stage, run_cache  # noqa: E402
from rmb_mem import OUT, Data  # noqa: E402
from rmb_probe import cv_acc, labels  # noqa: E402

WALL = 44


@torch.no_grad()
def posterior(model, D):
    mus, lvs = [], []
    for s, e in zip(D.starts, D.ends):
        r = torch.arange(s, e)
        with torch.autocast("cuda", torch.bfloat16):
            mu, lv = model.memory(D.patch[r].to(D.dev)[None], D.q[r.to(D.dev)][None], D.act[r.to(D.dev)][None],
                                  torch.tensor([e - s], device=D.dev))
        mus.append(mu[0].float()); lvs.append(lv[0].float())
    return torch.cat(mus), torch.cat(lvs)


def kl_q_p(mu, lv, pm, plv):
    return 0.5 * (plv - lv + (lv.exp() + (mu - pm) ** 2) / plv.exp() - 1.0).sum(-1)


class Prior(nn.Module):
    def __init__(self, d_in, d):
        super().__init__()
        self.d_in = d_in
        if d_in:
            self.net = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2 * d))
        else:
            self.const = nn.Parameter(torch.zeros(2 * d))

    def forward(self, x):
        o = self.net(x) if self.d_in else self.const.expand(len(x), -1)
        m, lv = o.chunk(2, -1)
        return m, lv.clamp(-14, 6)


def fit(x, mu, lv, rows, steps, dev, seed=0):
    torch.manual_seed(seed)
    p = Prior(x.shape[1] if x is not None else 0, mu.shape[1]).to(dev)
    opt = torch.optim.AdamW(p.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = rows[torch.randint(len(rows), (2048,), generator=g)].to(dev)
        xb = x[b] if x is not None else mu[b]
        pm, plv = p(xb)
        loss = kl_q_p(mu[b], lv[b], pm, plv).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return p


@torch.no_grad()
def score(p, x, mu, lv, rows):
    xb = x[rows] if x is not None else mu[rows]
    pm, plv = p(xb)
    return kl_q_p(mu[rows], lv[rows], pm, plv), pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="kl_200_s0")
    ap.add_argument("--stages", nargs="+", default=["m1", "03", "08", "10", "13", "15"])
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--cache", default=None, help="feature cache to score on (default: the run's own)")
    a = ap.parse_args()
    dev = a.device
    cache = a.cache or run_cache(a.run)
    ck_stats = torch.load(OUT / a.run / f"stage_{a.stages[0]}.pt", map_location="cpu")["stats"]
    D = Data(cache, dev, lazy=True, stats=ck_stats if a.cache else None)   # other cache: training standardisation
    man = json.load(open(Path(cache) / "meta.json")).get("manifest")
    Y = labels(man)
    ep_of = torch.tensor(np.repeat(np.arange(D.E), D.len))
    tloc = torch.tensor(np.concatenate([np.arange(n) for n in D.len]))
    tmove = torch.tensor(D.t_move)[ep_of]
    phase = torch.where(tloc < WALL, 0, torch.where(tloc < tmove, 1, 2))
    dino = D.pooled.float().reshape(len(D.pooled), 4, 64, 384).mean(2).reshape(len(D.pooled), -1)
    dino = ((dino - dino.mean(0)) / (dino.std(0) + 1e-4)).to(dev)
    inputs = {"none": None, "sd3": D.sd3.float(), "sd3+q": torch.cat([D.sd3.float(), D.q.float()], 1),
              "dino+q": torch.cat([dino, D.q.float()], 1)}
    folds = np.array_split(np.random.default_rng(0).permutation(D.E), 5)
    res = {}
    for st in a.stages:
        model = load_stage(a.run, st, dev)
        mu, lv = posterior(model, D)
        kl0 = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1).cpu()
        r = {"KL_to_N01": {ph: float(kl0[phase == i].mean()) for i, ph in enumerate(["shelf", "hidden", "moving"])}}
        r["KL_to_N01"]["all"] = float(kl0.mean())
        f60 = torch.tensor(D.starts + 60)
        for name, x in inputs.items():
            out = {}
            allrows = torch.arange(len(mu))
            p = fit(x, mu, lv, allrows, a.steps, dev)
            k, pm = score(p, x, mu, lv, allrows.to(dev))
            k = k.cpu()
            out["fit"] = {ph: float(k[phase == i].mean()) for i, ph in enumerate(["shelf", "hidden", "moving"])}
            out["fit"]["all"] = float(k.mean())
            resid = (mu - pm)[f60.to(dev)].detach().cpu().numpy()
            out["probe_resid_f60_fit"] = {kk: cv_acc(resid, Y[kk])[0] for kk in ("cls", "mesh")}
            kh = torch.zeros(len(mu))
            for fo in folds:
                te = torch.isin(ep_of, torch.tensor(fo))
                ph_ = fit(x, mu, lv, torch.nonzero(~te)[:, 0], a.steps, dev)
                kh[te] = score(ph_, x, mu, lv, torch.nonzero(te)[:, 0].to(dev))[0].cpu()
            out["held_out"] = {ph: float(kh[phase == i].mean()) for i, ph in enumerate(["shelf", "hidden", "moving"])}
            out["held_out"]["all"] = float(kh.mean())
            r[name] = out
            print(st, name, "fit", {k_: round(v, 2) for k_, v in out["fit"].items()},
                  "held-out", {k_: round(v, 2) for k_, v in out["held_out"].items()},
                  "resid probe f60", {k_: round(v, 2) for k_, v in out["probe_resid_f60_fit"].items()}, flush=True)
        r["probe_mu_f60"] = {kk: cv_acc(mu[f60.to(dev)].cpu().numpy(), Y[kk])[0] for kk in ("cls", "mesh")}
        print(st, "KL to N(0,I)", {k_: round(v, 2) for k_, v in r["KL_to_N01"].items()}, "mu probe f60",
              {k_: round(v, 2) for k_, v in r["probe_mu_f60"].items()}, flush=True)
        res[st] = r
        json.dump(res, open(OUT / a.run / "cond_rate.json", "w"), indent=1)


if __name__ == "__main__":
    main()

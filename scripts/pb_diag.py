"""press_button: does the decoder USE the memory where it matters? Slot-0 (policy) action loss at the decision frames
(end of each press's up segment +-2, from the released annotations; diagnostic only) vs elsewhere, with the run's
own memory mu_t, another episode's mu (same t), and the dataset-mean memory. Training demos (fit cache).

    pixi run python scripts/pb_diag.py --ckpt outputs/pb_mem/pb_r0_s0/final.pt --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pb_mem import PBData, load_ckpt  # noqa: E402
from pb_probe import FIT_ANN, labels, teacher_mu  # noqa: E402


@torch.no_grad()
def slot0(model, D, mem):
    """per-frame slot-0 loss (N,) with memory mem (N, d_mem): chunk a_t..a_{t+H-1} from m_t and o_t."""
    out = torch.zeros(len(D.act), device=D.dev)
    for s in range(0, len(D.act), 4096):
        r = torch.arange(s, min(len(D.act), s + 4096), device=D.dev)
        with torch.autocast("cuda", torch.bfloat16):
            e = model.dec.view(D.x[r], D.q[r])[0]
            pred = model.dec(model.read(mem[r]), e[:, None], torch.ones(len(r), dtype=torch.long, device=D.dev))
        pred = pred[:, 0].float()                                         # (n, H, 14)
        H = pred.shape[1]
        ep = np.searchsorted(D.ends, r.cpu().numpy(), side="right")
        end = torch.tensor(D.ends[ep], device=D.dev)
        idx = r[:, None] + torch.arange(H, device=D.dev)[None]
        v = idx < end[:, None]
        tgt = D.act[idx.clamp(max=len(D.act) - 1)]
        out[r] = (((pred - tgt) ** 2).mean(-1) * v).sum(1) / v.sum(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data/rmbench/pb50_dino"))
    ap.add_argument("--ann", default=str(FIT_ANN))
    ap.add_argument("--tag", default="fit")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    model, ck = load_ckpt(a.ckpt, a.device)
    D = PBData(a.cache, a.device, stats=ck["stats"])
    _, P, DEC = labels(D, a.cache, a.ann)
    mu = teacher_mu(model, D)
    t_in = np.concatenate([np.arange(n) for n in D.len])
    ep_of = np.repeat(np.arange(D.E), D.len)
    other = np.array([D.starts[(e + 1) % D.E] + min(t, D.len[(e + 1) % D.E] - 1) for e, t in zip(ep_of, t_in)])
    rng = np.random.default_rng(0)
    rand_row = np.array([D.starts[e2] + rng.integers(D.len[e2]) for e2 in (ep_of + 1 + rng.integers(D.E - 1, size=len(ep_of))) % D.E])
    back = np.array([D.starts[e] + max(t - 49, 0) for e, t in zip(ep_of, t_in)])   # own memory one press earlier
    res = {}
    for name, m in (("own", mu), ("other_ep", mu[torch.tensor(other, device=a.device)]),
                    ("other_ep_rand_t", mu[torch.tensor(rand_row, device=a.device)]),
                    ("own_49_earlier", mu[torch.tensor(back, device=a.device)]),
                    ("mean", mu.mean(0, keepdim=True).expand_as(mu))):
        l = slot0(model, D, m).cpu().numpy()
        res[name] = dict(all=float(l.mean()), decision=float(l[DEC].mean()), rest=float(l[~DEC].mean()),
                         **{f"phase{i}": float(l[P == i].mean()) for i in range(4)})
        print(name, {k: round(v, 5) for k, v in res[name].items()}, flush=True)
    json.dump(res, open(Path(a.ckpt).with_suffix(f".diag_{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

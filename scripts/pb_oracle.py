"""press_button DIAGNOSTIC (labels used here only, never by the method): how low can the validation policy loss go
if the memory were perfect?

Same decoder as the method (ActDec, slot 0 = policy, rate-limited view at a fixed view_beta), same data, same batches,
but the memory m_t is a privileged embedding of the true task state from the language annotations:
one-hot(r_t presses left on the current button, n1, n2, c1, c2, phase) -> Linear -> d_mem. Trained on the 50 demos,
scored on the validation demos (seeds 4000-4019) with the own oracle memory and with another episode's (random t).

If own << shuffled at the decision frames, the count is worth a lot of policy loss and a learned memory that counts
should show it; if own ~ shuffled, the policy loss is a weak signal of the count and the sim eval must decide.

    pixi run python scripts/pb_oracle.py --view-beta 8.5e-7 --name oracle_v --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pb_mem import OUT, PBData, act_losses  # noqa: E402
from pb_probe import FIT_ANN, labels  # noqa: E402
from rmbench_mem.pb_model import ActDec  # noqa: E402

VAL_CACHE, VAL_ANN = ROOT / "data/rmbench/pbtest_dino", ROOT / "data/rmbench/pbtest_annotation.json"


def onehots(D, cache, ann, dev):
    Y, P, DEC = labels(D, cache, ann)
    cols = [np.eye(10)[np.clip(Y[k], 0, 9)] for k in ("r", "n1", "n2", "c1", "c2")] + [np.eye(4)[P]]
    return torch.tensor(np.concatenate(cols, 1), dtype=torch.float32, device=dev), P, DEC


@torch.no_grad()
def slot0(dec, D, mem):
    out = torch.zeros(len(D.act), device=D.dev)
    for s in range(0, len(D.act), 4096):
        r = torch.arange(s, min(len(D.act), s + 4096), device=D.dev)
        with torch.autocast("cuda", torch.bfloat16):
            e = dec.view(D.x[r], D.q[r])[0]
            pred = dec(mem[r], e[:, None], torch.ones(len(r), dtype=torch.long, device=D.dev))[:, 0].float()
        H = pred.shape[1]
        ep = np.searchsorted(D.ends, r.cpu().numpy(), side="right")
        end = torch.tensor(D.ends[ep], device=D.dev)
        idx = r[:, None] + torch.arange(H, device=D.dev)[None]
        v = idx < end[:, None]
        tgt = D.act[idx.clamp(max=len(D.act) - 1)]
        out[r] = (((pred - tgt) ** 2).mean(-1) * v).sum(1) / v.sum(1)
    return out


def report(dec, emb, D, Z, P, DEC, seed=0):
    dec.eval(); emb.eval()
    rng = np.random.default_rng(seed)
    ep = np.repeat(np.arange(D.E), D.len)
    other = (ep + 1 + rng.integers(D.E - 1, size=len(ep))) % D.E
    rand_row = torch.tensor([D.starts[e] + rng.integers(D.len[e]) for e in other], device=D.dev)
    res = {}
    with torch.no_grad():
        m = emb(Z)
    # count swap: keep n1, n2, phase; take r, c1, c2 from a random frame of the same episode and phase (phases 1, 2)
    swap = np.arange(len(ep))
    for e in range(D.E):
        for ph in (1, 2):
            idx = np.where((ep == e) & (P == ph))[0]
            if len(idx):
                swap[idx] = rng.choice(idx, len(idx))
    Zc = Z.clone()
    sw = torch.tensor(swap, device=D.dev)
    for lo, hi in ((0, 10), (30, 40), (40, 50)):
        Zc[:, lo:hi] = Z[sw, lo:hi]
    with torch.no_grad():
        mc = emb(Zc)
    for name, mm in (("own", m), ("count_swap", mc), ("other_ep_rand_t", m[rand_row]),
                     ("mean", m.mean(0, keepdim=True).expand_as(m))):
        l = slot0(dec, D, mm).cpu().numpy()
        res[name] = dict(all=float(l.mean()), decision=float(l[DEC].mean()), rest=float(l[~DEC].mean()),
                         **{f"phase{i}": float(l[P == i].mean()) for i in range(4)})
        print(name, {k: round(v, 5) for k, v in res[name].items()}, flush=True)
    dec.train(); emb.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--view-beta", type=float, default=0.0)
    ap.add_argument("--view-bottleneck", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.manual_seed(0)
    nprng = np.random.default_rng(0)
    dev = a.device
    run = OUT / a.name
    run.mkdir(parents=True, exist_ok=True)
    D = PBData(ROOT / "data/rmbench/pb50_dino", dev)
    Z, P, DEC = onehots(D, ROOT / "data/rmbench/pb50_dino", FIT_ANN, dev)
    dec = ActDec(128, 128, 4, 2, 640, a.horizon, "patch", bottleneck=a.view_bottleneck).to(dev)
    emb = nn.Linear(Z.shape[1], 128).to(dev)
    model = SimpleNamespace(dec=dec)
    opt = torch.optim.AdamW(list(dec.parameters()) + list(emb.parameters()), lr=a.lr, weight_decay=1e-4)
    for step in range(a.steps):
        w = min(1.0, (step + 1) / 1000) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = a.lr * w
        eps = nprng.choice(D.E, 4, replace=False)
        with torch.autocast("cuda", torch.bfloat16):
            x, q, act, length, rows = D.episodes(eps)
            m = emb(Z[rows])
            anchors = [(j, int(t)) for j in range(len(eps)) for t in nprng.integers(0, D.len[eps[j]] - 1, 8)]
            out = act_losses(model, D, m, x, q, rows, length, anchors)
            loss = out["act"].mean() + a.view_beta * out["kl_view"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(dec.parameters()) + list(emb.parameters()), 1.0)
        opt.step()
        if step % 500 == 0:
            print(json.dumps(dict(step=step, act=float(out["act"].mean()), act0=float(out["act0"].mean()),
                                  kl_view=float(out["kl_view"]))), flush=True)
    res = dict(view_beta=a.view_beta, horizon=a.horizon, fit=report(dec, emb, D, Z, P, DEC),
               note="loss = slot-0 MSE of the H standardised future actions, mean over dims and horizon, then frames")
    stats = D.stats()
    del D, Z
    torch.cuda.empty_cache()
    Dv = PBData(VAL_CACHE, dev, stats=stats)                               # validation, fit statistics
    Zv, Pv, DECv = onehots(Dv, VAL_CACHE, VAL_ANN, dev)
    res["val"] = report(dec, emb, Dv, Zv, Pv, DECv)
    json.dump(res, open(run / "oracle.json", "w"), indent=1)


if __name__ == "__main__":
    main()

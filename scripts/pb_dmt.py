"""DMT for the press_button memory (docs/PRESS_BUTTON.md): carry the belief frame by frame with a GRU cell.

    pixi run python scripts/pb_dmt.py --run pb_kl_s0 --stage 06 --device cuda:0

Target = the stage teacher's deterministic belief centre mu_t at every frame of the 50 demos. The updater
b_t = s * GRUCell([g(o_{t-2}), g(o_{t-1}), g(o_t), a_{t-1}], b_{t-1} / s) is unrolled on its own outputs over
sequences of --stitch random episodes back to back (state carried across the joins), loss = MSE to the target.
Writes outputs/pb_mem/<run>/dmt_<stage>/{updater.pt, eval.json}; eval.json: carry error relative to the target's
variance, and the run's frozen decoder read with b (act, act0) next to the teacher-read numbers.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rmbench_mem.pb_model import GRUUpdater  # noqa: E402
from pb_mem import OUT, PBData, act_losses, load_ckpt  # noqa: E402
from pb_probe import teacher_mu  # noqa: E402


def load_updater(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    upd = GRUUpdater(ck["d_mem"]).to(device)
    upd.load_state_dict(ck["updater"])
    return upd.eval()


def seq_batch(D, rows_list):
    """list of row arrays (one stitched sequence each) -> x, q, act, first, valid, idx (padded with the last row)."""
    L = np.array([len(r) for r in rows_list]); T = int(L.max())
    idx = torch.tensor(np.stack([np.r_[r, np.full(T - len(r), r[-1])] for r in rows_list]), device=D.dev)
    first = torch.zeros(len(rows_list), T, dtype=torch.bool, device=D.dev)
    for i, r in enumerate(rows_list):
        st = np.isin(r, D.starts)                                         # an episode starts at this row
        first[i, :len(r)] = torch.from_numpy(st).to(D.dev)
    valid = torch.arange(T, device=D.dev)[None] < torch.tensor(L, device=D.dev)[:, None]
    return D.x[idx], D.q[idx], D.act[idx], first, valid, idx


@torch.no_grad()
def carried(upd, D, eps=None):
    upd.eval()
    eps = np.arange(D.E) if eps is None else np.asarray(eps)
    out = torch.zeros(len(D.act), upd.s.shape[0], device=D.dev)
    for i in range(0, len(eps), 8):
        ch = eps[i:i + 8]
        x, q, a, first, _, _ = seq_batch(D, [np.arange(D.starts[e], D.ends[e]) for e in ch])
        with torch.autocast("cuda", torch.bfloat16):
            b = upd.run(x, q, a, first).float()
        for j, e in enumerate(ch):
            out[D.starts[e]:D.ends[e]] = b[j, :D.len[e]]
    return out


@torch.no_grad()
def decoder_read(model, D, flat, every=8):
    """the run's decoder read with a given per-frame memory (N, d_mem) -> act, act0."""
    acts, act0s = [], []
    for i in range(0, D.E, 4):
        eps = list(range(i, min(D.E, i + 4)))
        with torch.autocast("cuda", torch.bfloat16):
            x, q, a, length, rows = D.episodes(eps)
            m = model.read(flat[rows])
            an = [(j, t) for j, e in enumerate(eps) for t in range(0, int(D.len[e]) - 1, every)]
            for s in range(0, len(an), 48):
                o = act_losses(model, D, m, x, q, rows, length, an[s:s + 48])
                acts.append(o["act"].float()); act0s.append(o["act0"].float())
    return dict(act=float(torch.cat(acts).mean()), act0=float(torch.cat(act0s).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--cache", default=str(ROOT / "data/rmbench/pb50_dino"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--stitch", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device
    path = OUT / a.run / ("final.pt" if a.stage == "final" else f"stage_{a.stage}.pt")
    model, ck = load_ckpt(path, dev)
    D = PBData(a.cache, dev, stats=ck["stats"])
    target = teacher_mu(model, D)
    out_dir = OUT / a.run / f"dmt_{a.stage}"
    out_dir.mkdir(parents=True, exist_ok=True)
    upd = GRUUpdater(target.shape[1]).to(dev)
    upd.s.copy_(1.5 * target.abs().amax(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(upd.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(a.steps):
        seqs = [np.concatenate([np.arange(D.starts[e], D.ends[e]) for e in rng.choice(D.E, a.stitch, replace=False)])
                for _ in range(a.batch)]
        x, q, act, first, valid, idx = seq_batch(D, seqs)
        with torch.autocast("cuda", torch.bfloat16):
            b = upd.run(x, q, act, first).float()
        v = valid.float()
        loss = (((b - target[idx]) ** 2).mean(-1) * v).sum() / v.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(upd.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 250 == 0 or step == a.steps - 1:
            print(json.dumps(dict(step=step, mse=float(loss), sec=round(time.time() - t0))), flush=True)
    torch.save(dict(updater=upd.state_dict(), run=a.run, stage=a.stage, d_mem=target.shape[1]), out_dir / "updater.pt")
    b_all = carried(upd, D)
    tvar = float(target.var(0).sum())
    mse = float(((b_all - target) ** 2).sum(-1).mean())
    ev = dict(run=a.run, stage=a.stage, carry_mse=mse, target_total_var=tvar, rel_mse=mse / max(tvar, 1e-12),
              carried=decoder_read(model, D, b_all), teacher_mu=decoder_read(model, D, target))
    json.dump(ev, open(out_dir / "eval.json", "w"), indent=1)
    print(json.dumps(ev))


if __name__ == "__main__":
    main()

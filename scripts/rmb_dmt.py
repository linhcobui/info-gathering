"""DMT updater for the RMBench memory (docs/RMBENCH_OBSERVE_METHOD.md §5) + label-free stage choice (rule B).

    pixi run python scripts/rmb_dmt.py train --run kl_s0 --stage 13 --device cuda:1
    pixi run python scripts/rmb_dmt.py select --run kl_s0                    # rule B over every carried stage

train: target = the stage teacher's deterministic centre mu_t (256-d) at every frame of all 50 demos; the updater is
unrolled over whole episodes on its own outputs (DMT), 6,000 steps x 16 episodes, one-cycle lr 1e-3. Writes
outputs/rmb_mem/<run>/dmt_<stage>/{updater.pt, b.npy (N, 256), eval.json}; eval.json has the carried memory read by the
run's frozen heads (D, D_dec) and the teacher-read numbers for comparison.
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
from rmbench_mem.model import MemoryModel, Updater  # noqa: E402
from rmb_mem import OUT, Data, validate  # noqa: E402


def run_cache(run):
    """Feature cache the memory run was trained on (config.json --cache; older runs: the 50-demo op_dino)."""
    cfg = json.load(open(OUT / run / "config.json")) if (OUT / run / "config.json").exists() else {}
    return cfg.get("cache", str(ROOT / "data/rmbench/op_dino"))


def load_stage(run, stage, device):
    ck = torch.load(OUT / run / ("final.pt" if stage == "final" else f"stage_{stage}.pt"), map_location=device)
    model = MemoryModel(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


@torch.no_grad()
def teacher_mu(model, D):
    out = torch.zeros(len(D.act), model.gain.shape[0], device=D.dev)
    for i in range(0, D.E, 4):
        eps = list(range(i, min(D.E, i + 4)))
        with torch.autocast("cuda", torch.bfloat16):
            patches, prop, act, length, rows = D.episodes(eps)
            mu, _ = model.memory(patches, prop, act, length)
        for j, e in enumerate(eps):
            out[D.starts[e]:D.ends[e]] = mu[j, :D.len[e]].float()
    return out


def padded(D, eps, flat, device):
    """flat (N, ...) on device -> (B, T, ...) padded with the last real row; + length."""
    L = D.len[eps]
    T = int(L.max())
    rows = torch.tensor(D.starts[eps][:, None] + np.minimum(np.arange(T)[None], L[:, None] - 1), device=device)
    return flat[rows], torch.tensor(L, device=device)


def carried(upd, D, pooled_gpu, eps=None):
    """Unroll the updater over whole episodes -> (N, d_mem) on D.dev."""
    upd.eval()
    eps = np.arange(D.E) if eps is None else np.asarray(eps)
    out = torch.zeros(len(D.act), upd.b0.shape[0], device=D.dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(eps), 16):
            ch = eps[i:i + 16]
            pz, L = padded(D, ch, pooled_gpu, D.dev)
            q, _ = padded(D, ch, D.q, D.dev)
            a, _ = padded(D, ch, D.act, D.dev)
            b = upd.unroll(upd.encode(pz, q), a).float()
            for j, e in enumerate(ch):
                out[D.starts[e]:D.ends[e]] = b[j, :D.len[e]]
    return out


def train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device
    D = Data(run_cache(a.run), dev, lazy=True)
    model = load_stage(a.run, a.stage, dev)
    target = teacher_mu(model, D)
    pooled = D.pooled.to(dev)
    out_dir = OUT / a.run / f"dmt_{a.stage}"
    out_dir.mkdir(parents=True, exist_ok=True)
    upd = Updater(d_mem=target.shape[1]).to(dev)
    opt = torch.optim.AdamW(upd.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    t0 = time.time()
    for step in range(a.steps):
        eps = rng.choice(D.E, a.eps_per_batch, replace=False)
        with torch.autocast("cuda", torch.bfloat16):
            pz, L = padded(D, eps, pooled, dev)
            q, _ = padded(D, eps, D.q, dev)
            act, _ = padded(D, eps, D.act, dev)
            tg, _ = padded(D, eps, target, dev)
            b = upd.unroll(upd.encode(pz, q), act).float()
        valid = (torch.arange(b.shape[1], device=dev)[None] < L[:, None]).float()
        loss = (((b - tg) ** 2).mean(-1) * valid).sum() / valid.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(upd.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == a.steps - 1:
            print(json.dumps(dict(step=step, mse=float(loss), sec=round(time.time() - t0))), flush=True)
    b_all = carried(upd, D, pooled)
    tvar = float(target.var(0).sum())
    mse = float(((b_all - target) ** 2).sum(-1).mean())
    torch.save(dict(updater=upd.state_dict(), run=a.run, stage=a.stage, d_mem=target.shape[1]), out_dir / "updater.pt")
    np.save(out_dir / "b.npy", b_all.cpu().numpy().astype(np.float32))
    np.save(out_dir / "mu.npy", target.cpu().numpy().astype(np.float32))
    del pooled, opt
    torch.cuda.empty_cache()

    def over(mu, lv, chunk):
        bb, _ = padded(D, np.asarray(chunk), b_all, dev)
        return bb[:, :mu.shape[1]]

    v_car = validate(model, D, mem_override=over)
    v_mu = validate(model, D, mem_override=lambda mu, lv, c: mu)
    ev = dict(run=a.run, stage=a.stage, carry_mse=mse, target_total_var=tvar, rel_mse=mse / max(tvar, 1e-12),
              carried=v_car, teacher_mu=v_mu)
    json.dump(ev, open(out_dir / "eval.json", "w"), indent=1)
    print(json.dumps(ev))


def select(a):
    """Rule B: most compressed stage whose carried D_dec <= halfway from the start memory's D_dec (stage m1, teacher
    mu read) to the memoryless level (last stage, teacher mu read)."""
    run = OUT / a.run
    ev = {p.parent.name[4:]: json.load(open(p)) for p in sorted(run.glob("dmt_*/eval.json"))}
    start, last = ev["m1"]["teacher_mu"]["D_dec"], ev[max(k for k in ev if k != "m1")]["teacher_mu"]["D_dec"]
    thr = start + 0.5 * (last - start)
    rows, pick = [], None
    for k in sorted(ev, key=lambda s: -1 if s == "m1" else int(s)):
        c = ev[k]["carried"]["D_dec"]
        rows.append(dict(stage=k, carried_D_dec=c, teacher_D_dec=ev[k]["teacher_mu"]["D_dec"],
                         carried_D=ev[k]["carried"]["D"], rel_mse=ev[k]["rel_mse"], ok=c <= thr))
        if c <= thr:
            pick = k
    out = dict(start_D_dec=start, memoryless_D_dec=last, threshold=thr, pick=pick, stages=rows)
    json.dump(out, open(run / "select.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "select"])
    p.add_argument("--run", required=True)
    p.add_argument("--stage", default="13")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--eps-per-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    a = p.parse_args()
    train(a) if a.cmd == "train" else select(a)

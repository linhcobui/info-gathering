"""Stage 1 of the PER-FRAME recurrent student (docs/ABLATIONS.md §10, "BPTT through all time", 2026-11-14): distil the
P_txt event encoder f_z into FrameRecurrentStudent, which updates z at every frame with a learned write weight w_t.

    pixi run python scripts/train_recurrent_student_frame.py --device cuda:1

Teacher memory at frame t of an episode: zstar(t) = f_z(events written at or before t) (piecewise constant: it jumps
at the write frames and stays put in between). One-step, teacher-forced loss (SMT-style, no unroll):
    || f_u(zstar(t-1), o_t) - zstar(t) ||^2 / 512,     zstar(-1) = the empty-log memory
so the student must keep z unchanged on quiet frames (w_t -> 0) and apply the event update at write frames.
Batches mix --event-frac write frames with uniformly drawn frames. Initialised from the per-event stage-1 student.
Segment loss (--seg-weight > 0): free-running rollouts of --seg-len frames starting from the teacher's memory at a
random frame, matched to zstar along the whole segment (BPTT through the segment). One-step training alone leaves
small per-frame errors that pile up over ~950 frames.

Every --eval-every steps, on held-out episodes 4500-4999 (all frames, free-running from frame 0):
    one_step_event / one_step_quiet  the loss above at write frames / at all other frames
    rollout       free-running error averaged over every frame;  rollout_last  at the last frame of each episode
    w_event / w_quiet  mean write weight at write frames / other frames
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train_recurrent_student import load_teacher, teacher_inputs, teacher_memories  # noqa: E402
from world_model.models.sd3fm.recurrent_student import CTX, frame_obs, frame_student_from_dir  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher-run", default="logdir/sd3fm/dcv3red_sd3fm_ptxt_s0")
    p.add_argument("--teacher-ckpt", default="final_ema.pt")
    p.add_argument("--init", default="logdir/recurrent_student/dcv3red_fu_distill_s0/model.pt")
    p.add_argument("--out", default="logdir/recurrent_student/dcv3red_fu_frame_distill_s0")
    p.add_argument("--n-train", type=int, default=4500)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--event-frac", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seg-weight", type=float, default=1.0)
    p.add_argument("--seg-len", type=int, default=128)
    p.add_argument("--seg-batch", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-eps", type=int, default=500)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    enc, tcfg = load_teacher(a.teacher_run, a.teacher_ckpt, dev)
    events_path = ROOT / tcfg["events"]["path"]
    d = np.load(events_path)
    frame, cls, ep_ptr = d["frame"].astype(np.int64), d["cls"].astype(np.int64), d["ep_ptr"].astype(np.int64)
    cache = zarr.open_group(str(ROOT / tcfg["data"]["cache"]), mode="r")
    ends = cache["episode_ends"][:].astype(np.int64)
    starts = np.r_[0, ends[:-1]]
    n_ep = len(ends)
    lengths = np.diff(ep_ptr)
    n_max = int(tcfg["events"]["n_max"])
    table = np.zeros((n_ep, n_max), np.int64)
    for e in range(n_ep):
        table[e, :lengths[e]] = cls[ep_ptr[e]:ep_ptr[e + 1]]
    Z, pre_ptr = teacher_memories(enc, table, lengths, dev, ev_lat=teacher_inputs(tcfg, cache, frame, ep_ptr, ends))
    Zd = Z.to(dev)
    # per global frame: row of zstar(t) = pre_ptr[e] + (# events written at or before t)
    N = int(ends[-1])
    zrow = np.zeros(N, np.int64)
    ep_of = np.zeros(N, np.int64)
    is_evt = np.zeros(N, bool)
    for e in range(n_ep):
        f = frame[ep_ptr[e]:ep_ptr[e + 1]]
        T = ends[e] - starts[e]
        zrow[starts[e]:ends[e]] = pre_ptr[e] + np.searchsorted(f, np.arange(T), side="right")
        ep_of[starts[e]:ends[e]] = e
        is_evt[starts[e] + f] = True
    prevrow = np.where(np.isin(np.arange(N), starts), -1, np.r_[0, zrow[:-1]])        # -1: before frame 0 = empty
    prevrow = np.where(prevrow < 0, pre_ptr[ep_of], prevrow)                           # empty-log row of that episode
    print(f"teacher memories ready ({time.time() - t0:.0f} s); loading latents ...", flush=True)
    lat = torch.from_numpy(cache["latents"][:]).reshape(N, -1)                         # (N, 1024) fp16, CPU
    act = torch.from_numpy(cache["action"][:].astype(np.float32))

    model, scfg = frame_student_from_dir(ROOT / a.init)
    model = model.to(dev)
    train_frames = np.nonzero(ep_of < a.n_train)[0]
    train_evt = np.nonzero(is_evt & (ep_of < a.n_train))[0]
    print(f"{len(train_frames):,} train frames, {len(train_evt):,} write frames ({time.time() - t0:.0f} s)", flush=True)

    def obs_at(g):
        """standardised student inputs of global frames g (B,) -> (B, 8232)."""
        g = np.asarray(g)
        idx = g[:, None] + np.arange(-CTX + 1, 1)[None]
        s0 = starts[ep_of[g]][:, None]
        pad = idx < s0
        idx = np.where(pad, s0, idx)
        it = torch.from_numpy(idx)
        L = lat[it].to(dev, non_blocking=True).float()
        A = torch.where(torch.from_numpy(pad)[..., None], model.act_mean.cpu(), act[it]).to(dev)
        L = (L - model.lat_mean) / model.lat_std
        A = (A - model.act_mean) / model.act_std
        return torch.cat([L.flatten(1), A.flatten(1)], 1)

    @torch.no_grad()
    def evaluate():
        model.eval()
        val_eps = np.arange(a.n_train, n_ep)[:a.eval_eps]
        se = [0.0, 0]; sq = [0.0, 0]; roll = [0.0, 0]; last = []; we = [0.0, 0]; wq = [0.0, 0]
        for s in range(0, len(val_eps), 16):
            eps = val_eps[s:s + 16]
            T = int((ends[eps] - starts[eps]).max())
            li = np.stack([np.minimum(starts[e] + np.arange(T), ends[e] - 1) for e in eps])
            valid = torch.from_numpy(np.stack([np.arange(T) < ends[e] - starts[e] for e in eps])).to(dev)
            o = frame_obs(model, lat[torch.from_numpy(li)].to(dev), act[torch.from_numpy(li)].to(dev))
            h, logits = model.perceive(o)
            zt = Zd[torch.from_numpy(zrow[li]).to(dev)]                                    # (B, T, D) teacher
            zp_t = Zd[torch.from_numpy(prevrow[li]).to(dev)]
            evt = torch.from_numpy(is_evt[li]).to(dev) & valid
            quiet = valid & ~evt
            one, w = model.frame_step(zp_t, h, logits)                                     # one-step, all frames
            err1 = (one - zt).square().mean(-1)
            se[0] += float(err1[evt].sum()); se[1] += int(evt.sum())
            sq[0] += float(err1[quiet].sum()); sq[1] += int(quiet.sum())
            we[0] += float(w[..., 0][evt].sum()); we[1] += int(evt.sum())
            wq[0] += float(w[..., 0][quiet].sum()); wq[1] += int(quiet.sum())
            z = model.z0.expand(len(eps), -1)
            errs = []
            for t in range(T):
                z, _ = model.frame_step(z, h[:, t], logits[:, t])
                errs.append((z - zt[:, t]).square().mean(-1))
            errs = torch.stack(errs, 1)
            roll[0] += float(errs[valid].sum()); roll[1] += int(valid.sum())
            n = torch.from_numpy(ends[eps] - starts[eps] - 1).to(dev)
            last.append(errs[torch.arange(len(eps), device=dev), n])
        model.train()
        return dict(one_step_event=se[0] / se[1], one_step_quiet=sq[0] / sq[1], rollout=roll[0] / roll[1],
                    rollout_last=float(torch.cat(last).mean()), w_event=we[0] / we[1], w_quiet=wq[0] / wq[1])

    groups = [{"params": [q for q in model.parameters() if q.ndim >= 2], "weight_decay": a.weight_decay},
              {"params": [q for q in model.parameters() if q.ndim < 2], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.99))
    config = dict(args=vars(a), teacher_events=str(events_path.relative_to(ROOT)), cache=tcfg["data"]["cache"],
                  n_max=n_max, n_classes=int(tcfg["events"]["n_classes"]), memory_dim=enc.width, clock="frame",
                  parameters=sum(q.numel() for q in model.parameters()), student_args=scfg["student_args"])
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    m0 = evaluate()
    print(json.dumps(dict(step=0, **{f"val/{k}": v for k, v in m0.items()})), flush=True)
    with (out / "train.jsonl").open("w") as f:
        f.write(json.dumps(dict(step=0, **{f"val/{k}": v for k, v in m0.items()})) + "\n")
    n_evt = int(a.batch * a.event_frac)
    tick = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        g = np.concatenate([rng.choice(train_evt, n_evt), rng.choice(train_frames, a.batch - n_evt)])
        zp, w = model(Zd[torch.from_numpy(prevrow[g]).to(dev)], obs_at(g))
        loss = (zp - Zd[torch.from_numpy(zrow[g]).to(dev)]).square().mean()
        lseg = torch.zeros((), device=dev)
        if a.seg_weight > 0:
            eps = rng.integers(0, a.n_train, a.seg_batch)
            T = ends[eps] - starts[eps]
            ts = rng.integers(0, np.maximum(1, T - a.seg_len))
            gs = (starts[eps] + ts)[:, None] + np.arange(a.seg_len)[None]                 # (B, S) global frames
            gs = np.minimum(gs, (ends[eps] - 1)[:, None])
            o = obs_at(gs.reshape(-1)).reshape(a.seg_batch, a.seg_len, -1)
            h, logits = model.perceive(o)
            z = Zd[torch.from_numpy(prevrow[gs[:, 0]]).to(dev)]
            zt = Zd[torch.from_numpy(zrow[gs]).to(dev)]
            errs = []
            for t in range(a.seg_len):
                z, _ = model.frame_step(z, h[:, t], logits[:, t])
                errs.append((z - zt[:, t]).square().mean(-1))
            lseg = torch.stack(errs, 1).mean()
        total = loss + a.seg_weight * lseg
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        if step % 100 == 0:
            line = dict(step=step, loss=float(loss.detach()), seg_loss=float(lseg.detach()), grad_norm=float(norm), lr=lr,
                        steps_per_s=100 / (time.time() - tick))
            if step % a.eval_every == 0 or step == a.steps:
                line.update({f"val/{k}": v for k, v in evaluate().items()})
                torch.save(dict(model=model.state_dict(), config=config, step=step), out / "model.pt")
            tick = time.time()
            with (out / "train.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
            if step % 1000 == 0 or "val/rollout" in line:
                print(json.dumps(line), flush=True)
    print(f"done: {out / 'model.pt'} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

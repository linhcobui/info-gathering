"""Stage 1 of the recurrent student (docs/ABLATIONS.md §10): distil the P_txt event encoder f_z into a recurrent
updater f_u that works on the per-event clock, SMT-style (Kumar & Isola: one-step supervised memory labels, no unroll).

    pixi run python scripts/train_recurrent_student.py --device cuda:1

Teacher: the frozen encoder of a trained P_txt run (EMA weights, eval mode) gives, for every episode and every log
prefix, zstar_i = f_z(e_1..e_i) (i = 0: empty log). These are exactly the memories the P_txt WM was trained on: a
window whose last context frame is t sees the prefix of events written at or before t.

Student: RecurrentStudent (src/world_model/models/sd3fm/recurrent_student.py), trunk + head initialised from the
event student f_v that wrote the log, z_0 initialised to zstar_0.
Loss (one-step, teacher-forced): mean over events of || f_u(zstar_{i-1}, o_{tau_i}) - zstar_i ||^2 / 512.
--rollout-weight > 0 adds the same error along free-running rollouts of whole logs (BPTT through <= 54 updates).

Train episodes 0-4499, held out 4500-4999. Every --eval-every steps, on held-out episodes:
    one_step     the loss above
    copy         || zstar_{i-1} - zstar_i ||^2 / 512  (memory never updated: what f_u must beat)
    rollout      free-running error over every prefix, starting from z_0 (what the WM will see)
    rollout_last free-running error after the last event of each episode
    spread       mean || zstar - mean(zstar) ||^2 / 512 over all prefixes (scale of the target)
Writes <out>/{model.pt, train.jsonl, config.json, drift.json (rollout error by event index)}.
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
from world_model.models.sd3fm.event_encoder import EventLogEncoder  # noqa: E402
from world_model.models.sd3fm.recurrent_student import EventObs, RecurrentStudent  # noqa: E402


def load_teacher(run, ckpt_name, dev):
    ck = torch.load(ROOT / run / ckpt_name, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    ev = cfg["events"]
    enc = EventLogEncoder(ev["n_classes"], width=cfg["arguments"]["memory_dim"],
                          key_frames=bool(ev.get("key_frames"))).to(dev).eval().requires_grad_(False)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()}
    enc.load_state_dict({k.removeprefix("encoder."): v for k, v in sd.items() if k.startswith("encoder.")})
    return enc, cfg


def event_latents(latents, frame, ep_ptr, starts):
    """P_key-frames teacher: the SD3 latent at every event's write frame -> (n_events, C, h, w) fp16, row = global
    event index (the npz order)."""
    ep = np.repeat(np.arange(len(ep_ptr) - 1), np.diff(ep_ptr))
    g = starts[ep] + frame
    u, inv = np.unique(g, return_inverse=True)
    return torch.from_numpy(latents.get_orthogonal_selection((u,))[inv])


def teacher_inputs(tcfg, cache, frame, ep_ptr, ends):
    """Extra encoder inputs: the event latents for a P_key-frames teacher (key_frames=True), else None."""
    if not tcfg["events"].get("key_frames"):
        return None
    t0 = time.time()
    ev_lat = event_latents(cache["latents"], frame, ep_ptr, np.r_[0, ends[:-1]])
    print(f"key frames: {len(ev_lat):,} event latents ({time.time() - t0:.0f} s)", flush=True)
    return ev_lat


@torch.no_grad()
def teacher_memories(enc, table, lengths, dev, batch=2048, ev_lat=None):
    """zstar for every (episode, prefix length j = 0..n_e); row of (e, j) = pre_ptr[e] + j. ev_lat (P_key-frames):
    (n_events, C, h, w) latents at the write frames, fed to the encoder as `frames` exactly as in training."""
    n_ep, n_max = table.shape
    pre_ptr = np.r_[0, np.cumsum(lengths + 1)]
    ev_ptr = np.r_[0, np.cumsum(lengths)]
    Z = torch.zeros(int(pre_ptr[-1]), enc.width)
    ar = torch.arange(n_max)
    for j in range(int(lengths.max()) + 1):
        eps = np.nonzero(lengths >= j)[0]
        for s in range(0, len(eps), batch):
            e = eps[s:s + batch]
            mask = (ar[None] < j).expand(len(e), -1)
            ev = torch.from_numpy(table[e]) * mask
            fr = None
            if ev_lat is not None:
                rows = (torch.from_numpy(ev_ptr[e])[:, None] + ar[None]).clamp(max=len(ev_lat) - 1) * mask
                fr = (ev_lat[rows].float() * mask[..., None, None, None]).to(dev)
            Z[torch.from_numpy(pre_ptr[e] + j)] = enc(ev.to(dev), mask.to(dev), fr).float().cpu()
    return Z, pre_ptr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher-run", default="logdir/sd3fm/dcv3red_sd3fm_ptxt_s0")
    p.add_argument("--teacher-ckpt", default="final_ema.pt")
    p.add_argument("--student", default="outputs/event_memory/g1_v3red/student/cos_500_100k/model.pt")
    p.add_argument("--out", default="logdir/recurrent_student/dcv3red_fu_distill_s0")
    p.add_argument("--n-train", type=int, default=4500)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=1024, help="events per step (one-step loss)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--rollout-weight", type=float, default=0.0)
    p.add_argument("--rollout-eps", type=int, default=64, help="episodes per step for the rollout loss")
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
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
    n_ep = len(ends)
    lengths = np.diff(ep_ptr)
    n_max = int(tcfg["events"]["n_max"])
    table = np.zeros((n_ep, n_max), np.int64)
    for e in range(n_ep):
        table[e, :lengths[e]] = cls[ep_ptr[e]:ep_ptr[e + 1]]
    Z, pre_ptr = teacher_memories(enc, table, lengths, dev, ev_lat=teacher_inputs(tcfg, cache, frame, ep_ptr, ends))
    print(f"teacher memories: {len(Z):,} prefixes of {n_ep} episodes ({time.time() - t0:.0f} s)", flush=True)

    sck = torch.load(ROOT / a.student, map_location="cpu", weights_only=False)
    model = RecurrentStudent.from_student(sck, memory_dim=enc.width).to(dev)
    with torch.no_grad():
        model.z0.copy_(Z[0].to(dev))                                       # empty log (identical for every episode)
    print("loading latents ...", flush=True)
    lat = torch.from_numpy(cache["latents"][:]).reshape(len(cache["latents"]), -1)   # (N, 1024) fp16
    obs = EventObs(lat, cache["action"][:], ends, frame, ep_ptr, model.act_mean.cpu())
    O = torch.empty(len(frame), model.trunk[0].in_features, dtype=torch.float16, device=dev)
    for s in range(0, len(frame), 8192):
        r = torch.arange(s, min(len(frame), s + 8192))
        l_, a_ = obs.get(r)
        O[r.to(dev)] = model.obs(l_.to(dev), a_.to(dev)).half()
    del lat
    Zd = Z.to(dev)
    ep_of = np.repeat(np.arange(n_ep), lengths)
    j_of = np.arange(len(frame)) - ep_ptr[ep_of]                              # event index within its episode (0-based)
    prev = torch.from_numpy(pre_ptr[ep_of] + j_of).to(dev)                    # row of zstar_{i-1}
    targ = prev + 1                                                           # row of zstar_i
    train_ev = torch.from_numpy(np.nonzero(ep_of < a.n_train)[0]).to(dev)
    val_eps = np.arange(a.n_train, n_ep)
    print(f"{len(frame):,} events ({len(train_ev):,} train); obs on GPU {O.numel() * 2 / 1e9:.2f} GB "
          f"({time.time() - t0:.0f} s)", flush=True)

    def log_batch(eps):
        """padded obs (B, N, D), mask (B, N), teacher z (B, N+1, 512) for whole episodes."""
        n = int(lengths[eps].max())
        ar = np.arange(n)
        mask = ar[None] < lengths[eps][:, None]
        rows = np.where(mask, ep_ptr[eps][:, None] + ar[None], 0)
        zrows = pre_ptr[eps][:, None] + np.minimum(np.arange(n + 1)[None], lengths[eps][:, None])
        m = torch.from_numpy(mask).to(dev)
        return O[torch.from_numpy(rows).to(dev)].float(), m, Zd[torch.from_numpy(zrows).to(dev)]

    @torch.no_grad()
    def evaluate():
        model.eval()
        val_ev = torch.from_numpy(np.nonzero(ep_of >= a.n_train)[0]).to(dev)
        one, cp = [], []
        for s in range(0, len(val_ev), 8192):
            r = val_ev[s:s + 8192]
            zp, _ = model(Zd[prev[r]], O[r].float())
            one.append((zp - Zd[targ[r]]).square().mean(1))
            cp.append((Zd[prev[r]] - Zd[targ[r]]).square().mean(1))
        roll, last, by_i = [], [], np.zeros((n_max + 1, 2))
        for s in range(0, len(val_eps), 256):
            eps = val_eps[s:s + 256]
            o, m, zt = log_batch(eps)
            err = (model.rollout(o, m) - zt).square().mean(-1)                    # (B, N+1)
            valid = torch.cat([torch.ones_like(m[:, :1]), m], 1)
            roll.append(err[valid])
            last.append(err[torch.arange(len(eps)), torch.from_numpy(lengths[eps]).to(dev)])
            for i in range(err.shape[1]):
                by_i[i] += [float(err[valid[:, i], i].sum()), int(valid[:, i].sum())]
        zval = Zd[torch.from_numpy(np.concatenate([np.arange(pre_ptr[e], pre_ptr[e + 1]) for e in val_eps])).to(dev)]
        model.train()
        return dict(one_step=float(torch.cat(one).mean()), copy=float(torch.cat(cp).mean()),
                    rollout=float(torch.cat(roll).mean()), rollout_last=float(torch.cat(last).mean()),
                    spread=float((zval - zval.mean(0)).square().mean())), \
            [dict(i=i, err=s_ / n_, n=int(n_)) for i, (s_, n_) in enumerate(by_i) if n_ > 0]

    groups = [{"params": [q for q in model.parameters() if q.ndim >= 2], "weight_decay": a.weight_decay},
              {"params": [q for q in model.parameters() if q.ndim < 2], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.99))
    n_params = sum(q.numel() for q in model.parameters())
    config = dict(args=vars(a), teacher_events=str(events_path.relative_to(ROOT)), cache=tcfg["data"]["cache"],
                  n_max=n_max, n_classes=int(tcfg["events"]["n_classes"]), memory_dim=enc.width,
                  parameters=n_params, student_args=sck["args"])
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    m0, _ = evaluate()
    print(json.dumps(dict(step=0, **{f"val/{k}": v for k, v in m0.items()})), flush=True)
    with (out / "train.jsonl").open("w") as f:
        f.write(json.dumps(dict(step=0, **{f"val/{k}": v for k, v in m0.items()})) + "\n")
    gen = torch.Generator(dev).manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train_eps = np.arange(a.n_train)
    tick = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        r = train_ev[torch.randint(len(train_ev), (a.batch,), device=dev, generator=gen)]
        zp, _ = model(Zd[prev[r]], O[r].float())
        loss = (zp - Zd[targ[r]]).square().mean()
        lroll = torch.zeros((), device=dev)
        if a.rollout_weight > 0:
            o, m, zt = log_batch(rng.choice(train_eps, a.rollout_eps, replace=False))
            valid = torch.cat([torch.ones_like(m[:, :1]), m], 1)
            lroll = (model.rollout(o, m) - zt).square().mean(-1)[valid].mean()
        total = loss + a.rollout_weight * lroll
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        if step % 100 == 0:
            line = dict(step=step, loss=float(loss.detach()), rollout_loss=float(lroll.detach()), grad_norm=float(norm), lr=lr,
                        steps_per_s=100 / (time.time() - tick))
            tick = time.time()
            if step % a.eval_every == 0 or step == a.steps:
                mv, drift = evaluate()
                line.update({f"val/{k}": v for k, v in mv.items()})
                torch.save(dict(model=model.state_dict(), config=config, step=step), out / "model.pt")
                (out / "drift.json").write_text(json.dumps(drift, indent=1))
                tick = time.time()
            with (out / "train.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
            if step % 1000 == 0 or "val/one_step" in line:
                print(json.dumps(line), flush=True)
    print(f"done: {out / 'model.pt'} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

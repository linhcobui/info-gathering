"""Goal-conditioned behaviour cloning on OGBar v5 with the carried belief b (user 2026-12-04: "real fast demo of an agent
info-gathering and putting the bar into the slot").

    OGBAR_VER=v5 pixi run python scripts/gcbc_og.py train --name gcbc_b --memory-key smt_z/ogpost5_a4rr_infomix_b8_s0
    OGBAR_VER=v5 pixi run python scripts/gcbc_og.py train --name gcbc_nob --no-b
    MUJOCO_GL=egl OGBAR_VER=v5 pixi run python scripts/gcbc_og.py rollout --name gcbc_b --episodes 50

Policy pi(a_t-5 .. a_t+19 | x_t-7 .. x_t, g, b_t, p_t), all at 20 Hz (v2, user 2026-12-04: + proprio, 5 past + 20
future actions, EMA 0.9999, AdamW wd 1e-4, 5 % warm-up + cosine; v1 = 8 future actions, no proprio, no EMA):
  x      SD3-VAE latents (16 x 8 x 8) of the last 8 frames (frame t = state before action t; clamped at episode start)
  g      SD3 latent of the goal frame
  b_t    carried belief (8 numbers) of the frozen DMT updater (raw frame t holds the b of k5 step floor(t / 5), which has
         seen raw frames 0, 5, .., <= t); --no-b: b = 0 (ablation)
  p_t    proprio of frame t (effector xyz, yaw, gripper opening; store key `proprio`)
  a      25 raw actions (5 each: dx, dy, dz, dyaw, gripper in [-1, 1]): the 5 past ones are predicted as well (not given,
         Diffusion-Policy style), only the 20 future ones are executed
Flow matching on the 25 x 5 action chunk: a_tau = (1 - tau) eps + tau a, eps ~ N(0, I), tau ~ U(0, 1); the transformer
predicts the velocity a - eps (squared error); sampling = 10 Euler steps from noise.
Goals (user): 60 % hindsight = frame t + D of the same episode, D ~ U(15, end - t); 40 % seated = the first seated frame
of the episode's next SLIDE-IN seat after t (seats from smashes / slide-outs are excluded), (episode, t) drawn from the
frames before such a seat. Training episodes 0-4499. Rollout: goal = a fixed seated frame from a training episode; new
bars (env seeds 10^6 + i, random mass split); b updated online every 5 frames by the same updater; 20 actions executed
per policy call (EMA weights); score = seated at any step (env `success`), steps to first seat, lifts before it.
"""
import os
OGV = os.environ.get("OGBAR_VER", "v5")
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "rollout", "cache_b", "finetune"])
p.add_argument("--name", required=True)
p.add_argument("--memory-key", default="smt_z/ogpost5_a4rr_infomix_b8_s0")
p.add_argument("--no-b", action="store_true")
p.add_argument("--priv-com", action="store_true", help="privileged ceiling (user 2026-12-04): b := the TRUE CoM offset "
               "c (bar frame, / 12.6 cm) in dim 0, zeros elsewhere, at every frame (base, fine-tune and rollout)")
p.add_argument("--cache", default=f"data/cache/ogbar_{OGV}_train_sd3_64px.zarr")
p.add_argument("--store", default=f"data/ogbar_{OGV}_train.zarr")
p.add_argument("--steps", type=int, default=40000)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--p-seated", type=float, default=0.4)
p.add_argument("--d", type=int, default=384)
p.add_argument("--depth", type=int, default=6)
p.add_argument("--device", default="cuda:0")
p.add_argument("--episodes", type=int, default=50, help="rollout: number of new bars")
p.add_argument("--max-steps", type=int, default=1000, help="rollout: raw steps per episode")
p.add_argument("--start", choices=["random", "slot"], default="random",
               help="rollout: random = the store's start poses; slot = bar on the floor right in front of the slot, "
                    "parallel to it (side-on to the camera), yaw 0 or pi by seed (user 2026-12-04)")
p.add_argument("--seed-base", type=int, default=10 ** 6, help="rollout: bar i uses env seed seed_base + i (and torch seed)")
p.add_argument("--freeze-b", action="store_true", help="rollout control: b is never updated after t = 0 (same weights, "
               "b carries no evidence)")
p.add_argument("--tag", default="", help="rollout: suffix for rollout_<tag>.jsonl / videos_<tag>")
p.add_argument("--video-seconds", type=int, default=10, help="rollout: every video is sped up / subsampled to this length (user)")
p.add_argument("--videos", type=int, default=1000, help="rollout: save 512 px mp4 of the first N episodes")
p.add_argument("--init", default=None, help="finetune: base run under outputs/gcbc (its EMA weights + stats)")
p.add_argument("--ins-store", default="data/ogbar_v5_insert.zarr", help="finetune / cache_b: insert demos")
p.add_argument("--ins-cache", default="data/cache/ogbar_v5_insert_sd3_64px.zarr")
p.add_argument("--after-lift", type=int, default=10, help="finetune: t >= first lift onset + this (frames)")
p.add_argument("--ckpt-every", type=int, default=500)
p.add_argument("--ckpt", default="policy.pt", help="rollout: checkpoint file in outputs/gcbc/<name>")
p.add_argument("--goal-from", choices=["train", "insert"], default="train",
               help="rollout: insert = seated frame of an insert demo with the same start yaw (0 / pi)")
p.add_argument("--updater", default="outputs/com_post/ogpost5_a4rr_infomix_b8_s0/updater.pt")
a = p.parse_args()
dev = torch.device(a.device)
OUT = ROOT / "outputs/gcbc" / a.name
H, P_ACT, F_ACT, A = 8, 5, 20, 5             # history frames, past + future actions in the chunk, action dim
T_ACT = P_ACT + F_ACT                        # chunk = a_t-5 .. a_t+19 (the 5 past ones are predicted too, not given)


# ------------------------------------------------------------------ model
class Policy(nn.Module):
    def __init__(s, d, depth, bdim):
        super().__init__()
        s.patch = nn.Linear(16 * 4, d)                                   # 2 x 2 patches of the 16 x 8 x 8 latent
        s.pos = nn.Parameter(torch.randn(16, d) * 0.02)                  # spatial position (16 patches)
        s.when = nn.Parameter(torch.randn(H + 1, d) * 0.02)              # frame t-7 .. t, and the goal
        s.b_in = nn.Linear(bdim, d)
        s.p_in = nn.Linear(A, d)                                          # proprio of frame t (xyz, yaw, gripper opening)
        s.a_in = nn.Linear(A, d)
        s.a_pos = nn.Parameter(torch.randn(T_ACT, d) * 0.02)
        s.tau = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, d // 64, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        s.tr = nn.TransformerEncoder(layer, depth)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, A))
        nn.init.zeros_(s.out[1].weight); nn.init.zeros_(s.out[1].bias)

    @staticmethod
    def patches(x):                                                       # (..., 16, 8, 8) -> (..., 16, 64)
        sh = x.shape[:-3]
        x = x.reshape(-1, 16, 4, 2, 4, 2).permute(0, 2, 4, 1, 3, 5).reshape(-1, 16, 64)
        return x.reshape(*sh, 16, 64)

    def forward(s, frames, goal, b, prop, a_tau, tau):
        B = frames.shape[0]
        ctx = torch.cat([frames, goal[:, None]], 1)                       # (B, H+1, 16, 8, 8)
        tok = s.patch(s.patches(ctx)) + s.pos + s.when[:, None]           # (B, H+1, 16, d)
        half = torch.arange(32, device=tau.device)
        f = tau[:, None] * 1000 * torch.exp(-math.log(10000) * half / 32)
        te = s.tau(torch.cat([f.sin(), f.cos()], -1))                     # (B, d)
        act = s.a_in(a_tau) + s.a_pos + te[:, None]
        seq = torch.cat([tok.reshape(B, -1, tok.shape[-1]), s.b_in(b)[:, None], s.p_in(prop)[:, None], te[:, None], act], 1)
        return s.out(s.tr(seq)[:, -T_ACT:])

    @torch.no_grad()
    def sample(s, frames, goal, b, prop, n_steps=10):
        x = torch.randn(frames.shape[0], T_ACT, A, device=frames.device)
        for i in range(n_steps):
            tau = torch.full((frames.shape[0],), i / n_steps, device=frames.device)
            x = x + s(frames, goal, b, prop, x, tau) / n_steps
        return x.clamp(-1, 1)


# ------------------------------------------------------------------ data
def load_data():
    g = zarr.open_group(ROOT / a.cache, mode="r"); st = zarr.open_group(ROOT / a.store, mode="r")
    ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
    print("loading latents", flush=True); t0 = time.time()
    lat = torch.from_numpy(g["latents"][:])                               # fp16, ~10 GB
    act = torch.from_numpy(g["action"][:].astype(np.float32))
    prop = torch.from_numpy(st["proprio"][:].astype(np.float32))
    bb = torch.zeros(len(act), 8) if a.no_b else torch.from_numpy(g[a.memory_key][:].astype(np.float32))
    if a.priv_com:
        bb = priv_feature(st["com_offset"][:])
    succ = st["success"][:].astype(bool); seg = st["segment_type"][:]; names = list(st.attrs["play_segments"])
    on = np.where(succ & ~np.r_[False, succ[:-1]])[0]                     # seat onsets
    on = on[np.array([names[seg[i]] == "slide_in" for i in on], bool)] if len(on) else on
    print(f"loaded in {time.time() - t0:.0f} s; slide-in seat onsets {len(on)}", flush=True)
    return dict(lat=lat, act=act, prop=prop, b=bb, ends=ends, starts=starts, seats=on)


def priv_feature(c):
    """True CoM offset c (m, bar frame) -> 8-d stand-in for b: c / 0.126 in dim 0, zeros elsewhere."""
    out = torch.zeros(len(c), 8); out[:, 0] = torch.from_numpy(np.asarray(c, np.float32) / 0.126)
    return out


def stats(D, tr_eps):
    rows = np.concatenate([np.arange(D["starts"][e], D["ends"][e], 97) for e in tr_eps[:2000]])
    x = D["lat"][rows].float()
    bm, bs = D["b"][rows].mean(0), D["b"][rows].std(0) + 1e-6
    pm, ps = D["prop"][rows].mean(0), D["prop"][rows].std(0) + 1e-6
    return dict(lat_mean=x.mean((0, 2, 3)), lat_std=x.std((0, 2, 3)), b_mean=bm, b_std=bs, p_mean=pm, p_std=ps)


def batch(D, S, tr_eps, rng, B):
    starts, ends = D["starts"], D["ends"]
    n_seat = int((rng.random(B) < a.p_seated).sum())
    # seated mode: (episode, t) before a slide-in seat, goal = that seat's first seated frame
    seats = D["seat_tr"]; pick = seats[rng.integers(0, len(seats), n_seat)]
    ep_s = np.searchsorted(ends, pick, side="right")
    prev = np.maximum(starts[ep_s], D["prev_seat_tr"][np.searchsorted(seats, pick)])
    t_s = prev + (rng.random(n_seat) * (pick - prev)).astype(np.int64)
    # hindsight mode: t anywhere with >= 15 frames left, goal = frame t + D, D ~ U(15, end - 1 - t)
    n_h = B - n_seat
    ep_h = tr_eps[rng.integers(0, len(tr_eps), n_h)]
    L = ends[ep_h] - starts[ep_h]
    t_h = starts[ep_h] + (rng.random(n_h) * (L - 16)).astype(np.int64)
    g_h = t_h + 15 + (rng.random(n_h) * (ends[ep_h] - 1 - (t_h + 15) + 1)).astype(np.int64)
    return assemble(D, S, np.r_[t_s, t_h], np.r_[pick, g_h], np.r_[ep_s, ep_h])


def assemble(D, S, t, gi, ep):
    """Batch tensors for frames t (global index), goal frames gi, episodes ep."""
    starts, ends = D["starts"], D["ends"]
    hist = np.maximum(t[:, None] - np.arange(H - 1, -1, -1)[None], starts[ep][:, None])
    ci = t[:, None] + np.arange(-P_ACT, F_ACT)[None]                     # a_t-5 .. a_t+19
    fut = np.clip(ci, starts[ep][:, None], ends[ep][:, None] - 1)
    valid = torch.from_numpy((ci >= starts[ep][:, None]) & (ci < ends[ep][:, None])).float()
    norm = lambda x: (x.float() - S["lat_mean"].view(16, 1, 1)) / S["lat_std"].view(16, 1, 1)
    frames = norm(D["lat"][torch.from_numpy(hist)])
    goal = norm(D["lat"][torch.from_numpy(gi)])
    bt = (D["b"][torch.from_numpy(t)] - S["b_mean"]) / S["b_std"]
    pt = (D["prop"][torch.from_numpy(t)] - S["p_mean"]) / S["p_std"]
    acts = D["act"][torch.from_numpy(fut)]
    return [v.to(dev, non_blocking=True) for v in (frames, goal, bt, pt, acts, valid)]


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    D = load_data()
    tr_eps = np.arange(4500)
    tr_eps = tr_eps[(D["ends"][tr_eps] - D["starts"][tr_eps]) > 40]              # room for t and a goal >= 15 ahead
    s_tr = D["seats"][D["seats"] < D["ends"][4499]]
    D["seat_tr"] = s_tr
    # previous seat (or episode start) before each seat, so t is drawn after the previous seat of the same episode
    ep_of = np.searchsorted(D["ends"], s_tr, side="right")
    prev = np.r_[-1, s_tr[:-1]]; same = np.r_[False, ep_of[1:] == ep_of[:-1]]
    D["prev_seat_tr"] = np.where(same, prev + 1, D["starts"][ep_of])
    S = stats(D, tr_eps)
    torch.save(S, OUT / "stats.pt")
    net = Policy(a.d, a.depth, 8).to(dev)
    print(f"policy {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M params; seated-goal seats {len(s_tr)}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = int(0.05 * a.steps)                                            # 5 % linear warm-up, then cosine to 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else
                                              0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, a.steps - warm))))
    ema = Policy(a.d, a.depth, 8).to(dev); ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
    rng = np.random.default_rng(0); log = open(OUT / "train.jsonl", "a"); t0 = time.time()
    for step in range(1, a.steps + 1):
        frames, goal, bt, pt, acts, valid = batch(D, S, tr_eps, rng, a.batch)
        eps = torch.randn_like(acts); tau = torch.rand(len(acts), device=dev)
        a_tau = (1 - tau[:, None, None]) * eps + tau[:, None, None] * acts
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(frames, goal, bt, pt, a_tau, tau)
        loss = (((v.float() - (acts - eps)) ** 2).mean(-1) * valid).sum() / valid.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        dec = min(a.ema, (1 + step) / (10 + step))                         # EMA of the weights (warm-started)
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - dec)
        if step % 500 == 0 or step == 1:
            r = dict(step=step, loss=round(loss.item(), 5), s=round(time.time() - t0)); print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n"); log.flush()
        if step % 10000 == 0 or step == a.steps:
            torch.save(dict(model=net.state_dict(), ema=ema.state_dict(), step=step, args=vars(a)), OUT / "policy.pt")


# ------------------------------------------------------------------ insert demos: carried b + fine-tuning
def grasp_onsets(gr, hold=10):
    """Debounced lift onsets (both pads on, bar off the floor, held >= hold frames; contacts flicker)."""
    out, run, was, held = [], 0, False, False
    for i, x in enumerate(gr):
        run = run + 1 if x == was else 1; was = x
        if run == hold and x != held:
            held = x
            if x:
                out.append(i - hold + 1)
    return out


def cache_b():
    """Carried b of the frozen DMT updater on every frame of the insert demos -> <ins-cache>/b/<updater run>."""
    upd = load_updater(torch.load(ROOT / a.updater, map_location="cpu", weights_only=False))
    g = zarr.open_group(ROOT / a.ins_cache, mode="a"); st = zarr.open_group(ROOT / a.ins_store, mode="r")
    E = g["episode_ends"][:]; S0 = np.r_[0, E[:-1]]; act = st["action"][:].astype(np.float32)
    out = np.zeros((len(act), 8), np.float32)
    for s, e in zip(S0, E):
        lat = torch.from_numpy(g["latents"][s:e:5]).to(dev).float()
        enc = upd["enc"](lat)                                         # k5 frames 0, 5, 10, ..
        b = upd["b0"].clone()
        for j in range(len(enc)):
            e3 = [enc[max(0, j - 2)], enc[max(0, j - 1)], enc[j]]
            ap = torch.zeros(25, device=dev) if j == 0 else torch.from_numpy(act[s + 5 * j - 5:s + 5 * j].reshape(-1)).to(dev)
            b = b + upd["f"](torch.cat([b, *e3, ap]))
            out[s + 5 * j:min(e, s + 5 * j + 5)] = b.cpu().numpy()
    key = "b/" + Path(a.updater).parent.name
    g.array(key, out, chunks=(65536, 8), overwrite=True)
    print(f"wrote {key} {out.shape}", flush=True)


def finetune():
    base = ROOT / "outputs/gcbc" / a.init
    ck = torch.load(base / "policy.pt", map_location="cpu", weights_only=False); targs = ck["args"]
    no_b = targs["no_b"]
    OUT.mkdir(parents=True, exist_ok=True)
    S = {k: v for k, v in torch.load(base / "stats.pt").items()}; torch.save(S, OUT / "stats.pt")   # base normalisation
    g = zarr.open_group(ROOT / a.ins_cache, mode="r"); st = zarr.open_group(ROOT / a.ins_store, mode="r")
    ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
    ukey = "b/" + Path(targs.get("updater", a.updater)).parent.name
    D = dict(lat=torch.from_numpy(g["latents"][:]), act=torch.from_numpy(st["action"][:].astype(np.float32)),
             prop=torch.from_numpy(st["proprio"][:].astype(np.float32)), ends=ends, starts=starts)
    D["b"] = torch.zeros(len(D["act"]), 8) if no_b else torch.from_numpy(g[ukey][:].astype(np.float32))
    if targs.get("priv_com"):
        D["b"] = priv_feature(st["com_offset"][:])
    gr = st["pad_contact_l"][:].astype(bool) & st["pad_contact_r"][:].astype(bool) & ~st["bar_floor_contact"][:].astype(bool)
    gr = gr.reshape(len(gr), -1)[:, 0]
    meta = [json.loads(l) for l in open(ROOT / a.ins_store.replace(".zarr", "_episodes.jsonl"))]
    T, G, EP = [], [], []
    for m in meta:
        e = m["episode_index"]
        if not m["seated"]:
            continue
        s0 = starts[e]; seat = s0 + m["t_seat"]
        on = grasp_onsets(gr[s0:seat])
        if not on:
            continue
        lo = s0 + on[0] + a.after_lift                                  # b has seen the bar in the hand for a bit
        T += list(range(lo, seat)); G += [seat] * max(0, seat - lo); EP += [e] * max(0, seat - lo)
    T, G, EP = np.array(T), np.array(G), np.array(EP)
    print(f"finetune from {a.init} (no_b={no_b}, b key {ukey}): {len(set(EP.tolist()))} seated eps, {len(T)} windows", flush=True)
    net = Policy(targs["d"], targs["depth"], 8).to(dev); net.load_state_dict(ck["ema"])
    ema = Policy(targs["d"], targs["depth"], 8).to(dev); ema.load_state_dict(ck["ema"]); ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = max(1, int(0.05 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else
                                              0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, a.steps - warm))))
    args = {**targs, **{k: v for k, v in vars(a).items() if k in ("init", "steps", "lr", "ema", "after_lift", "ins_store")}}
    rng = np.random.default_rng(0); log = open(OUT / "train.jsonl", "a"); t0 = time.time()
    for step in range(1, a.steps + 1):
        i = rng.integers(0, len(T), a.batch)
        frames, goal, bt, pt, acts, valid = assemble(D, S, T[i], G[i], EP[i])
        eps = torch.randn_like(acts); tau = torch.rand(len(acts), device=dev)
        a_tau = (1 - tau[:, None, None]) * eps + tau[:, None, None] * acts
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(frames, goal, bt, pt, a_tau, tau)
        loss = (((v.float() - (acts - eps)) ** 2).mean(-1) * valid).sum() / valid.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - a.ema)
        if step % 100 == 0 or step == 1:
            r = dict(step=step, loss=round(loss.item(), 5), s=round(time.time() - t0)); print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n"); log.flush()
        if step % a.ckpt_every == 0 or step == a.steps:
            ckd = dict(model=net.state_dict(), ema=ema.state_dict(), step=step, args=args)
            torch.save(ckd, OUT / f"policy_{step:05d}.pt"); torch.save(ckd, OUT / "policy.pt")


# ------------------------------------------------------------------ closed loop
def rollout():
    import yaml
    from ogbar.generate import box_mean, get_env, open_video
    from world_model.encoders.sd3_vae import encode_frames, load_vae
    ck = torch.load(OUT / a.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]; no_b = targs["no_b"]
    net = Policy(targs["d"], targs["depth"], 8).to(dev).eval(); net.load_state_dict(ck.get("ema", ck["model"]))   # EMA weights
    S = {k: v.to(dev) for k, v in torch.load(OUT / "stats.pt").items()}
    norm = lambda x: (x.float() - S["lat_mean"].view(16, 1, 1)) / S["lat_std"].view(16, 1, 1)
    vae = load_vae(device=a.device)
    # carried-b updater (scripts/com_post_updater_og.py, same class)
    upd = None
    priv = bool(targs.get("priv_com"))
    if not no_b and not priv:
        uck = torch.load(ROOT / targs["updater"] if "updater" in targs else ROOT / a.updater, map_location="cpu", weights_only=False)
        upd = load_updater(uck)
    # goal: the first seated frame of the first training slide-in seat
    g = zarr.open_group(ROOT / a.cache, mode="r"); st = zarr.open_group(ROOT / a.store, mode="r")
    succ = st["success"][:400000].astype(bool); seg = st["segment_type"][:400000]; names = list(st.attrs["play_segments"])
    on = [i for i in np.where(succ & ~np.r_[False, succ[:-1]])[0] if names[seg[i]] == "slide_in"]
    goal = norm(torch.from_numpy(g["latents"][on[0]])[None].to(dev))
    goals = [goal, goal]                                                  # by start yaw class (0, pi)
    if a.goal_from == "insert":
        gi = zarr.open_group(ROOT / a.ins_cache, mode="r"); E = gi["episode_ends"][:]; S0 = np.r_[0, E[:-1]]
        meta = [json.loads(l) for l in open(ROOT / a.ins_store.replace(".zarr", "_episodes.jsonl"))]
        for k, want in enumerate((0.0, np.pi)):
            m = next(m for m in meta if m["seated"] and abs(math.remainder(m["pose"][2] - want, 2 * np.pi)) < 0.1)
            goals[k] = norm(torch.from_numpy(gi["latents"][S0[m["episode_index"]] + m["t_seat"]])[None].to(dev))
    cfg = yaml.safe_load(open(ROOT / f"configs/data/ogbar_{OGV}.yaml"))
    env = get_env(cfg)
    res = []; vdir = OUT / ("videos" + (f"_{a.tag}" if a.tag else "")); vdir.mkdir(parents=True, exist_ok=True)
    for i in range(a.episodes):
        seed = a.seed_base + i
        torch.manual_seed(seed); np.random.seed(seed % 2 ** 32)          # reproducible policy sampling per bar
        opts = None
        if a.start == "slot":
            u = env.unwrapped
            lo, _ = u.side_region(1)                                   # nearest floor pose in front of the slot
            y = lo[1] + u._bar["half_width"] + 0.005
            opts = dict(bar_pose=(u._slot["x"], y, 0.0 if i % 2 == 0 else np.pi))
        ob, info = env.reset(seed=seed, options=opts)
        video = [] if i < a.videos else None          # every 2nd frame buffered; written as a ~10 s clip at the end
        lats, raw_actions, k5_enc, b = [], [], [], None
        if upd is not None:
            b = upd["b0"].clone()
        seated_at, lifts, lifts_at_seat, was_grasp, held, run, B_trace, lift_log = None, 0, None, False, False, 0, [], []
        inserted_at, ins_run = None, 0
        plan = []
        for t in range(a.max_steps):
            if video is not None and t % 2 == 0:
                video.append(ob)
            x = encode_frames(vae, box_mean(ob, 64)[None])[0].half()
            lats.append(x)
            if upd is not None and t % 5 == 0 and not (a.freeze_b and t > 0):                            # k5 step j = t // 5
                k5_enc.append(upd["enc"](x.float()[None])[0])
                e = k5_enc[-3:]; e = [e[0]] * (3 - len(e)) + e
                ap = torch.zeros(25, device=dev) if t == 0 else torch.tensor(np.concatenate(raw_actions[t - 5:t]), device=dev, dtype=torch.float32)
                b = b + upd["f"](torch.cat([b, e[0], e[1], e[2], ap]))
            if priv:
                b = priv_feature([env.mass.com_offset])[0].to(dev)                  # privileged: the true CoM
            B_trace.append(None if b is None else b.cpu().numpy().tolist())
            if not plan:
                hist = [lats[max(0, t - k)] for k in range(H - 1, -1, -1)]
                fr = norm(torch.stack(hist)[None])
                bt = torch.zeros(1, 8, device=dev) if b is None else ((b - S["b_mean"]) / S["b_std"])[None]
                pr = torch.tensor(np.r_[info["proprio/effector_pos"], info["proprio/effector_yaw"][:1],
                                        info["proprio/gripper_opening"][:1]], device=dev, dtype=torch.float32)
                pr = ((pr - S["p_mean"]) / S["p_std"])[None]
                plan = list(net.sample(fr, goals[i % 2] if a.start == "slot" else goal, bt, pr)[0, P_ACT:].cpu().numpy())      # run the 20 future actions
            act = plan.pop(0)
            raw_actions.append(act)
            ob, _, _, _, info = env.step(act)
            grasp = bool(info["privileged/pad_contact_left"][0] and info["privileged/pad_contact_right"][0]
                         and not info["privileged/bar_floor_contact"][0])                  # lifted
            run = run + 1 if grasp == was_grasp else 1                             # debounced: contacts flicker
            was_grasp = grasp
            if run == 10 and grasp != held:                                        # state held for 0.5 s
                held = grasp
                lifts += int(grasp)
                if grasp:
                    u = env.unwrapped                                               # privileged, logging only
                    gs = float(np.dot(info["proprio/effector_pos"] - u._data.xpos[u._bar_body_id], u.bar_axis_world()))
                    lift_log.append(dict(t=t - 9, max_tilt_deg=0.0, tilt_signed_deg=0.0, grip_s_cm=round(100 * gs, 2)))
                else:
                    lift_log[-1]["t_end"] = t - 9
            if held and lift_log:                                                  # privileged, logging only
                td = math.degrees(info["privileged/bar_tilt"][0])                   # > 0: the bar's +x end is up
                if abs(td) > lift_log[-1]["max_tilt_deg"]:
                    lift_log[-1]["max_tilt_deg"], lift_log[-1]["tilt_signed_deg"] = round(abs(td), 1), round(td, 1)
            if inserted_at is None:                                                 # loose score (user): bar IN the slot
                u = env.unwrapped; c = u.contacts(); sl = u._slot; q = u._data.joint("object_joint_0").qpos[:3]
                tl = abs(math.degrees(info["privileged/bar_tilt"][0]))
                ins = (c["slot"] and not c["floor"] and abs(q[0] - sl["x"]) < 0.015 and -0.012 < q[1] - sl["y"] < 0.06
                       and abs(q[2] - (sl["height"] + u._bar["half_width"])) < 0.01 and tl < 5.0)
                ins_run = ins_run + 1 if ins else 0
                if ins_run == 10:                                                   # in the grooves for 0.5 s
                    inserted_at = t - 8
            if info.get("success") and seated_at is None:
                seated_at, lifts_at_seat = t + 1, lifts
            if seated_at is not None and t + 1 >= seated_at + 40:                   # 2 s after the seat, then stop
                break
        if video is not None:
            import imageio
            keep = np.unique(np.linspace(0, len(video) - 1, min(len(video), 20 * a.video_seconds)).round().astype(int))
            w = imageio.get_writer(str(vdir / f"ep{i:03d}.mp4"), fps=max(1.0, len(keep) / a.video_seconds), codec="libx264",
                                   quality=None, pixelformat="yuv420p", macro_block_size=16, ffmpeg_log_level="error",
                                   ffmpeg_params=["-crf", "23", "-preset", "veryfast", "-threads", "2"])
            for k in keep:
                w.append_data(video[k])
            w.close(); video = None
        r = dict(ep=i, seed=seed, seated=seated_at is not None, seated_at=seated_at, inserted=inserted_at is not None,
                 inserted_at=inserted_at, lifts_before_seat=lifts_at_seat, lifts_total=lifts, lift_log=lift_log,
                 com_offset_cm=round(float(env.mass.com_offset) * 100, 2))
        res.append(r); print(json.dumps(r), flush=True)
        with open(OUT / f"rollout{'_' + a.tag if a.tag else ''}.jsonl", "a") as f:
            f.write(json.dumps({**r, "b_trace": B_trace[::5]}) + "\n")
    sr = np.mean([r["seated"] for r in res])
    print(json.dumps(dict(name=a.name, episodes=len(res), seat_rate=round(float(sr), 3))), flush=True)


def load_updater(uck):
    """Rebuild the DMT updater of scripts/com_post_updater_og.py from its state dict (enc conv + f MLP + b0)."""
    sd = uck["model"]
    enc = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                        nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, 128)).to(dev)
    enc.load_state_dict({k.removeprefix("enc.c."): v for k, v in sd.items() if k.startswith("enc.c.")})
    lm, ls = sd["enc.lm"].to(dev), sd["enc.ls"].to(dev)
    f = nn.Sequential(nn.Linear(8 + 3 * 128 + 25, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 8)).to(dev)
    f.load_state_dict({k.removeprefix("f."): v for k, v in sd.items() if k.startswith("f.")})
    enc.eval(); f.eval()
    return dict(enc=lambda x: enc(((x - lm) / ls).reshape(-1, 16, 8, 8)), f=lambda v: f(v[None])[0], b0=sd["b0"].to(dev).float())


if __name__ == "__main__":
    with torch.no_grad() if a.cmd in ("rollout", "cache_b") else torch.enable_grad():
        dict(train=train, rollout=rollout, cache_b=cache_b, finetune=finetune)[a.cmd]()

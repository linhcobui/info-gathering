"""GCBC v2 on the info-gathering expert (docs/GCBC_MEMORY_PLAN.md, user 2026-12-04): a short-context flow-matching policy
whose only memory is b. Four arms, identical except the memory input (--mem):

  none     b = 0                                                       (floor)
  dmt      carried b of the FROZEN DMT updater ogpost5_a4rr_infomix_b8_s0   (v1-style memory)
  imprint  the same updater, initialised from DMT and trained END TO END with the policy through the action loss
           (IMPRINT stage 2, Wu et al.: no stop-gradient, low memory lr, EMA)                 (the method)
  priv     the TRUE CoM c (c / 12.6 cm in dim 0)                        (ceiling)
  vlmkf    the Keyframe baseline of Workspace Models (arXiv 2609.20820; scripts/keyframe_vlm.py): Qwen3.5-9B (paper: Qwen3-VL-8B) asked a
           yes / no event question every 2 frames, rising edge = key frame, FIFO of 1 (their BalanceBar settings); the key
           frame's latent is stacked into the frame context (frame stacking), b = slot-filled flag. VLM in the loop at
           rollout (scripts/keyframe_vlm_server.sh must be running).

    OGBAR_VER=v5 pixi run python scripts/gcbc_v2.py train --mem imprint --seed 0 --device cuda:0
    MUJOCO_GL=egl OGBAR_VER=v5 pixi run python scripts/gcbc_v2.py rollout --name v2_imprint_s0 --episodes 100 --shard 0
    MUJOCO_GL=egl OGBAR_VER=v5 pixi run python scripts/gcbc_v2.py check_b --name v2_dmt_s0     # offline == online b

Policy pi(a_t-5 .. a_t+19 | x_t-5, x_t, b_t, p_t) (--hist 2; --hist 1: x_t only): SD3 latents (16 x 8 x 8, 2 x 2
patches), b_t (8), proprio p_t (5), flow matching on the 25 x 5 action chunk (10 Euler steps, the 20 future actions are
executed). NO goal image (v1's seat-frame goal showed the gripper at the grip point = a leak of the answer; the task is
always the same slot). b_t at raw frame t = updater state after k5 step floor(t / 5), which has seen raw frames
0, 5, .., <= t and the raw actions before them: b_j = b_{j-1} + f(b_{j-1}, enc x_{5j-10}, enc x_{5j-5}, enc x_{5j},
a_{5j-5 .. 5j-1}) (clamped at the episode start; a = 0 for j = 0), b_{-1} = b0 (learned).

Data: data/ogbar_v5_search.zarr (scripts/generate_ogbar_search.py), seated episodes only, each cut before the expert's
scripted slide-out of the seated bar (load_data); the last 100 seated episodes
are a held-out validation set (offline loss only). Every arm draws the SAME batches: per step 32 episodes x 8 times t
(numpy seed = --seed), and the same flow noise (torch seed = --seed).
Training: 40k steps, AdamW (policy lr 3e-4, updater lr 3e-5, wd 1e-4), 5 % warm-up + cosine, grad clip 1.0, EMA 0.999
(warm-started) on the policy AND the updater; rollouts use the EMA weights of the final checkpoint.
"""
import os
OGV = os.environ.get("OGBAR_VER", "v5")
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import keyframe_vlm as KFV
p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "rollout", "check_b"])
p.add_argument("--name", default=None, help="run dir outputs/gcbc/<name> (train default: v2_<mem>_s<seed>)")
p.add_argument("--mem", choices=["none", "dmt", "imprint", "priv", "keyframes", "vlmkf"], default="none")
p.add_argument("--student", default="outputs/event_memory/g1_ogv4/student/box_500_100k",
               help="keyframes: the OGBar event-writer student (P_key-frames, docs/ABLATIONS.md §9); its event lists for "
                    "this store: <student>/events_ogbar_v5_search_k2_G40.npz (event_memory_student.py label --cache)")
p.add_argument("--kf-labels", default="outputs/keyframe_vlm/ogbar_v5_search",
               help="vlmkf: the Keyframe baseline of Workspace Models (scripts/keyframe_vlm.py): VLM key-frame "
                    "detections on the demos (one ep<e>.json per episode)")
p.add_argument("--hist", type=int, default=2, help="frames of context: 2 = x_t-5, x_t; 1 = x_t")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--store", default="data/ogbar_v5_search.zarr")
p.add_argument("--cache", default="data/cache/ogbar_v5_search_sd3_64px.zarr")
p.add_argument("--updater", default="outputs/com_post/ogpost5_a4rr_infomix_b8_s0/updater.pt")
p.add_argument("--steps", type=int, default=40000)
p.add_argument("--eps-per-batch", type=int, default=32)
p.add_argument("--t-per-ep", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--lr-upd", type=float, default=3e-5)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--n-val", type=int, default=100)
p.add_argument("--n-train", type=int, default=0, help="user 2026-12-07: train on the FIRST n seated expert demos only "
               "(validation = the next --n-val seated demos); 0 = all but the last --n-val")
p.add_argument("--d", type=int, default=384)
p.add_argument("--depth", type=int, default=6)
p.add_argument("--device", default="cuda:0")
# rollout
p.add_argument("--ckpt", default="policy.pt")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--shard", type=int, default=0, help="rollout: bars seed_base + shard .. + episodes - 1")
p.add_argument("--seed-base", type=int, default=3 * 10 ** 6)
p.add_argument("--max-steps", type=int, default=1500)
p.add_argument("--freeze-b", action="store_true", help="rollout control: b never updated after t = 0")
p.add_argument("--videos", type=int, default=10, help="rollout: 10 s mp4 of the first N bars of this shard")
p.add_argument("--tag", default="test")
p.add_argument("--flip", action="store_true", help="rollout test (user 2026-12-05): swap the two hidden end masses "
               "(c -> -c) FLIP_DELAY frames after the first lift's put-down (bar on the floor, not held, not inserted)")
p.add_argument("--prefix", action="store_true", help="rollout test (user 2026-12-05, one-tone turn policies): the scripted expert does the first probe (middle) and the 180 deg spin (grip at the next bisection point, put down at a new random spot, release); memory (b / P_key-frames) records all of it; the policy acts from the release on. The prefix is computed in a twin env and replayed open-loop (deterministic; checked)")
p.add_argument("--after-steps", type=int, default=2000, help="--prefix: policy steps after the handover")
p.add_argument("--flip-delay", type=int, default=15, help="frames after the put-down (the put-down is detected 9 later)")
a = p.parse_args()
dev = torch.device(a.device)
P_ACT, F_ACT, A, K = 5, 20, 5, 5
MD = 8          # memory width: 8 (b, priv, none) or the carried updater's width (e.g. 512 for a KL-anneal z)


def mem_width(mem, updater):
    if mem == "vlmkf":                      # b = which key-frame slots are filled (the frames go into the frame stack)
        return KFV.MAX_EVENTS
    if mem == "keyframes":
        return 512
    if mem in ("dmt", "imprint"):
        sd = torch.load(ROOT / updater, map_location="cpu", weights_only=False)["model"]
        return int((sd["s"] if "s" in sd else sd["b0"]).shape[0])
    return 8


if a.cmd == "train":
    MD = mem_width(a.mem, a.updater)
T_ACT = P_ACT + F_ACT


# ------------------------------------------------------------------ models
class Policy(nn.Module):
    def __init__(s, d, depth, hist, n_kf=0):
        super().__init__()
        s.hist, s.n_kf = hist, n_kf
        s.patch = nn.Linear(16 * 4, d)
        s.pos = nn.Parameter(torch.randn(16, d) * 0.02)
        s.when = nn.Parameter(torch.randn(hist, d) * 0.02)
        s.b_in = nn.Linear(MD, d)
        s.p_in = nn.Linear(A, d)
        s.a_in = nn.Linear(A, d)
        s.a_pos = nn.Parameter(torch.randn(T_ACT, d) * 0.02)
        s.tau = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, d // 64, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        s.tr = nn.TransformerEncoder(layer, depth)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, A))
        nn.init.zeros_(s.out[1].weight); nn.init.zeros_(s.out[1].bias)
        if n_kf:                             # vlmkf: key-frame slots stacked BEFORE the history frames
            s.kf_when = nn.Parameter(torch.randn(n_kf, d) * 0.02)

    @staticmethod
    def patches(x):
        sh = x.shape[:-3]
        x = x.reshape(-1, 16, 4, 2, 4, 2).permute(0, 2, 4, 1, 3, 5).reshape(-1, 16, 64)
        return x.reshape(*sh, 16, 64)

    def forward(s, frames, b, prop, a_tau, tau):
        B = frames.shape[0]
        when = torch.cat([s.kf_when, s.when]) if s.n_kf else s.when
        tok = s.patch(s.patches(frames)) + s.pos + when[:, None]                  # (B, n_kf + hist, 16, d)
        half = torch.arange(32, device=tau.device)
        f = tau[:, None] * 1000 * torch.exp(-math.log(10000) * half / 32)
        te = s.tau(torch.cat([f.sin(), f.cos()], -1))
        act = s.a_in(a_tau) + s.a_pos + te[:, None]
        seq = torch.cat([tok.reshape(B, -1, tok.shape[-1]), s.b_in(b)[:, None], s.p_in(prop)[:, None], te[:, None], act], 1)
        return s.out(s.tr(seq)[:, -T_ACT:])

    @torch.no_grad()
    def sample(s, frames, b, prop, n_steps=10):
        x = torch.randn(frames.shape[0], T_ACT, A, device=frames.device)
        for i in range(n_steps):
            tau = torch.full((frames.shape[0],), i / n_steps, device=frames.device)
            x = x + s(frames, b, prop, x, tau) / n_steps
        return x.clamp(-1, 1)


class Updater(nn.Module):
    """The DMT carried-b updater of scripts/com_post_updater_og.py as a trainable module (same weights / maths as
    gcbc_og.load_updater): b_j = b_{j-1} + f(b_{j-1}, e_{j-2}, e_{j-1}, e_j, a_{5j-5 .. 5j-1})."""
    def __init__(s, sd):
        super().__init__()
        s.enc = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                              nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, 128))
        s.enc.load_state_dict({k.removeprefix("enc.c."): v for k, v in sd.items() if k.startswith("enc.c.")})
        s.gated = "gru.weight_ih" in sd          # GRU-cell updater (com_post_updater_og.py --cell gru): b = s * h, |h| < 1
        if s.gated:
            md = sd["s"].shape[0]
            s.gru = nn.GRUCell(3 * 128 + 25, md)
            s.gru.load_state_dict({k.removeprefix("gru."): v for k, v in sd.items() if k.startswith("gru.")})
            s.register_buffer("s", sd["s"].float().clone())
            s.b0 = nn.Parameter((sd["s"] * torch.tanh(sd["h0"])).float().clone())
        else:
            md = sd["b0"].shape[0]
            s.f = nn.Sequential(nn.Linear(md + 3 * 128 + 25, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, md))
            s.f.load_state_dict({k.removeprefix("f."): v for k, v in sd.items() if k.startswith("f.")})
            s.b0 = nn.Parameter(sd["b0"].float().clone())
        s.register_buffer("lm", sd["enc.lm"].float().clone()); s.register_buffer("ls", sd["enc.ls"].float().clone())

    def encode(s, x):                                       # (..., 16, 8, 8) -> (..., 128)
        sh = x.shape[:-3]
        return s.enc(((x.float().reshape(-1, 16, 8, 8) - s.lm) / s.ls)).reshape(*sh, 128)

    def step(s, b, e3, ap):                                 # b (B, 8), e3 = 3 x (B, 128), ap (B, 25)
        if s.gated:
            with torch.autocast("cuda", enabled=False):
                return s.s * s.gru(torch.cat([*e3, ap], -1).float(), (b.float() / s.s).clamp(-0.999, 0.999))
        return b + s.f(torch.cat([b, *e3, ap], -1))

    def unroll(s, lat, act):
        """lat (B, J, 16, 8, 8) = k5 frames 0, 5, ..; act (B, J, 25) = raw actions 5j-5 .. 5j-1 (zeros at j = 0).
        Returns b (B, J, 8): the state after k5 step j."""
        e = s.encode(lat); B, J = e.shape[:2]
        b = s.b0.expand(B, -1); out = []
        for j in range(J):
            b = s.step(b, (e[:, max(0, j - 2)], e[:, max(0, j - 1)], e[:, j]), act[:, j])
            out.append(b)
        return torch.stack(out, 1)


class KFMem(nn.Module):
    """P_key-frames memory (docs/ABLATIONS.md §3a, the OGBar WM's encoder): the event log written by the student up to
    frame t-1, token i = class embedding + FrameEnc(latent at event i's write frame), 2 bidirectional blocks, RoPE on
    event order -> z_hat (512). Trained from scratch with the policy through the action loss (as in the WM)."""
    def __init__(s, n_classes):
        super().__init__()
        from world_model.models.sd3fm.event_encoder import EventLogEncoder
        s.enc = EventLogEncoder(n_classes, width=512, key_frames=True)

    def forward(s, events, mask, frames):
        return s.enc(events, mask, frames)


def ev_file(cache, ext="npz"):
    """The student's event lists for this cache (event_memory_student.py label --cache <cache>)."""
    return f"events_{Path(cache).name.removesuffix('_sd3_64px.zarr')}_k2_G40.{ext}"


def load_events(D, student):
    """Event lists of the student on this store -> D['ev'] (table (E, n_max) class ids, gframe (E, n_max) global
    write frames, count (N,) events written at or before each frame)."""
    ev = np.load(ROOT / student / ev_file(a.cache))
    fr, cl, ptr = ev["frame"].astype(np.int64), ev["cls"].astype(np.int64), ev["ep_ptr"].astype(np.int64)
    E = len(D["starts"]); assert len(ptr) == E + 1, "event file / store episode count differ"
    n_max = int(np.diff(ptr).max()); table = np.zeros((E, n_max), np.int64); gframe = np.zeros((E, n_max), np.int64)
    count = np.zeros(len(D["act"]), np.int64); ep_of = np.zeros(len(D["act"]), np.int64)
    full_ends = np.r_[D["starts"][1:], len(D["act"])]
    for e in range(E):
        f, c = fr[ptr[e]:ptr[e + 1]], cl[ptr[e]:ptr[e + 1]]
        table[e, :len(c)] = c; gframe[e, :len(f)] = D["starts"][e] + f
        count[D["starts"][e]:full_ends[e]] = np.searchsorted(f, np.arange(full_ends[e] - D["starts"][e]), side="right")
        ep_of[D["starts"][e]:full_ends[e]] = e
    n_cls = len(json.load(open(ROOT / student / ev_file(a.cache, "json")))["classes"]) - 1
    D["ev"] = dict(table=table, gframe=gframe, count=count, ep_of=ep_of, n_max=n_max, n_cls=n_cls)


def kf_inputs(D, S, t):
    """Events written at or before frame t-1 (the policy acts at t before the student has seen a_t) for global frames
    t -> events (B, n), mask (B, n), normalised key-frame latents (B, n, 16, 8, 8), on dev."""
    V = D["ev"]; ep = V["ep_of"][t]
    n = np.where(t > D["starts"][ep], V["count"][np.maximum(t - 1, 0)], 0)
    nm = max(1, int(n.max())); mask = np.arange(nm)[None] < n[:, None]
    evs = V["table"][ep, :nm] * mask; gf = V["gframe"][ep, :nm] * mask
    fr = D["lat"][torch.from_numpy(gf)].to(dev).float()
    fr = (fr - S["lat_mean"].view(16, 1, 1)) / S["lat_std"].view(16, 1, 1)
    return torch.from_numpy(evs).to(dev), torch.from_numpy(mask).to(dev), fr


def n_kf(mem):
    return KFV.MAX_EVENTS if mem == "vlmkf" else 0


def load_vlm_kf(D):
    """VLM key-frame detections (local frame indices) of every train / val episode -> D['vkf'][e]."""
    d = ROOT / a.kf_labels; D["vkf"] = {}
    for e in np.r_[D["tr"], D["val"]]:
        D["vkf"][int(e)] = np.array(json.loads((d / f"ep{e:05d}.json").read_text())["detections"], np.int64)
    # per global frame: the FIFO buffer as global frame indices (N, MAX_EVENTS), -1 = empty slot (vectorised lookup)
    slots = np.full((len(D["act"]), KFV.MAX_EVENTS), -1, np.int64)
    for e, det in D["vkf"].items():
        s0, e1 = D["starts"][e], D["ends"][e]
        for t in range(e1 - s0):
            buf = KFV.buffer_at(det, t)
            slots[s0 + t, :len(buf)] = s0 + np.array(buf, np.int64)
    D["vkf_slots"] = torch.from_numpy(slots)
    nd = np.array([len(v) for v in D["vkf"].values()])
    print(f"VLM key frames: {len(nd)} episodes, detections per episode mean {nd.mean():.2f}, none in {(nd == 0).mean():.1%}",
          flush=True)


def vlm_kf_slots(lat_of, buffer, norm):
    """Key-frame slots for one sample: buffer = key-frame times (oldest first, <= MAX_EVENTS) -> frames (n_kf, 16, 8, 8)
    (normalised latents; empty slot = 0) and flags (n_kf,) (1 = filled). Training and rollout both use this."""
    fr = torch.zeros(KFV.MAX_EVENTS, 16, 8, 8, device=dev); fl = torch.zeros(KFV.MAX_EVENTS, device=dev)
    for k, tk in enumerate(buffer):
        fr[k] = norm(lat_of(tk).to(dev)); fl[k] = 1.0
    return fr, fl


def vlm_kf_batch(D, S, ep, t):
    """Key-frame slots for global frames t of episodes ep: the FIFO buffer after the VLM rule saw frames <= t."""
    sl = D["vkf_slots"][torch.from_numpy(np.asarray(t))]                                   # (B, M) global frames / -1
    fl = (sl >= 0).float().to(dev)
    fr = (D["lat"][sl.clamp(min=0)].to(dev).float() - S["lat_mean"].view(16, 1, 1)) / S["lat_std"].view(16, 1, 1)
    return fr * fl[..., None, None, None], fl


def priv_feature(c):
    """c (n,): signed CoM offset along the bar (two-tone: the ends are visible); c (n, 2): world-frame CoM offset from
    the bar centre (one-tone turn store: which end is +x is invisible, so the privileged input is given in the world)."""
    c = np.asarray(c, np.float32).reshape(len(c), -1)
    out = torch.zeros(len(c), MD); out[:, :c.shape[1]] = torch.as_tensor(c / 0.126)
    return out


def ema_update(ema, net, dec):
    with torch.no_grad():
        for pe, pn in zip(ema.parameters(), net.parameters()):
            pe.lerp_(pn, 1 - dec)


# ------------------------------------------------------------------ data
def load_data():
    g = zarr.open_group(str(ROOT / a.cache), mode="r"); st = zarr.open_group(str(ROOT / a.store), mode="r")
    assert g.attrs.get("complete") and st.attrs.get("complete"), "store / cache incomplete"
    ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]
    assert np.array_equal(ends, st["episode_ends"][:]), "cache / store episode_ends differ"
    meta = sorted([json.loads(l) for l in open(ROOT / a.store.replace(".zarr", "_episodes.jsonl"))], key=lambda m: m["episode_index"])
    seated = np.array([m["episode_index"] for m in meta if m["seated"]])
    val, tr = seated[-a.n_val:], seated[:-a.n_val]
    if a.n_train:
        tr, val = seated[:a.n_train], seated[a.n_train:a.n_train + a.n_val]
    # The expert pushes a seated bar back out (slide_out / clear, PlayEpisode._tidy) within the 40 kept frames after the
    # seat: each seated episode ENDS at the first such frame (the policy must never learn to undo the seat).
    from ogbar.play import SEGMENTS
    seg = st["segment_type"][:]; bad = [SEGMENTS.index("slide_out"), SEGMENTS.index("clear")]
    ends = ends.copy(); n_cut = 0
    for m in meta:
        e = m["episode_index"]
        if m["seated"]:
            ts = starts[e] + m["t_seat"]; after = np.where(np.isin(seg[ts:ends[e]], bad))[0]
            if len(after):
                ends[e] = ts + after[0]; n_cut += 1
    t0 = time.time()
    D = dict(lat=torch.from_numpy(g["latents"][:]), act=torch.from_numpy(st["action"][:].astype(np.float32)),
             prop=torch.from_numpy(st["proprio"][:].astype(np.float32)), com=st["com_offset"][:].astype(np.float32),
             starts=starts, ends=ends, tr=tr, val=val)
    if "bar_com_world" in st:                         # one-tone turn store: world-frame privileged CoM (priv_feature)
        # + the turn state: cos(angle between the bar's long axis now and at the episode start), < 0 once the ends are
        # swapped (the success rule needs it and no image shows it), stored as 0.126 * cos so priv_feature gives cos.
        q = st["bar_quat"][:].astype(np.float64); w, x, y, z = q.T
        axs = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)], 1); axs /= np.linalg.norm(axs, axis=1, keepdims=True) + 1e-9
        a0 = np.repeat(axs[starts], np.diff(np.r_[starts, len(axs)]), 0)
        D["com2"] = np.concatenate([(st["bar_com_world"][:] - st["bar_pos"][:])[:, :2],
                                    0.126 * (axs * a0).sum(1, keepdims=True)], 1).astype(np.float32)
    print(f"loaded {len(D['act'])} frames in {time.time() - t0:.0f} s; train eps {len(tr)}, val eps {len(val)}, "
          f"unseated dropped {len(meta) - len(seated)}; ended before the expert's slide-out: {n_cut}", flush=True)
    return D


def k5_inputs(D, eps):
    """Per episode: k5 latents (frames start + 5j) and the raw actions before each (zeros at j = 0), padded to the
    longest episode (padding is never read: b at t only uses j <= t // 5)."""
    L = D["ends"][eps] - D["starts"][eps]; J = int(np.ceil(L.max() / K))
    j = np.arange(J)
    fi = np.minimum(D["starts"][eps][:, None] + K * j[None], D["ends"][eps][:, None] - 1)        # (B, J)
    ai = D["starts"][eps][:, None, None] + K * j[None, :, None] - K + np.arange(K)[None, None]   # (B, J, 5)
    ai = np.clip(ai, D["starts"][eps][:, None, None], D["ends"][eps][:, None, None] - 1)
    act = D["act"][torch.from_numpy(ai)].reshape(len(eps), J, K * A)
    act[:, 0] = 0
    return D["lat"][torch.from_numpy(fi)], act


@torch.no_grad()
def all_b(upd, D, eps):
    """b at every raw frame of the given episodes (frozen updater) -> (N, 8) tensor (rows of other episodes = 0)."""
    out = torch.zeros(len(D["act"]), MD)
    for i in range(0, len(eps), 64):
        ee = eps[i:i + 64]; lat, act = k5_inputs(D, ee)
        b = upd.unroll(lat.to(dev), act.to(dev)).cpu()
        for k, e in enumerate(ee):
            s0, e1 = D["starts"][e], D["ends"][e]
            out[s0:e1] = b[k, np.arange(e1 - s0) // K]
    return out


def hist_idx(D, t, ep):
    return np.maximum(t[:, None] - K * np.arange(a.hist - 1, -1, -1)[None], D["starts"][ep][:, None])


def assemble(D, S, ep, t):
    ci = t[:, None] + np.arange(-P_ACT, F_ACT)[None]
    lo, hi = D["starts"][ep][:, None], D["ends"][ep][:, None]
    valid = torch.from_numpy((ci >= lo) & (ci < hi)).float()
    norm = lambda x: (x.float() - S["lat_mean"].view(16, 1, 1)) / S["lat_std"].view(16, 1, 1)
    frames = norm(D["lat"][torch.from_numpy(hist_idx(D, t, ep))].to(dev, non_blocking=True))
    if a.mem == "vlmkf":
        frames = torch.cat([vlm_kf_batch(D, S, ep, t)[0], frames], 1)
    pt = (D["prop"][torch.from_numpy(t)].to(dev) - S["p_mean"]) / S["p_std"]
    acts = D["act"][torch.from_numpy(np.clip(ci, lo, hi - 1))].to(dev, non_blocking=True)
    return frames, pt, acts, valid.to(dev)


def draw(D, rng, pool, n_ep, n_t):
    eps = pool[rng.integers(0, len(pool), n_ep)]
    L = D["ends"][eps] - D["starts"][eps]
    tt = (rng.random((n_ep, n_t)) * L[:, None]).astype(np.int64)                  # local t, uniform over the episode
    return eps, tt


def b_for(D, S, upd, mem, eps, tt, train_upd):
    """Normalised b for samples (episode eps[i], local time tt[i, k]) -> (n_ep * n_t, 8) on dev."""
    n = tt.size; t = (D["starts"][eps][:, None] + tt).reshape(-1)
    if mem == "none":
        return torch.zeros(n, MD, device=dev)
    if mem == "vlmkf":
        return vlm_kf_batch(D, S, np.repeat(eps, tt.shape[1]), t)[1]
    if mem == "keyframes":
        with torch.set_grad_enabled(train_upd), torch.autocast("cuda", dtype=torch.bfloat16):
            b = upd(*kf_inputs(D, S, t)).float()
        return b
    if mem == "priv":
        b = priv_feature(D["com2"][t] if "com2" in D else D["com"][t]).to(dev)
    elif mem == "dmt":
        b = D["b"][torch.from_numpy(t)].to(dev)
    else:
        lat, act = k5_inputs(D, eps)
        with torch.set_grad_enabled(train_upd):
            bb = upd.unroll(lat.to(dev, non_blocking=True), act.to(dev, non_blocking=True))   # (n_ep, J, 8)
        b = bb[torch.arange(len(eps), device=dev)[:, None], torch.from_numpy(tt // K).to(dev)].reshape(n, MD)
    return (b - S["b_mean"]) / S["b_std"]


def train():
    name = a.name or f"v2_{a.mem}_s{a.seed}"
    out = ROOT / "outputs/gcbc" / name; out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    D = load_data()
    net = Policy(a.d, a.depth, a.hist, n_kf(a.mem)).to(dev); ema = copy.deepcopy(net).requires_grad_(False)   # first: same init in every arm
    upd = None
    if a.mem in ("dmt", "imprint"):
        upd = Updater(torch.load(ROOT / a.updater, map_location="cpu", weights_only=False)["model"]).to(dev)
        D["b"] = all_b(upd, D, np.r_[D["tr"], D["val"]])                          # frozen DMT b (dmt arm; stats)
    if a.mem == "vlmkf":
        load_vlm_kf(D)
    if a.mem == "keyframes":
        load_events(D, a.student); upd = KFMem(D["ev"]["n_cls"]).to(dev)
        print(f"key frames: {D['ev']['n_cls']} event classes, up to {D['ev']['n_max']} events per episode", flush=True)
    rows = np.concatenate([np.arange(D["starts"][e], D["ends"][e], 37) for e in D["tr"]])
    x = D["lat"][rows].float()
    S = dict(lat_mean=x.mean((0, 2, 3)), lat_std=x.std((0, 2, 3)), p_mean=D["prop"][rows].mean(0), p_std=D["prop"][rows].std(0) + 1e-6)
    if a.mem in ("dmt", "imprint"):
        S["b_mean"], S["b_std"] = D["b"][rows].mean(0), D["b"][rows].std(0) + 1e-6       # imprint: fixed at the DMT init
    elif a.mem == "priv":
        pf = priv_feature(D["com2"][rows] if "com2" in D else D["com"][rows]); S["b_mean"], S["b_std"] = pf.mean(0), pf.std(0) + 1e-6
    else:
        S["b_mean"], S["b_std"] = torch.zeros(MD), torch.ones(MD)
    S = {k: v.float() for k, v in S.items()}; torch.save(S, out / "stats.pt")
    S = {k: v.to(dev) for k, v in S.items()}
    torch.manual_seed(a.seed + 1)                       # the updater's construction used RNG in 2 arms: re-seed for the noise
    groups = [dict(params=net.parameters(), lr=a.lr)]
    train_upd = a.mem in ("imprint", "keyframes")
    if train_upd:              # imprint: low memory lr (IMPRINT stage 2); key frames: from scratch, the policy's lr
        upd.train(); groups.append(dict(params=upd.parameters(), lr=a.lr_upd if a.mem == "imprint" else a.lr))
        upd_ema = copy.deepcopy(upd).requires_grad_(False)
    elif upd is not None:
        upd.requires_grad_(False)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    warm = int(0.05 * a.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else
                                              0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, a.steps - warm))))
    params = list(net.parameters()) + (list(upd.parameters()) if train_upd else [])
    # fixed validation draw (same for every arm)
    vr = np.random.default_rng(12345); veps, vtt = draw(D, vr, D["val"], 100, 8)
    vg = torch.Generator().manual_seed(12345)
    vnoise, vtau = torch.randn(800, T_ACT, A, generator=vg).to(dev), torch.rand(800, generator=vg).to(dev)
    print(f"{name}: mem {a.mem}, hist {a.hist}, policy {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M params"
          + (f", updater {sum(p.numel() for p in upd.parameters()) / 1e6:.2f} M (trainable)" if train_upd else ""), flush=True)
    log = open(out / "train.jsonl", "a"); t0 = time.time()

    def flow_loss(model, frames, b, pt, acts, valid, eps_n, tau):
        a_tau = (1 - tau[:, None, None]) * eps_n + tau[:, None, None] * acts
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(frames, b, pt, a_tau, tau)
        return (((v.float() - (acts - eps_n)) ** 2).mean(-1) * valid).sum() / valid.sum()

    for step in range(1, a.steps + 1):
        eps, tt = draw(D, rng, D["tr"], a.eps_per_batch, a.t_per_ep)
        t = (D["starts"][eps][:, None] + tt).reshape(-1); ep = np.repeat(eps, a.t_per_ep)
        frames, pt, acts, valid = assemble(D, S, ep, t)
        b = b_for(D, S, upd, a.mem, eps, tt, train_upd)
        eps_n = torch.randn_like(acts); tau = torch.rand(len(acts), device=dev)
        loss = flow_loss(net, frames, b, pt, acts, valid, eps_n, tau)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        dec = min(a.ema, (1 + step) / (10 + step))
        ema_update(ema, net, dec)
        if train_upd:
            ema_update(upd_ema, upd, dec)
        if step % 500 == 0 or step == 1:
            r = dict(step=step, loss=round(loss.item(), 5), gnorm=round(float(gn), 3), s=round(time.time() - t0))
            if step % 2000 == 0 or step == a.steps:
                with torch.no_grad():
                    vt = (D["starts"][veps][:, None] + vtt).reshape(-1); vep = np.repeat(veps, 8)
                    f2, p2, a2, m2 = assemble(D, S, vep, vt)
                    vb = b_for(D, S, upd_ema if train_upd else upd, a.mem, veps, vtt, False)
                    r["val_loss_ema"] = round(flow_loss(ema, f2, vb, p2, a2, m2, vnoise, vtau).item(), 5)
                    if a.mem == "imprint":
                        # mean |b - b_DMT| on validation frames, in units of the DMT b's std (0 = unchanged)
                        r["b_drift"] = round(float((vb - b_for(D, S, None, "dmt", veps, vtt, False)).abs().mean()), 4)
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
        if step % 10000 == 0 or step == a.steps:
            ck = dict(model=net.state_dict(), ema=ema.state_dict(), step=step, args=vars(a) | dict(name=name))
            if train_upd:
                ck["updater"], ck["updater_ema"] = upd.state_dict(), upd_ema.state_dict()
            torch.save(ck, out / "policy.pt")
            if step % 20000 == 0:
                torch.save(ck, out / f"policy_{step:05d}.pt")


# ------------------------------------------------------------------ closed loop
def load_run(name):
    out = ROOT / "outputs/gcbc" / name
    ck = torch.load(out / a.ckpt, map_location="cpu", weights_only=False); targs = ck["args"]
    global MD
    MD = mem_width(targs["mem"], targs["updater"])
    net = Policy(targs["d"], targs["depth"], targs["hist"], n_kf(targs["mem"])).to(dev).eval(); net.load_state_dict(ck["ema"])
    S = {k: v.to(dev) for k, v in torch.load(out / "stats.pt").items()}
    upd = None
    if targs["mem"] == "keyframes":
        evj = ROOT / targs["student"] / ev_file(targs["cache"], "json")
        n_cls = (len(json.load(open(evj))["classes"]) if evj.exists() else            # same length as the student's class list
                 len(torch.load(ROOT / targs["student"] / "model.pt", map_location="cpu", weights_only=False)["classes"])) - 1
        upd = KFMem(n_cls).to(dev).eval(); upd.load_state_dict(ck["updater_ema"])
    elif targs["mem"] in ("dmt", "imprint"):
        upd = Updater(torch.load(ROOT / targs["updater"], map_location="cpu", weights_only=False)["model"]).to(dev).eval()
        if targs["mem"] == "imprint":
            upd.load_state_dict(ck["updater_ema"])                     # the jointly trained updater (EMA weights)
    return out, targs, net, S, upd


def start_pose(i, seed):
    """Same start distribution as the expert demos (scripts/generate_ogbar_search.py)."""
    r = np.random.default_rng([seed, 9])
    y0 = -0.20 + 0.12 + 0.01 + 0.02 + 0.005
    return (0.425 + r.uniform(-0.02, 0.02), y0 + r.uniform(0, 0.02),
            (0.0 if i % 2 == 0 else np.pi) + np.deg2rad(r.uniform(-3, 3)))


def expert_prefix(cfg, seed, pose):
    """--prefix: the expert's first probe (s = 0, lift 0.10, as PlayEpisode.search) and the spin (PlayEpisode.turn at the
    next bisection point: tilt > 0 -> -6.3 cm, < 0 -> +6.3 cm, level (|tilt| < 2.5 deg) -> 0), run in a twin env from the
    same reset (get_env caches: the same env object, reset again afterwards). Returns the actions (to replay open-loop), the final bar pose (determinism check) and a log."""
    from ogbar.generate import get_env
    from ogbar.play import PlayEpisode
    env2 = get_env(cfg)
    ob, info = env2.reset(seed=seed, options=dict(bar_pose=pose))
    acts = []
    pe = PlayEpisode(env2, cfg, np.random.default_rng([seed, 7]), max_steps=3000,
                     before_step=lambda a_, ac, lab: acts.append(np.asarray(a_, np.float32)))
    pe.ob, pe.info = ob, info
    r0 = pe.probe(0.0, lift=0.10)
    tl = r0.get("tilt", np.nan)
    ok = bool(r0.get("grasped")) and np.isfinite(tl)
    s1 = 0.0 if (not ok or abs(tl) < pe.search_level_deg) else (-0.063 if tl > 0 else 0.063)
    r1 = pe.turn(s1) if ok else dict(swapped=False)
    ok = ok and not pe.turn_failed and bool(r1.get("swapped"))
    bp = env2.unwrapped._data.joint("object_joint_0").qpos[:3].copy()
    return acts, bp, dict(prefix_ok=ok, probe_tilt=None if not np.isfinite(tl) else round(float(tl), 2), turn_s_cm=round(100 * s1, 2),
                          turn_tilt=None if not np.isfinite(r1.get("tilt", np.nan)) else round(float(r1["tilt"]), 2),
                          handover_t=len(acts))


def rollout():
    import imageio
    import yaml
    from ogbar.generate import box_mean, get_env
    from world_model.encoders.sd3_vae import encode_frames, load_vae
    out, targs, net, S, upd = load_run(a.name)
    mem, hist = targs["mem"], targs["hist"]
    norm = lambda x: (x.float() - S["lat_mean"].view(16, 1, 1)) / S["lat_std"].view(16, 1, 1)
    vae = load_vae(device=a.device)
    env = get_env(yaml.safe_load(open(ROOT / f"configs/data/ogbar_{OGV}.yaml")))
    vdir = out / f"videos_{a.tag}"; vdir.mkdir(exist_ok=True)
    fn = out / f"rollout_{a.tag}_s{a.shard}.jsonl"
    if mem == "keyframes":                       # the event writer runs online on every frame (as offline: same model)
        sys.path.insert(0, str(ROOT / "scripts"))
        from event_memory_student import mlp as st_mlp, write_events
        sck = torch.load(ROOT / targs["student"] / "model.pt", map_location="cpu", weights_only=False)
        lm_, ls_, am_, as_ = [torch.as_tensor(np.asarray(v), dtype=torch.float32, device=dev) for v in sck["stats"]]
        stud = st_mlp(8 * (1024 + len(sck["stats"][2])), len(sck["classes"]), sck["args"]["width"], sck["args"]["depth"])
        stud.load_state_dict(sck["model"]); stud = stud.to(dev).eval()
    done = {json.loads(l)["seed"] for l in open(fn)} if fn.exists() else set()
    for i in range(a.shard, a.shard + a.episodes):
        seed = a.seed_base + i
        if seed in done:
            continue
        torch.manual_seed(seed); np.random.seed(seed % 2 ** 32)
        pref, plog = [], {}
        if a.prefix:
            pref, bp_ref, plog = expert_prefix(yaml.safe_load(open(ROOT / f"configs/data/ogbar_{OGV}.yaml")), seed, start_pose(i, seed))
        ob, info = env.reset(seed=seed, options=dict(bar_pose=start_pose(i, seed)))
        c = c0 = float(env.mass.com_offset)
        T_max = len(pref) + a.after_steps if a.prefix else a.max_steps
        axis0 = env.unwrapped.bar_axis_world()[:2].copy(); ax_grasp = None; swapped_at_insert = None
        video = [] if i - a.shard < a.videos else None
        lats, raw, encs, plan = [], [], [], []
        b = upd.b0.detach()[None].clone() if upd is not None and mem != "keyframes" else None
        amx = []                                                     # keyframes: the student's argmax per frame
        sel = KFV.Selector() if mem == "vlmkf" else None             # vlmkf: the VLM key-frame rule, online
        flip_t, z_trace = None, []
        held, was, run, lift_log, inserted_at, ins_run, seated_at, b_trace = False, False, 0, [], None, 0, None, []
        with torch.no_grad():
            for t in range(T_max):
                if video is not None and t % 2 == 0:
                    video.append(ob)
                x = encode_frames(vae, box_mean(ob, 64)[None])[0].half()
                lats.append(x)
                if sel is not None:                                          # VLM asked about the 512 px frame t
                    sel.step(t, lambda: ob)
                if b is not None and t % K == 0 and not (a.freeze_b and t > 0):
                    encs.append(upd.encode(x[None])[0])
                    e = encs[-3:]; e = [e[0]] * (3 - len(e)) + e
                    ap = torch.zeros(1, K * A, device=dev) if t == 0 else torch.tensor(np.concatenate(raw[t - K:t]), device=dev, dtype=torch.float32)[None]
                    b = upd.step(b, (e[0][None], e[1][None], e[2][None]), ap)
                if t % K == 0 and b is not None:
                    b_trace.append([round(v, 4) for v in b[0].tolist()])
                if (a.flip and flip_t is None and inserted_at is None and lift_log and "t_end" in lift_log[0]
                        and t >= lift_log[0]["t_end"] + a.flip_delay and info["privileged/bar_floor_contact"][0] and not held):
                    import dataclasses
                    u = env.unwrapped; m0 = u.mass
                    u.set_mass(dataclasses.replace(m0, w_left=m0.w_right, w_right=m0.w_left))
                    flip_t, c = t, float(u.mass.com_offset)                  # priv is given the new c from here on
                if t < len(pref):                                            # --prefix: the expert acts, memory records
                    plan = [pref[t]]
                    if t == len(pref) - 1:
                        plog['handover_bar_err_mm'] = None
                elif not plan:
                    fr = norm(torch.stack([lats[max(0, t - K * k)] for k in range(hist - 1, -1, -1)])[None])
                    if mem == "none":
                        bt = torch.zeros(1, MD, device=dev)
                    elif mem == "vlmkf":                                     # key frames after the rule saw frames <= t
                        kf, fl = vlm_kf_slots(lambda tk: lats[tk], list(sel.buffer), norm)
                        fr, bt = torch.cat([kf[None], fr], 1), fl[None]
                    elif mem == "priv":
                        if "turn" in targs["store"]:
                            axn = env.unwrapped.bar_axis_world()[:2]
                            c2 = np.r_[(info["privileged/bar_com_world"] - info["privileged/block_0_pos"])[:2],
                                       0.126 * np.dot(axn, axis0) / (np.linalg.norm(axn) * np.linalg.norm(axis0) + 1e-9)][None]
                            if float(S["b_std"][2]) < 1e-3:                    # policy trained with the 2-D world CoM only
                                c2 = c2[:, :2]
                            bt = (priv_feature(c2).to(dev) - S["b_mean"]) / S["b_std"]
                        else:
                            bt = (priv_feature([c]).to(dev) - S["b_mean"]) / S["b_std"]
                    elif mem == "keyframes":
                        evs = [] if a.freeze_b else write_events(np.array(amx[:t], np.int64), 2, 40)   # frames <= t-1
                        ev_t = torch.tensor([[cc for _, cc in evs]] if evs else [[0]], device=dev)
                        ev_m = torch.tensor([[True] * len(evs)] if evs else [[False]], device=dev)
                        ev_f = norm(torch.stack([lats[f] for f, _ in evs]))[None] if evs else torch.zeros(1, 1, 16, 8, 8, device=dev)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            bt = upd(ev_t, ev_m, ev_f).float()
                        if a.flip:
                            z_trace.append(np.r_[t, bt[0].cpu().numpy()].astype(np.float32))
                    else:
                        bt = (b - S["b_mean"]) / S["b_std"]
                    pr = torch.tensor(np.r_[info["proprio/effector_pos"], info["proprio/effector_yaw"][:1],
                                            info["proprio/gripper_opening"][:1]], device=dev, dtype=torch.float32)
                    plan = list(net.sample(fr, bt, ((pr - S["p_mean"]) / S["p_std"])[None])[0, P_ACT:].cpu().numpy())
                act = plan.pop(0); raw.append(act)
                if mem == "keyframes":                                       # student window: frames / actions t-7..t
                    wl = torch.stack([lats[max(0, t - 7 + k)] for k in range(8)]).float().reshape(8, -1)
                    wa = torch.tensor(np.stack([raw[t - 7 + k] if t - 7 + k >= 0 else np.zeros(A) for k in range(8)]),
                                      device=dev, dtype=torch.float32)
                    wa = torch.where(torch.tensor([t - 7 + k >= 0 for k in range(8)], device=dev)[:, None], (wa - am_) / as_, 0.0)
                    amx.append(int(stud(torch.cat([((wl - lm_) / ls_).half().float().flatten(), wa.flatten()])[None]).argmax(1)))
                ob, _, _, _, info = env.step(act)
                if a.prefix and t == len(pref) - 1:
                    plog['handover_bar_err_mm'] = round(1000 * float(np.linalg.norm(env.unwrapped._data.joint('object_joint_0').qpos[:3] - bp_ref)), 2)
                    plan = []
                grasp = bool(info["privileged/pad_contact_left"][0] and info["privileged/pad_contact_right"][0]
                             and not info["privileged/bar_floor_contact"][0])
                run = run + 1 if grasp == was else 1; was = grasp
                if run == 10 and grasp != held:                              # lift state held 0.5 s (contacts flicker)
                    held = grasp
                    if grasp:
                        u = env.unwrapped
                        gs = float(np.dot(info["proprio/effector_pos"] - u._data.xpos[u._bar_body_id], u.bar_axis_world()))
                        lift_log.append(dict(t=t - 9, max_tilt_deg=0.0, tilt_signed_deg=0.0, grip_s_cm=round(100 * gs, 2)))
                        ax_grasp = u.bar_axis_world()[:2].copy()
                    elif lift_log:
                        lift_log[-1]["t_end"] = t - 9
                        ax1 = env.unwrapped.bar_axis_world()[:2]       # turn of the bar during this grasp (0..180 deg)
                        lift_log[-1]["turn_deg"] = round(math.degrees(math.acos(np.clip(np.dot(ax_grasp, ax1) / (
                            np.linalg.norm(ax_grasp) * np.linalg.norm(ax1) + 1e-9), -1, 1))), 1)
                if held and lift_log:
                    td = math.degrees(info["privileged/bar_tilt"][0])
                    if abs(td) > lift_log[-1]["max_tilt_deg"]:
                        lift_log[-1]["max_tilt_deg"], lift_log[-1]["tilt_signed_deg"] = round(abs(td), 1), round(td, 1)
                if inserted_at is None:                                      # v1 "inserted" score (bar in the grooves 0.5 s)
                    u = env.unwrapped; cc = u.contacts(); sl = u._slot; q = u._data.joint("object_joint_0").qpos[:3]
                    tl = abs(math.degrees(info["privileged/bar_tilt"][0]))
                    ins = (cc["slot"] and not cc["floor"] and abs(q[0] - sl["x"]) < 0.015 and -0.012 < q[1] - sl["y"] < 0.06
                           and abs(q[2] - (sl["height"] + u._bar["half_width"])) < 0.01 and tl < 5.0)
                    ins_run = ins_run + 1 if ins else 0
                    if ins_run == 10:
                        inserted_at = t - 8
                        swapped_at_insert = bool(np.dot(env.unwrapped.bar_axis_world()[:2], axis0) < 0)
                if info.get("success") and seated_at is None:
                    seated_at = t + 1
                if seated_at is not None and t + 1 >= seated_at + 40:
                    break
        if video is not None:
            keep = np.unique(np.linspace(0, len(video) - 1, min(len(video), 200)).round().astype(int))
            w = imageio.get_writer(str(vdir / f"bar{i:04d}.mp4"), fps=max(1.0, len(keep) / 10), codec="libx264", quality=None,
                                   pixelformat="yuv420p", macro_block_size=16, ffmpeg_log_level="error",
                                   ffmpeg_params=["-crf", "26", "-preset", "veryfast", "-threads", "2"])
            for k in keep:
                w.append_data(video[k])
            w.close()
        r = dict(bar=i, seed=seed, com_offset_cm=round(100 * c0, 2), inserted=inserted_at is not None, inserted_at=inserted_at,
                 seated=seated_at is not None, seated_at=seated_at, steps=t + 1, lifts=len(lift_log), lift_log=lift_log,
                 b_trace=b_trace, swapped_at_insert=swapped_at_insert)
        if a.prefix:
            r.update(plog)
        if a.flip:
            r.update(flip_t=flip_t, com_after_cm=round(100 * c, 2) if flip_t is not None else None)
            if z_trace:
                (out / f"ztrace_{a.tag}").mkdir(exist_ok=True); np.save(out / f"ztrace_{a.tag}" / f"bar{i:04d}.npy", np.stack(z_trace))
        if mem == "vlmkf":
            r.update(vlm_detections=sel.detections, vlm_queries=len(sel.log), vlm_yes=int(sum(y for _, y, _ in sel.log)))
        if mem == "keyframes":
            r["events"] = write_events(np.array(amx, np.int64), 2, 40)
        with open(fn, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps({k: v for k, v in r.items() if k not in ("lift_log", "b_trace")}), flush=True)


def check_b():
    """Rigour check: replay recorded expert episodes in the env (same seed, pose, actions) and compare (1) the online SD3
    latents with the cache and (2) b computed online exactly as in rollout() with b from the training-time unroll."""
    import yaml
    from ogbar.generate import box_mean, get_env
    from world_model.encoders.sd3_vae import encode_frames, load_vae
    out, targs, net, S, upd = load_run(a.name)
    a.store, a.cache = targs["store"], targs["cache"]
    D = load_data(); vae = load_vae(device=a.device)
    env = get_env(yaml.safe_load(open(ROOT / f"configs/data/ogbar_{OGV}.yaml")))
    meta = {m["episode_index"]: m for m in map(json.loads, open(ROOT / a.store.replace(".zarr", "_episodes.jsonl")))}
    for e in list(D["val"][:3]):
        m = meta[e]; s0, e1 = D["starts"][e], D["ends"][e]
        lat, act = k5_inputs(D, np.array([e]))
        with torch.no_grad():
            b_off = upd.unroll(lat.to(dev), act.to(dev))[0]
        ob, info = env.reset(seed=m["seed"], options=dict(bar_pose=tuple(m["pose"])))
        b = upd.b0.detach()[None].clone(); encs, raw, dl, db = [], [], [], []
        with torch.no_grad():
            for t in range(e1 - s0):
                x = encode_frames(vae, box_mean(ob, 64)[None])[0].half()
                dl.append(float((x.float() - D["lat"][s0 + t].float().to(dev)).abs().max()))
                if t % K == 0:
                    encs.append(upd.encode(x[None])[0]); ee = encs[-3:]; ee = [ee[0]] * (3 - len(ee)) + ee
                    ap = torch.zeros(1, K * A, device=dev) if t == 0 else torch.tensor(np.concatenate(raw[t - K:t]), device=dev, dtype=torch.float32)[None]
                    b = upd.step(b, (ee[0][None], ee[1][None], ee[2][None]), ap)
                    db.append(float((b[0] - b_off[t // K]).abs().max()))
                act_t = D["act"][s0 + t].numpy(); raw.append(act_t)
                ob, _, _, _, info = env.step(act_t)
        print(json.dumps(dict(ep=int(e), frames=int(e1 - s0), latent_maxabs_diff=round(max(dl), 4),
                              b_maxabs_diff=round(max(db), 5), b_scale=round(float(b_off.abs().max()), 3),
                              final_seated=bool(info.get("success")))), flush=True)


if __name__ == "__main__":
    dict(train=train, rollout=rollout, check_b=check_b)[a.cmd]()

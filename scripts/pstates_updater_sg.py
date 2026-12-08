"""P_states memory on the shell game (docs/ABLATIONS.md section 12d; user 2026-11-21: "train a model with these belief
states as objective at every time t for z").

z_t in R^|S| (|S| = 24 Qwen states, outputs/state_memory/g1_sg04s_20fps/states.json) is carried by itself, with the
updater of the carried-b memory (docs/CARRIED_B.md stage 2, scripts/ball_post_updater_sg.py):

    z_t = z_{t-1} + f(z_{t-1}, e(x_{t-2}), e(x_{t-1}), e(x_t), a_{t-1}),   z_{-1} = learned start vector,

and b_hat_t = softmax(z_t) is trained to match Qwen's causal belief b^Qwen_t at EVERY frame t:
loss = mean over frames of KL(b^Qwen_t || softmax(z_t)), whole episodes unrolled from frame 0 (backprop through time,
no teacher forcing). Qwen's beliefs are taken at face value (70 % of episodes never got a valid update: uniform).
Train: the Qwen-annotated episodes 0-499; monitor: the 49 other Qwen-annotated (selection) episodes.

  train: fit f; read-outs (privileged ball cup, evaluation only): Qwen state -> cup by its `ball_location`
         (on_floor and other properties summed out; scripts/state_memory_score_sg.py), cup = argmax; on the monitor
         episodes, the real-lift stores lifts_seen / lifts_unseen (last context frame) and eval v2 by swap count.
  cache: write log b_hat_t = log max(softmax(z_t), 1e-3) of every frame as smt_z/<name> (train_sd3fm.py --memory-key).
         |S| = 24 dims, not padded to 512: zero padding adds nothing to AdaLN's input MLP (and the disk is full).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "cache"])
p.add_argument("--g1", default="outputs/state_memory/g1_sg04s_20fps")
p.add_argument("--name", default="pstates_qwen24_s0")
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--device", default="cuda:0")
p.add_argument("--cache", nargs="+", default=[])
a = p.parse_args()
dev = torch.device(a.device)
OUT = ROOT / "outputs/pstates_updater" / a.name
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_CACHE = ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr"
G1 = ROOT / a.g1
STATES = json.loads((G1 / "states.json").read_text())["states"]
D = len(STATES)
SLOT = {"under_left_cup": 0, "under_middle_cup": 1, "under_right_cup": 2}
M = torch.zeros(D, 3)                                     # state -> cup (privileged read-out only)
for k, s in enumerate(STATES):
    sl = SLOT.get(str(s["values"].get("ball_location")))
    if sl is not None:
        M[k, sl] = 1


class Enc(nn.Module):
    def __init__(s, lm, ls, d=128):
        super().__init__()
        s.register_buffer("lm", lm); s.register_buffer("ls", ls)
        s.c = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                            nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, d))

    def forward(s, x):
        sh = x.shape[:-3]
        return s.c(((x.float() - s.lm) / s.ls).reshape(-1, 16, 8, 8)).reshape(*sh, -1)


class Updater(nn.Module):
    def __init__(s, lm, ls):
        super().__init__()
        s.enc = Enc(lm, ls)
        s.z0 = nn.Parameter(torch.zeros(D))
        s.f = nn.Sequential(nn.Linear(D + 3 * 128 + 3, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D))

    def run(s, lat, act):
        """lat (B, T, 16, 8, 8) raw (rows past an episode's end repeat its last frame), act (B, T, 3) -> z (B, T, D)."""
        e = s.enc(lat)
        e2 = torch.cat([e[:, :1], e[:, :1], e], 1)                              # x_{t-2}, x_{t-1} clamp at frame 0
        ap = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)           # a_{t-1}
        z = s.z0.expand(lat.shape[0], -1)
        out = []
        for t in range(lat.shape[1]):
            z = z + s.f(torch.cat([z, e2[:, t], e2[:, t + 1], e2[:, t + 2], ap[:, t]], -1))
            out.append(z)
        return torch.stack(out, 1)


def rows(starts, lengths, eps, T):
    return starts[eps][:, None] + np.minimum(np.arange(T)[None], (lengths[eps] - 1)[:, None])


def carried(net, lat_all, act_all, starts, lengths, chunk=256):
    """Carried z (logits) for every frame of a cache (N, D)."""
    N = int(starts[-1] + lengths[-1]); Z = np.zeros((N, D), np.float32)
    order = np.argsort(lengths)
    with torch.no_grad():
        for i in range(0, len(order), chunk):
            eps = order[i:i + chunk]; T = int(lengths[eps].max()); idx = rows(starts, lengths, eps, T)
            z = net.run(lat_all[torch.from_numpy(idx)].to(dev), act_all[torch.from_numpy(idx)].to(dev)).float().cpu()
            for r, ep in enumerate(eps):
                Z[starts[ep]:starts[ep] + lengths[ep]] = z[r, :lengths[ep]].numpy()
    return Z


def cups(z):
    """logits (N, D) -> cup probabilities (N, 3): state mass summed per cup, renormalised (no cup mass -> uniform)."""
    c = torch.softmax(torch.as_tensor(z).float(), -1) @ M
    s = c.sum(-1, keepdim=True)
    return torch.where(s > 1e-8, c / s.clamp(min=1e-8), torch.full_like(c, 1 / 3)).numpy()


g = zarr.open_group(TRAIN_CACHE, mode="r")
ends = g["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
LAT = torch.from_numpy(g["latents"][:]); ACT = torch.from_numpy(g["action"][:].astype(np.float32))
lm = LAT[:200000].float().mean((0, 2, 3)).view(1, 16, 1, 1); ls = LAT[:200000].float().std((0, 2, 3)).view(1, 16, 1, 1)
net = Updater(lm, ls).to(dev)

if a.cmd == "cache":
    ck = torch.load(OUT / "updater.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for cache in a.cache:
        c = zarr.open_group(str(ROOT / cache), mode="a")
        e_ = c["episode_ends"][:].astype(np.int64); s_ = np.r_[0, e_[:-1]]
        Z = carried(net, torch.from_numpy(c["latents"][:]), torch.from_numpy(c["action"][:].astype(np.float32)), s_, e_ - s_)
        logb = torch.log_softmax(torch.from_numpy(Z), -1).clamp(min=float(np.log(1e-3))).numpy()
        arr = c.create_dataset(f"smt_z/{a.name}", data=logb.astype(np.float16), chunks=(65536, D), overwrite=True)
        arr.attrs.update(dict(run=f"outputs/pstates_updater/{a.name}", checkpoint="updater.pt", step=int(ck["step"]),
                              git_commit=commit, d=D, definition="log max(softmax(z_t), 1e-3), z_t carried over frames "
                              "0..t by scripts/pstates_updater_sg.py, trained to Qwen's causal belief over the "
                              f"{D} states of {a.g1}/states.json (P_states)"))
        print(f"{cache}: smt_z/{a.name} {logb.shape}", flush=True)
    sys.exit()

# ---- Qwen beliefs (face value) on the annotated episodes
QB = np.load(G1 / "beliefs_annotate.npz")
QEP = {int(k[2:]): torch.from_numpy(QB[k]) for k in QB.files}
for e, q in QEP.items():
    assert q.shape == (lengths[e], D), (e, q.shape)
TGT = torch.zeros(len(LAT), D)
for e, q in QEP.items():
    TGT[starts[e]:ends[e]] = q
tr_eps = np.array(sorted(e for e in QEP if e < 500)); mon_eps = np.array(sorted(e for e in QEP if e >= 500))
print(f"{D} states; train {len(tr_eps)} episodes, monitor {len(mon_eps)}", flush=True)


def ep_loss(eps):
    T = int(lengths[eps].max()); idx = torch.from_numpy(rows(starts, lengths, eps, T))
    z = net.run(LAT[idx].to(dev), ACT[idx].to(dev)).float()
    q = TGT[idx].to(dev)
    v = (torch.arange(T)[None] < torch.from_numpy(lengths[eps])[:, None]).to(dev).float()
    kl = (q * (torch.log(q.clamp(min=1e-12)) - torch.log_softmax(z, -1))).sum(-1)     # KL(q || softmax z), nats
    return (kl * v).sum() / v.sum()


opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
rs = np.random.default_rng(0); t0 = time.time(); log = []
for step in range(1, a.steps + 1):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ep_loss(rs.choice(tr_eps, a.batch, replace=False))
    opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if step % 250 == 0 or step == a.steps:
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            vl = float(ep_loss(mon_eps))
        net.train()
        log.append(dict(step=step, train_kl=round(float(loss.detach()), 4), monitor_kl=round(vl, 4), s=round(time.time() - t0)))
        print(json.dumps(log[-1]), flush=True)
torch.save(dict(model=net.state_dict(), step=a.steps, args=vars(a)), OUT / "updater.pt")

# ---- read-outs (privileged ball cup: evaluation only)
net.eval()
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
slot = st["ball_slot"]
res = dict(name=a.name, steps=a.steps, n_states=D, train_eps=int(len(tr_eps)), monitor_eps=int(len(mon_eps)),
           final_monitor_kl=log[-1]["monitor_kl"])
# entropy of the Qwen target vs of the carried belief on the monitor episodes (nats; uniform over 24 = 3.18)
mon_rows = np.concatenate([np.arange(starts[e], ends[e]) for e in mon_eps])
lo = np.r_[0, np.cumsum(lengths[mon_eps])[:-1]]
Zmon = carried(net, LAT[mon_rows], ACT[mon_rows], lo, lengths[mon_eps])
P = torch.softmax(torch.from_numpy(Zmon), -1); Q = TGT[mon_rows]
ent = lambda x: float(-(x * torch.log(x.clamp(min=1e-12))).sum(-1).mean())
res["monitor_entropy_qwen"] = ent(Q); res["monitor_entropy_carried"] = ent(P)
Qc = (Q @ M) / (Q @ M).sum(-1, keepdim=True).clamp(min=1e-8)
inf = (Qc.max(-1).values > 0.34).numpy()                  # frames where Qwen's cup belief is not uniform
res["monitor_frames_qwen_informative"] = float(inf.mean())
res["monitor_cup_agreement_with_qwen_informative"] = float((cups(Zmon).argmax(1) == Qc.argmax(1).numpy())[inf].mean())


def lifts(side):
    G = zarr.open_group(ROOT / f"data/shellgame_lifts_{side}.zarr", mode="r")
    C = zarr.open_group(ROOT / f"data/cache/shellgame_lifts_{side}_sd3_64px.zarr", mode="r")
    e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]; L2 = G["context_len"][:].astype(np.int64)
    Zl = carried(net, torch.from_numpy(C["latents"][:]), torch.from_numpy(C["action"][:].astype(np.float32)), s2, e_ - s2)
    c = cups(Zl[s2 + L2 - 1]); fin = G["final_slot"][:]
    return dict(n=int(len(fin)), cup_acc=float((c.argmax(1) == fin).mean()), mean_max_prob=float(c.max(1).mean()))


res["lifts_seen"] = lifts("seen"); res["lifts_unseen"] = lifts("unseen")
G = zarr.open_group(ROOT / "data/shellgame_eval_v2.zarr", mode="r")
C = zarr.open_group(ROOT / "data/cache/shellgame_eval_v2_sd3_64px.zarr", mode="r")
e_ = G["episode_ends"][:].astype(np.int64); s2 = np.r_[0, e_[:-1]]
keep = np.flatnonzero(G["n_swaps"][:] <= 4)
Zv = carried(net, torch.from_numpy(C["latents"][:]), torch.from_numpy(C["action"][:].astype(np.float32)), s2, e_ - s2)
ok = cups(Zv[s2[keep] + G["context_len"][:][keep] - 1]).argmax(1) == G["final_slot"][:][keep]
n = G["n_swaps"][:][keep]
res["eval_v2_cup_acc_by_swaps"] = {int(k): round(float(ok[n == k].mean()), 3) for k in np.unique(n)}
json.dump(dict(res, log=log), open(OUT / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))

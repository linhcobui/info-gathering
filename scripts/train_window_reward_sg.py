"""Window-only reward classifier p_ctx(r_f | x_{f-8..f-1}, a_{f-8..f-1}) for the shell game 0-4 (docs/TRIPLETLOSS_TESTS.md §2.3b).

P_ctx (the 8-frame SD3 flow WM) has no reward head, so this stands in for "P_ctx's reward prediction": the same
inputs P_ctx gets for its next frame (the 8 context latents and the actions that follow them, a_{f-1} being the action
that produces frame f) -> the probability that frame f is rewarded (cache `reward`: 1 iff the ball is visible under a
lifted cup). Plain BCE, no re-weighting, so the output is a calibrated probability and its entropy is meaningful.

Episodes: trained on 0..6,699 minus the 800 label episodes of outputs/error_classifier_sg/ctx_errors.npz (5 % of them
held out for model selection); scored on the 800 label episodes, which it never saw. Frames f >= 8 (full window).

Writes outputs/reward_entropy_sg/p_ctx.npz (ep, f, p) for the 800 episodes, the checkpoint, and metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import zarr
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
K = 8
p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default="outputs/reward_entropy_sg")
a = p.parse_args()
dev = torch.device(a.device)
torch.manual_seed(0)
rng = np.random.default_rng(0)

c = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = c["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
phase = st["phase"][:]
reward = c["reward"][:].astype(np.float32)
lat = torch.from_numpy(c["latents"][:]).to(dev)                              # (N, 16, 8, 8) fp16
act = torch.from_numpy(c["action"][:].astype(np.float32)).to(dev)
mu = lat[::50].float().mean((0, 2, 3)); sd = lat[::50].float().std((0, 2, 3))
label_eps = np.load(ROOT / "outputs/error_classifier_sg/ctx_errors.npz")["episodes"]
pool = np.setdiff1d(np.arange(6700), label_eps)
val_eps = rng.choice(pool, len(pool) // 20, replace=False)
train_eps = np.setdiff1d(pool, val_eps)


def frames_of(eps):
    return np.concatenate([st0[e] + np.arange(K, ends[e] - st0[e]) for e in eps])   # global index of frame f


F_tr, F_va, F_lab = frames_of(train_eps), frames_of(val_eps), frames_of(label_eps)
print(f"train {len(train_eps)} eps / {len(F_tr)} frames, val {len(val_eps)} / {len(F_va)}, "
      f"label {len(label_eps)} / {len(F_lab)}; reward rate train {reward[F_tr].mean():.3f}", flush=True)
R = torch.from_numpy(reward).to(dev)


def batch(f):
    f = torch.as_tensor(f, device=dev)
    idx = f[:, None] + torch.arange(-K, 0, device=dev)[None]                 # frames f-8 .. f-1
    x = (lat[idx].float() - mu[:, None, None]) / sd[:, None, None]           # (B, 8, 16, 8, 8)
    return x, act[idx], R[f]                                                 # actions a_{f-8} .. a_{f-1}


class W(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                                   nn.SiLU(), nn.Flatten(), nn.Linear(64 * 16, 256))
        self.head = nn.Sequential(nn.Linear(K * 256 + K * 3, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(),
                                  nn.Linear(512, 1))

    def forward(self, x, a_):
        f = self.frame(x.flatten(0, 1)).reshape(x.shape[0], -1)
        return self.head(torch.cat([f, a_.flatten(1)], 1)).squeeze(-1)


def predict(model, F):
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(*batch(F[i:i + 4096])[:2])) for i in range(0, len(F), 4096)]).cpu().numpy()


def bce(pr, y):
    pr = np.clip(pr, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(pr) + (1 - y) * np.log(1 - pr)).mean())


model = W().to(dev)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
steps = a.epochs * (len(F_tr) // a.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
best, best_state = 1e9, None
for ep in range(a.epochs):
    model.train()
    perm = rng.permutation(F_tr)
    for i in range(len(F_tr) // a.batch):
        x, aa, y = batch(perm[i * a.batch:(i + 1) * a.batch])
        loss = nn.functional.binary_cross_entropy_with_logits(model(x, aa), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    v = bce(predict(model, F_va), reward[F_va])
    print(f"epoch {ep + 1}: train loss {loss.item():.4f}  val BCE {v:.4f}", flush=True)
    if v < best:
        best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
model.load_state_dict(best_state)

# score on the 800 label episodes
pl = predict(model, F_lab)
y = reward[F_lab]
ep_of = np.searchsorted(ends, F_lab, side="right")
f_in = F_lab - st0[ep_of]
ph = phase[F_lab]
on = np.zeros(len(phase), bool)                                                # lift-action frames o (end lifts)
on[np.flatnonzero(np.diff(np.r_[0, (phase == 4).astype(np.int8)]) == 1)] = True
reveal = on[F_lab - 1]                                                       # f = o + 1: cup still down in the input
from sklearn.metrics import roc_auc_score  # noqa: E402
bins = np.linspace(0, 1, 11); b = np.clip(np.digitize(pl, bins) - 1, 0, 9)
ece = float(sum(abs(pl[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any()))
H = lambda q: -(q * np.log2(np.clip(q, 1e-9, 1)) + (1 - q) * np.log2(np.clip(1 - q, 1e-9, 1)))
res = dict(val_bce=best, label_bce=bce(pl, y), label_acc=float(((pl > 0.5) == y).mean()),
           label_auroc=float(roc_auc_score(y, pl)), label_ece=ece,
           reveal_n=int(reveal.sum()), reveal_rate=float(y[reveal].mean()),
           reveal_acc=float(((pl[reveal] > 0.5) == y[reveal]).mean()),
           reveal_majority=float(max(y[reveal].mean(), 1 - y[reveal].mean())),
           reveal_mean_p=float(pl[reveal].mean()), reveal_mean_entropy_bits=float(H(pl[reveal]).mean()),
           swap_mean_entropy_bits=float(H(pl[ph == 3]).mean()), all_mean_entropy_bits=float(H(pl).mean()))
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "p_ctx.npz", ep=ep_of, f=f_in, p=pl.astype(np.float32), episodes=label_eps)
torch.save(dict(model=model.state_dict(), mu=mu.cpu(), sd=sd.cpu()), out / "window_reward.pt")
json.dump(res, open(out / "p_ctx_metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))

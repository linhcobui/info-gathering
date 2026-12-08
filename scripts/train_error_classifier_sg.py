"""Error classifier g on the shell game (docs/TRIPLETLOSS_TESTS.md §2): from P_ctx's own inputs, predict whether P_ctx's
error on each target frame will exceed lambda; then ask whether g (and the label itself) picks out the cup lifts.

Inputs (exactly what P_ctx sees for a chunk starting at frame s):
    x_ctx  real SD3 latents of frames s-8..s-1 (8 x 16 x 8 x 8)
    a_ctx  the actions that produced frames s-7..s-1 (a[s-8..s-2], 7 x 3) and
    a_tgt  the actions that produce the target frames s..s+15 (a[s-1..s+14], 16 x 3)
Output: 16 logits, one per target frame j: P(err[s, j] > lambda).
Label: err[s, j] = P_ctx's expected latent error at frame s+j (scripts/ctx_error_labels_sg.py); y = 1[err > lambda].
lambda: --lam-pct percentile of err over g-train rows (label-free).
Split by episode: 80 % g-train, 20 % g-test (all are WM training episodes).

Scoring on g-test episodes, per frame f (8 <= f < L-2): score(f) = mean over the predictions covering f
(chunks s = f-15..f) of sigmoid(logit); fires if score >= 0.5. The same for the realised label (mean of y over the
predictions of f), the ceiling a perfect g would reach. Target "lift time" = end-lift frames (phase end_lift).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
STORE, CACHE, H, K = "data/shellgame_train04s.zarr", "data/cache/shellgame_train04s_sd3_64px.zarr", 16, 8
PH = {"swap": 3, "end_lift": 4}

p = argparse.ArgumentParser()
p.add_argument("--labels", default="outputs/error_classifier_sg/ctx_errors.npz")
p.add_argument("--lam-pct", type=float, default=90)
p.add_argument("--future", default=None,
               help="P_z->future errors on the same chunks (ctx_error_labels_sg.py --model P_future): label becomes "
                    "delta = err_ctx - err_future > lambda")
p.add_argument("--calibrated", action="store_true",
               help="no positive re-weighting: g's output = how often the label is 1 in that situation")
p.add_argument("--fire", type=float, default=0.5, help="fire when the per-frame score >= this")
p.add_argument("--agg", choices=["mean", "max"], default="mean", help="per-frame score over the 16 predictions of a frame")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default="outputs/error_classifier_sg")
a = p.parse_args()
dev = torch.device(a.device)
torch.manual_seed(0)

d = dict(np.load(ROOT / a.labels))
if a.future:
    fu = np.load(ROOT / a.future)
    assert (fu["ep"] == d["ep"]).all() and (fu["start"] == d["start"]).all()
    d["err"] = d["err"] - fu["err"]                                       # delta: how much the memory helps
c = zarr.open_group(ROOT / CACHE, mode="r")
g = zarr.open_group(ROOT / STORE, mode="r")
ends = c["episode_ends"][:]
st0 = np.r_[0, ends[:-1]]
lat_all = c["latents"]
act_all = c["action"][:].astype(np.float32)
phase = g["phase"][:]

eps = d["episodes"]
rng = np.random.default_rng(0)
test_eps = set(rng.choice(eps, len(eps) // 5, replace=False).tolist())
is_test = np.array([e in test_eps for e in d["ep"]])
lam = float(np.percentile(d["err"][~is_test], a.lam_pct))

# inputs per row
glob_s = st0[d["ep"]] + d["start"]                                     # global index of the first target frame
need = np.unique((glob_s[:, None] + np.arange(-K, 0)[None]).ravel())
lat_np = lat_all.get_orthogonal_selection((need,)).astype(np.float32)
pos = np.searchsorted(need, glob_s[:, None] + np.arange(-K, 0)[None])
X = torch.from_numpy(lat_np)[torch.from_numpy(pos)]                    # (N, 8, 16, 8, 8)
A = torch.from_numpy(act_all[glob_s[:, None] + np.arange(-K, H - 1)[None]])   # a[s-8 .. s+14]: (N, 23, 3)
Y = torch.from_numpy((d["err"] > lam).astype(np.float32))              # (N, 16)


class G(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, stride=2, padding=1),
                                   nn.SiLU(), nn.Flatten(), nn.Linear(64 * 16, 256))
        self.head = nn.Sequential(nn.Linear(8 * 256 + 23 * 3, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(),
                                  nn.Linear(512, H))

    def forward(self, x, a):
        f = self.frame(x.flatten(0, 1)).reshape(x.shape[0], -1)
        return self.head(torch.cat([f, a.flatten(1)], 1))


model = G().to(dev)
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
tr = np.flatnonzero(~is_test)
te = np.flatnonzero(is_test)
Xd, Ad, Yd = X.to(dev), A.to(dev), Y.to(dev)
pos_w = torch.tensor(1.0 if a.calibrated else float((1 - Y[tr].mean()) / Y[tr].mean()), device=dev)
for epoch in range(a.epochs):
    model.train()
    for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 512)):
        b = torch.from_numpy(b).to(dev)
        loss = nn.functional.binary_cross_entropy_with_logits(model(Xd[b], Ad[b]), Yd[b], pos_weight=pos_w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 10 == 9 or epoch == a.epochs - 1:
        model.eval()
        with torch.no_grad():
            pr = torch.cat([torch.sigmoid(model(Xd[i], Ad[i])) for i in torch.from_numpy(te).to(dev).split(2048)])
        acc = ((pr > 0.5).float() == Yd[torch.from_numpy(te).to(dev)]).float().mean().item()
        print(f"epoch {epoch + 1}: train loss {loss.item():.3f}, g-test per-(chunk,frame) accuracy {acc:.3f}", flush=True)
model.eval()
with torch.no_grad():
    P = torch.cat([torch.sigmoid(model(Xd[i], Ad[i])) for i in torch.arange(len(Y), device=dev).split(2048)]).cpu()


def per_frame(values, rows, ep):
    """mean (or max) over the predictions covering each frame of one episode -> (L,) with nan where uncovered."""
    L = int(ends[ep] - st0[ep])
    f = (d["start"][rows][:, None] + np.arange(H)[None]).ravel()
    n = np.bincount(f, minlength=L)
    if a.agg == "max":
        v = np.full(L, -np.inf)
        np.maximum.at(v, f, values[rows].ravel())
    else:
        v = np.bincount(f, weights=values[rows].ravel(), minlength=L) / np.maximum(n, 1)
    v[n == 0] = np.nan
    v[L - 2:] = np.nan                                                  # tail frames: end-of-episode artefact
    return v


res = {"label": "delta" if a.future else "ctx", "agg": a.agg, "fire": a.fire, "lambda": lam, "lam_pct": a.lam_pct, "label_positive_rate_train": float(Y[tr].mean())}
stats = {k: dict(tp=0, fp=0, fn=0, tn=0, swap_fired=0, swap_n=0, lift_events=0, lift_events_hit=0, scores=[], truth=[])
         for k in ("g", "label")}
traces = {}
for ep in sorted(test_eps):
    rows = np.flatnonzero(d["ep"] == ep)
    ph = phase[st0[ep]:ends[ep]]
    for k, vals in (("g", P.numpy()), ("label", Y.numpy())):
        v = per_frame(vals, rows, ep)
        ok = ~np.isnan(v)
        fire = v >= (a.fire if k == "g" else 0.5)
        lift = ph == PH["end_lift"]
        s = stats[k]
        s["tp"] += int((fire & lift & ok).sum()); s["fp"] += int((fire & ~lift & ok).sum())
        s["fn"] += int((~fire & lift & ok).sum()); s["tn"] += int((~fire & ~lift & ok).sum())
        s["swap_fired"] += int((fire & (ph == PH["swap"]) & ok).sum()); s["swap_n"] += int(((ph == PH["swap"]) & ok).sum())
        s["scores"] += v[ok].tolist(); s["truth"] += lift[ok].tolist()
        on = np.flatnonzero(np.diff(np.r_[0, lift.astype(int)]) == 1)       # lift onsets
        for o in on:
            s["lift_events"] += 1
            s["lift_events_hit"] += int(fire[o:o + 8][ok[o:o + 8]].any())
        traces.setdefault(int(ep), {})[k] = v.tolist()

from sklearn.metrics import roc_auc_score  # noqa: E402
for k, s in stats.items():
    tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
    res[k] = dict(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1), accuracy=(tp + tn) / (tp + fp + fn + tn),
                  fired_fraction=(tp + fp) / (tp + fp + fn + tn), swap_frames_fired=s["swap_fired"] / max(s["swap_n"], 1),
                  lift_event_recall=s["lift_events_hit"] / max(s["lift_events"], 1),
                  auroc_lift_vs_rest=float(roc_auc_score(s["truth"], s["scores"])),
                  lift_frame_share=float(np.mean(s["truth"])))
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
tag = f"{'delta_' if a.future else ''}p{int(a.lam_pct)}_{a.agg}_fire{a.fire:g}{'_cal' if a.calibrated else ''}"
json.dump(res, open(out / f"scores_{tag}.json", "w"), indent=1)
json.dump(traces, open(out / f"traces_{tag}.json", "w"))
torch.save(model.state_dict(), out / f"g_{tag}.pt")
print(json.dumps(res, indent=1))

# figure: 8 g-test episodes, two per swap count
from matplotlib import pyplot as plt  # noqa: E402
from figure_style import HIGHLIGHT, MUTED, apply  # noqa: E402
apply()
ns = g["n_swaps"][:]
show = []
for k in (1, 2, 3, 4):
    show += [e for e in sorted(test_eps) if ns[e] == k][:2]
fig, axes = plt.subplots(len(show), 1, figsize=(6.4, 1.2 * len(show)), squeeze=False)
for r, ep in enumerate(show):
    ax = axes[r, 0]
    ph = phase[st0[ep]:ends[ep]]
    for i, f in enumerate(np.flatnonzero(ph == PH["end_lift"])):
        ax.axvspan(f - 0.5, f + 0.5, color="#cdb3ff", alpha=0.5, lw=0, label="cup lift" if (i == 0 and r == 0) else None)
    x = np.arange(len(ph))
    ax.plot(x, traces[ep]["label"], color=MUTED, lw=1.0, label=rf"realised label, {a.agg} over predictions (perfect $g$)" if r == 0 else None)
    ax.plot(x, traces[ep]["g"], color=HIGHLIGHT, lw=1.2, label=rf"$g$: {a.agg} of $P(\Delta > \lambda)$ over predictions" if a.future else rf"$g$: {a.agg} of $P(\mathrm{{err}} > \lambda)$" if r == 0 else None)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(7.5, len(ph) - 2.5)
    ax.set_ylabel(f"ep {ep}\n{int(ns[ep])} swap{'s' if ns[ep] > 1 else ''}", fontsize=8)
axes[-1, 0].set_xlabel("frame (20 Hz)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(out / f"traces_{tag}.png")
print(out / f"traces_{tag}.png")

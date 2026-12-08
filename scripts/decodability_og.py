"""How much CoM is in an OGBar v4 SMT memory z, and how decodable is it? (2026-11-24; c privileged, read-out only)

z_t = teacher over k5 steps 0..t at EVERY step t, for training episodes (default 0..399) and held-out 4500..4599.
Targets per step: c_view (CoM offset signed by which image side the bar's +x end is on, cm), its sign (heavy end left /
right in the image), |c| (cm). Read-outs, all 5-fold CV split by episode, fitted separately on training and held-out
episodes:
  ridge  linear, closed form on the GPU (standardised z, alpha 1e-2..1e5 picked on an inner split)
  knn    15-nearest-neighbour regression (standardised z, Euclidean)
  mlp    2 x 256 ReLU MLP (torch on the GPU, AdamW, early stopping on 10 % of the training fold)
  sign   accuracy of sign(c_view) from the same MLP with a logistic output (chance ~ 0.5)
Rows split by how many probe holds had ended before the step (0 / 1 / >= 2): what has been observable.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogbar.tilt import HALF_LENGTH, probe_events, project, quat_axis_x  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--train", default="0:400")
p.add_argument("--heldout", default="4500:4600", help="'' = training episodes only")
p.add_argument("--every", type=int, default=2, help="keep every n-th k5 step")
p.add_argument("--cache", default="data/cache/ogbar_v4_k5_sd3_64px.zarr")
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default=None)
a = p.parse_args()
model, ck = smt_from_checkpoint(ROOT / a.ckpt, map_location=a.device)
model.to(a.device)
g5 = zarr.open_group(ROOT / a.cache, mode="r")
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
RI = g5["raw_index"][:]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
er = st["episode_ends"][:].astype(np.int64); sr = np.r_[0, er[:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])


def collect(eps):
    Z, Y, G, NP = [], [], [], []
    for ep in eps:
        L = int(e5[ep] - s5[ep])
        x = model.norm_latent(torch.from_numpy(g5["latents"][s5[ep]:e5[ep]]).to(a.device))[None]
        av = model.norm_action(torch.from_numpy(g5["action"][s5[ep]:e5[ep]].astype(np.float32)).to(a.device))[None]
        ts = np.arange(0, L, a.every)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.teacher_z(x, model.incoming(av), torch.from_numpy(ts)[None].to(a.device))[0].float().cpu().numpy()
        r = RI[s5[ep] + ts]
        bp = st["bar_pos"].get_orthogonal_selection((r,)).astype(np.float64)
        ax = quat_axis_x(st["bar_quat"].get_orthogonal_selection((r,)).astype(np.float64))
        sgn = np.where(project(bp + HALF_LENGTH * ax)[:, 0] > project(bp - HALF_LENGTH * ax)[:, 0], 1.0, -1.0)
        c = 100 * float(st["com_offset"][sr[ep]])
        he = np.array(sorted(q["hold_end"] for q in probe_events(st, ep, sr, SN, GN)))
        Z.append(z); Y.append(c * sgn); G.append(np.full(len(ts), ep))
        NP.append(np.searchsorted(he, 5 * ts, side="right") if len(he) else np.zeros(len(ts), int))
    return np.concatenate(Z), np.concatenate(Y), np.concatenate(G), np.concatenate(NP)


DEV = torch.device(a.device)


def folds(g):
    return list(GroupKFold(5).split(np.zeros(len(g)), groups=g))


def std(Xtr, Xte):
    m, s = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    return (Xtr - m) / s, (Xte - m) / s


def ridge(Xtr, ytr, Xte, alphas=10.0 ** np.arange(-2, 6)):
    """Closed-form ridge on GPU; alpha picked on an inner split of the training fold (last 20 % of rows)."""
    n = len(Xtr); cut = int(0.8 * n)
    def fit(X, y, al):
        X1 = torch.cat([X, torch.ones(len(X), 1, device=DEV)], 1)
        A = X1.T @ X1 + al * torch.eye(X1.shape[1], device=DEV); A[-1, -1] -= al
        return torch.linalg.solve(A, X1.T @ y)
    pred = lambda W, X: torch.cat([X, torch.ones(len(X), 1, device=DEV)], 1) @ W
    best = min(alphas, key=lambda al: float(((pred(fit(Xtr[:cut], ytr[:cut], al), Xtr[cut:]) - ytr[cut:]) ** 2).mean()))
    return pred(fit(Xtr, ytr, best), Xte)


def knn(Xtr, ytr, Xte, k=15):
    out = []
    for i in range(0, len(Xte), 4096):
        d = torch.cdist(Xte[i:i + 4096], Xtr)
        out.append(ytr[d.topk(k, largest=False).indices].mean(1))
    return torch.cat(out)


def mlp(Xtr, ytr, Xte, logistic=False, epochs=60):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    n = len(Xtr); cut = int(0.9 * n); best, state = 1e9, None                 # early stopping on the last 10 %
    for ep in range(epochs):
        perm = torch.randperm(cut, device=DEV)
        for i in range(0, cut, 512):
            j = perm[i:i + 512]; o = net(Xtr[j]).squeeze(-1)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(o, ytr[j]) if logistic
                    else ((o - ytr[j]) ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            o = net(Xtr[cut:]).squeeze(-1)
            v = float(torch.nn.functional.binary_cross_entropy_with_logits(o, ytr[cut:]) if logistic
                      else ((o - ytr[cut:]) ** 2).mean())
        if v < best:
            best, state = v, {k_: t.clone() for k_, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        o = net(Xte).squeeze(-1)
    return torch.sigmoid(o) if logistic else o


def cv(fn, Z, y, g, **kw):
    Zt, yt = torch.from_numpy(Z).float().to(DEV), torch.from_numpy(y).float().to(DEV)
    pred = torch.zeros(len(y), device=DEV)
    for tr, te in folds(g):
        tr, te = torch.from_numpy(tr).to(DEV), torch.from_numpy(te).to(DEV)
        Xtr, Xte = std(Zt[tr], Zt[te])
        pred[te] = fn(Xtr, yt[tr], Xte, **kw)
    return pred.cpu().numpy()


def r2(p_, y, m):
    return float(1 - ((p_[m] - y[m]) ** 2).mean() / y[m].var())


res = {"ckpt": a.ckpt, "step": int(ck.get("step", 0))}
print(f"{a.ckpt} step {res['step']}")
print("| episodes | probes ended before the step | rows | ridge R² c_view | kNN R² | MLP R² | sign accuracy | ridge R² abs c |")
print("|---|---|---|---|---|---|---|---|")
for name, spec in [("train", a.train)] + ([("held-out", a.heldout)] if a.heldout else []):
    Z, y, g, npb = collect(np.arange(*(int(v) for v in spec.split(":"))))
    pr = cv(ridge, Z, y, g)
    pk = cv(knn, Z, y, g)
    pm = cv(mlp, Z, y, g)
    ps = cv(mlp, Z, (y > 0).astype(np.float32), g, logistic=True)
    pa = cv(ridge, Z, np.abs(y), g)
    for lab, m in (("all", np.ones(len(y), bool)), ("0", npb == 0), ("1", npb == 1), ("≥ 2", npb >= 2)):
        row = dict(rows=int(m.sum()), ridge=r2(pr, y, m), knn=r2(pk, y, m), mlp=r2(pm, y, m),
                   sign=float(((ps[m] > 0.5) == (y[m] > 0)).mean()), abs_ridge=r2(pa, np.abs(y), m))
        res[f"{name}/{lab}"] = row
        print(f"| {name} | {lab} | {row['rows']} | {row['ridge']:.2f} | {row['knn']:.2f} | {row['mlp']:.2f} | "
              f"{row['sign']:.2f} | {row['abs_ridge']:.2f} |", flush=True)
if a.out:
    json.dump(res, open(ROOT / a.out, "w"), indent=1)

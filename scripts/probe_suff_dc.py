"""Sufficiency checks of a cube-drawer (v3red, k5) SMT memory z on TRAINING episodes (user 2026-11-28; contents are
privileged, read-out only).

    pixi run python scripts/probe_suff_dc.py CKPT [CKPT ...] [--n 2000] [--device cuda:0] [--tag a4k20]

Per episode (n training episodes drawn from 0-4499, seed 0; the same for every checkpoint):
  t_he = the last k5 step at or before `hidden_end` (drawer closed, contents unseen for 50-400 raw frames)
  z    = teacher z_{t_he} (frames 0..t_he, real actions)
(1) PROBES of the drawer contents from z, 5-fold cross-validated across episodes, features standardised:
      linear = logistic regression (one per slot), MLP 256 x 256 classifier, kNN 15 (Euclidean)
    targets: occupancy of each of the 4 slots (v3red: every cube red, so "which slots hold a cube") at hidden_end.
    slot acc = mean over the 4 slots of the accuracy; exact = all 4 slots right; count acc = number of cubes right
    (sum of the predicted slots). Majority = always predict each slot's most common value.
(2) DECODER on the opening: the future head from z_{t_he} with the REAL frames and actions after t_he fed causally
    (as in training), error on the target frames of the open window (raw frame in [pull start, first_open], cache key
    open_window) = squared error per latent number, mean over those frames. Reported with z and with z swapped for
    another episode's (rolled by one), and the gap (memory gain on the opening, > 0 = z helps).
Appends to figures/drawercube_suff/probe_suff_<tag>.csv.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--n", type=int, default=2000)
p.add_argument("--episodes", default="0:4500")
p.add_argument("--device", default="cuda:0")
p.add_argument("--tag", default="a4k20")
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()

K5 = ROOT / "data/cache/drawercube_v3red_k5_sd3_64px.zarr"
STORE = ROOT / "data/drawercube_v3red_train.zarr"
g = zarr.open_group(K5, mode="r")
e5 = g["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]; RI = g["raw_index"][:]
OW = g["open_window"][:].astype(bool)
st = zarr.open_group(STORE, mode="r"); er = st["episode_ends"][:]; sr = np.r_[0, er[:-1]]
E = [json.loads(l) for l in open(STORE / "episodes.jsonl")]
pool = np.arange(*(int(v) for v in a.episodes.split(":")))
eps = np.sort(np.random.default_rng(0).choice(pool, min(a.n, len(pool)), replace=False))
t_he = np.array([int(np.searchsorted(RI[s5[i]:e5[i]], sr[i] + E[i]["marks"]["hidden_end"], side="right") - 1) for i in eps])
occ = (st["content"].get_orthogonal_selection((sr[eps] + np.array([E[i]["marks"]["hidden_end"] for i in eps]),))[:, 0]
       >= 0).astype(int)                                                                   # (n, 4)
print(f"{len(eps)} training episodes; t_he median {np.median(t_he):.0f} k5 steps; cubes in drawer "
      f"{np.bincount(occ.sum(1), minlength=5)} (0..4)", flush=True)


def probes():
    return dict(linear=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
                nonlinear=make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 256), alpha=1e-3,
                                                                        early_stopping=True, max_iter=500, random_state=0)),
                kNN=make_pipeline(StandardScaler(), KNeighborsClassifier(15)))


out = ROOT / f"figures/drawercube_suff/probe_suff_{a.tag}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
if not out.exists():
    out.write_text("ckpt,train_step,n_eps,probe,slot_acc,exact,count_acc,open_err,open_err_swap,open_gain\n")
maj = (occ.mean(0) >= 0.5).astype(int)
print(f"majority: slot acc {(occ == maj).mean():.3f}  exact {(occ == maj).all(1).mean():.3f}  "
      f"count acc {(occ.sum(1) == maj.sum()).mean():.3f}", flush=True)
dev = torch.device(a.device)
for ck_path in a.ckpts:
    m, ck = smt_from_checkpoint(ROOT / ck_path, map_location=dev)
    m.to(dev).eval()
    Z, oe, os_ = [], [], []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
        for b0 in range(0, len(eps), a.batch):
            ee, tt = eps[b0:b0 + a.batch], t_he[b0:b0 + a.batch]
            L = (e5[ee] - s5[ee]).astype(int)
            S = int(L.max())
            x = torch.zeros(len(ee), S, m.D, device=dev); av = torch.zeros(len(ee), S, m.A, device=dev)
            ow = torch.zeros(len(ee), S, dtype=torch.bool, device=dev)
            for r, k in enumerate(ee):
                x[r, :L[r]] = m.norm_latent(torch.from_numpy(g["latents"][s5[k]:e5[k]]).to(dev))
                av[r, :L[r]] = m.norm_action(torch.from_numpy(g["action"][s5[k]:e5[k]].astype(np.float32)).to(dev))
                ow[r, :L[r]] = torch.from_numpy(OW[s5[k]:e5[k]]).to(dev)
            t = torch.from_numpy(tt).to(dev).long(); length = torch.from_numpy(L).to(dev).long()
            z = m.teacher_z(x, m.incoming(av), t[:, None], window=max(m.window, S))[:, 0]
            Z.append(z.float().cpu().numpy())
            tgt_i, _ = m.future_index(t, S)
            target = torch.gather(x, 1, tgt_i.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            sel = torch.gather(ow, 1, tgt_i)
            for zz, acc in ((z, oe), (z.roll(1, 0), os_)):
                pred, valid = m.decode(zz, x, av, t, length)
                err = (pred.float() - target).pow(2).mean(-1)
                w = (sel & valid).float()
                acc.append(((err * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy())
    z = np.concatenate(Z); oe = np.concatenate(oe); os_ = np.concatenate(os_)
    dec = (oe.mean(), os_.mean(), os_.mean() - oe.mean())
    print(f"{ck_path} step {ck.get('step')}: open-window decoder error {dec[0]:.4f}, z swapped {dec[1]:.4f}, "
          f"memory gain {dec[2]:+.4f}", flush=True)
    kf = KFold(5, shuffle=True, random_state=0)
    for name in probes():
        pred = np.zeros_like(occ)
        for tr, te in kf.split(z):
            for s in range(4):
                y = occ[tr, s]
                if len(np.unique(y)) == 1:
                    pred[te, s] = y[0]; continue
                pred[te, s] = probes()[name].fit(z[tr], y).predict(z[te])
        row = ((pred == occ).mean(), (pred == occ).all(1).mean(), (pred.sum(1) == occ.sum(1)).mean())
        print(f"  {name:9s}: slot acc {row[0]:.3f}  exact {row[1]:.3f}  count acc {row[2]:.3f}", flush=True)
        with out.open("a") as f:
            f.write(f"{ck_path},{ck.get('step')},{len(eps)},{name}," + ",".join(f"{v:.4f}" for v in (*row, *dec)) + "\n")
    del m
    torch.cuda.empty_cache()

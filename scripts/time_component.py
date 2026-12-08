"""How much of a memory is just elapsed time? (user 2026-12-06: "if it is going through latent then there is a component
of time. We need to kill this component of time!")

For a memory m_t (per k5 step t of an episode) over many episodes:
  - time share = Var_t(E_episodes[m_t | t]) / Var(m_t), summed over dims: the share of the memory's variance that is the
    population-average trajectory over time (the same for every episode, i.e. carries no episode information);
  - t read-out: R^2 of the step index t (and of log(1 + t)) from m_t, 15-NN, 5-fold by episode;
  - c read-out after removing the time share: CoM R^2 from m_t - E[m | t] (does the episode information survive?).
Memories: the KL stage-11 teacher target z (smt_z/ogv5_gkl11_mu512), its carried versions (residual and GRU+stitch
updaters); on v5 play episodes 4500-4999 (held-out; the only place targets exist).

    OGBAR_VER=v5 pixi run python scripts/time_component.py
-> outputs/com_post/time_component.{json,md}
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--target", action="append", default=[], help="label=smt_z/<key> (a cached teacher target)")
ap.add_argument("--updater", action="append", default=[], help="label=path/to/updater.pt (carried)")
ap.add_argument("--out", default="outputs/com_post/time_component")
ap.add_argument("--device", default="cuda:0")
A = ap.parse_args()
sys.argv = ["gcbc_v2.py", "train", "--device", A.device]
spec = importlib.util.spec_from_file_location("g", ROOT / "scripts/gcbc_v2.py"); g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
c5 = zarr.open_group(ROOT / "data/cache/ogbar_v5_k5_sd3_64px.zarr", mode="r")
ends = c5["episode_ends"][:].astype(np.int64); starts = np.r_[0, ends[:-1]]; lengths = ends - starts
eps = np.arange(4500, 5000)
rows = np.concatenate([np.arange(starts[e], ends[e]) for e in eps])
tt = np.concatenate([np.arange(lengths[e]) for e in eps]); grp = np.concatenate([np.full(lengths[e], e) for e in eps])
st = zarr.open_group(ROOT / "data/ogbar_v5_train.zarr", mode="r")
RI = c5["raw_index"][:]
cc = st["com_offset"].get_orthogonal_selection((RI[rows],)).astype(np.float64)


def carried(path):
    u = g.Updater(torch.load(ROOT / path, map_location="cpu", weights_only=False)["model"]).to(g.dev).eval()
    out = np.zeros((len(rows), int(u.b0.shape[0])), np.float32); k = 0
    with torch.no_grad():
        for e in eps:
            lat = torch.from_numpy(c5["latents"][starts[e]:ends[e]]).to(g.dev)[None]
            act = torch.from_numpy(c5["action"][starts[e]:ends[e]].astype(np.float32)).to(g.dev)[None]
            act = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1)       # step j sees raw actions 5j-5 .. 5j-1
            b = u.unroll(lat, act)[0].float().cpu().numpy(); out[k:k + len(b)] = b; k += len(b)
    return out


def knn_r2(X, y):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, grp):
        pred[te] = KNeighborsRegressor(15).fit(X[tr][::3], y[tr][::3]).predict(X[te])
    return float(1 - ((pred - y) ** 2).mean() / y.var())


def analyse(X):
    T = int(tt.max()) + 1
    mu_t = np.zeros((T, X.shape[1])); n_t = np.bincount(tt, minlength=T)
    np.add.at(mu_t, tt, X); mu_t /= np.maximum(n_t, 1)[:, None]
    tot = X.var(0).sum(); trend = mu_t[tt]
    Xd = X - trend
    return dict(time_share=float(((trend - X.mean(0)) ** 2).mean(0).sum() / tot), t_r2=knn_r2(X, tt.astype(float)),
                logt_r2=knn_r2(X, np.log1p(tt)), c_r2=knn_r2(X, cc), c_r2_time_removed=knn_r2(Xd, cc),
                t_r2_time_removed=knn_r2(Xd, tt.astype(float)))


res = {}
if A.target or A.updater:
    mems = {}
    for spec_ in A.target:
        lab, key = spec_.split("=", 1)
        mems[lab] = (lambda k=key: c5[k].get_orthogonal_selection((rows,)).astype(np.float32))
    for spec_ in A.updater:
        lab, path = spec_.split("=", 1)
        mems[lab] = (lambda pth=path: carried(pth))
else:
    mems = {"z target (KL stage 11 teacher)": lambda: c5["smt_z/ogv5_gkl11_mu512"].get_orthogonal_selection((rows,)).astype(np.float32),
            "z carried, residual updater": lambda: carried("outputs/com_post/ogpost5_gkl11_res_s0/updater.pt"),
            "z carried, GRU + 3-episode unrolls": lambda: carried("outputs/com_post/ogpost5_gkl11_gru_s_s0/updater.pt")}
lines = ["| memory | time share of variance | R2(t) | R2(log t) | R2(c) | R2(c), time removed | R2(t), time removed |",
         "|---|---|---|---|---|---|---|"]
for name, f in mems.items():
    r = analyse(f()); res[name] = r
    lines.append(f"| {name} | {r['time_share']:.3f} | {r['t_r2']:.2f} | {r['logt_r2']:.2f} | {r['c_r2']:.2f} | "
                 f"{r['c_r2_time_removed']:.2f} | {r['t_r2_time_removed']:.2f} |")
    print(lines[-1], flush=True)
hdr = ["# Time component of the memories (v5 play episodes 4500-4999, k5 steps 0-199)", "",
       "time share = variance of the across-episode mean trajectory E[m | t] / total variance (summed over dims); R2(.) = "
       "15-NN read-out, 5-fold by episode; 'time removed' = m_t - E[m | t].", ""]
(ROOT / f"{A.out}.md").write_text("\n".join(hdr + lines) + "\n")
(ROOT / f"{A.out}.json").write_text(json.dumps(res, indent=1) + "\n")

"""Probe the RMBench memory for the shown object (docs/RMBENCH_OBSERVE_METHOD.md §6).

    pixi run python scripts/rmb_probe.py --run kl_s0 --stages m1 13 15 --device cuda:1

For each stage with a DMT dir (outputs/rmb_mem/<run>/dmt_<stage>/): the teacher centre mu_t and the carried b_t on
(a) the 50 demos as recorded and (b) the same demos with only ONE shelf frame (frame 0, then frame 44 onwards: what eval
shows). Read-outs at frame 43 (last shelf frame; full demos only), frame 60 (hidden, before any movement) and the mean
over the hidden frames 44-68. Logistic regression on standardised features, 5-fold CV over episodes (labels from
scripts/rmbench_labels.py; never used in training). Control: the same probe on the mean-pooled DINO of all 4 cameras at
frame 60. Writes outputs/rmb_mem/<run>/probe.json and prints a table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rmbench_mem.model import Updater  # noqa: E402
from rmb_dmt import load_stage, run_cache  # noqa: E402
from rmb_mem import OUT, Data  # noqa: E402

WALL = 44


def labels(path):
    L = json.load(open(path))
    L = L["episodes"] if isinstance(L, dict) else L          # manifest (scripts/rmbench_manifest.py) or label list
    cls = [l["names"][l["target_idx"]] for l in L]
    mesh = [f'{l["names"][l["target_idx"]]}#{l["ids"][l["target_idx"]]}' for l in L]
    xs = [np.array([p[0] for p in l["xy"]]) for l in L]
    slot = [int(np.argsort(np.argsort(x))[l["target_idx"]]) for x, l in zip(xs, L)]
    side = [int(x[l["target_idx"]] < 0) for x, l in zip(xs, L)]
    enc = lambda v: np.unique(v, return_inverse=True)[1]
    return dict(cls=enc(cls), mesh=enc(mesh), slot=np.array(slot), side=np.array(side),
                cls_name=np.array(cls), mesh_name=np.array(mesh))          # names: comparable across sets


def cv_acc(X, y, seed=0):
    counts = np.bincount(y)
    kf = StratifiedKFold(5, shuffle=True, random_state=seed) if counts[counts > 0].min() >= 5 \
        else KFold(5, shuffle=True, random_state=seed)
    accs = []
    for tr, te in kf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(X[tr], y[tr])
        accs.append(float((clf.predict(X[te]) == y[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


@torch.no_grad()
def run_rows(model, upd, D, rows_list):
    """Teacher mu and carried b over arbitrary per-episode row lists -> lists of (len, d) arrays."""
    mus, bs = [], []
    dev = D.dev
    for rows in rows_list:
        r = torch.tensor(rows)
        patches = D.patch[r].to(dev)[None]
        q, act = D.q[r.to(dev)][None], D.act[r.to(dev)][None]
        L = torch.tensor([len(rows)], device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            mu, _ = model.memory(patches, q, act, L)
            b = upd.unroll(upd.encode(D.pooled[r].to(dev)[None].float(), q), act)
        mus.append(mu[0].float().cpu().numpy())
        bs.append(b[0].float().cpu().numpy())
    return mus, bs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stages", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--labels", default=None, help="label json; default: the cache's manifest, else the 50-demo labels")
    a = p.parse_args()
    cache = run_cache(a.run)
    D = Data(cache, a.device, lazy=True)
    man = json.load(open(Path(cache) / "meta.json")).get("manifest")
    Y = labels(a.labels or man or str(ROOT / "data/rmbench/observe_and_pickup_labels.json"))
    Y = {k: v for k, v in Y.items() if not k.endswith("_name")}
    chance = {k: float(np.bincount(v).max() / len(v)) for k, v in Y.items()}
    full_rows = [list(range(s, e)) for s, e in zip(D.starts, D.ends)]
    k1_rows = [[s] + list(range(s + WALL, e)) for s, e in zip(D.starts, D.ends)]
    res = dict(chance=chance, stages={})
    ctrl = np.stack([D.pooled[s + 60].float().mean(0).numpy() for s in D.starts])
    res["control_x60"] = {k: cv_acc(ctrl, y) for k, y in Y.items()}
    for st in a.stages:
        model = load_stage(a.run, st, a.device)
        ck = torch.load(OUT / a.run / f"dmt_{st}" / "updater.pt", map_location=a.device)
        upd = Updater(d_mem=ck["d_mem"]).to(a.device).eval()
        upd.load_state_dict(ck["updater"])
        mu_f, b_f = run_rows(model, upd, D, full_rows)
        mu_1, b_1 = run_rows(model, upd, D, k1_rows)
        feats = {
            "mu full f43": [m[43] for m in mu_f], "mu full f60": [m[60] for m in mu_f],
            "mu full hidden": [m[44:69].mean(0) for m in mu_f],
            "mu 1shelf f60": [m[60 - WALL + 1] for m in mu_1], "mu 1shelf hidden": [m[1:26].mean(0) for m in mu_1],
            "b full f43": [m[43] for m in b_f], "b full f60": [m[60] for m in b_f],
            "b full hidden": [m[44:69].mean(0) for m in b_f],
            "b 1shelf f60": [m[60 - WALL + 1] for m in b_1], "b 1shelf hidden": [m[1:26].mean(0) for m in b_1],
        }
        res["stages"][st] = {name: {k: cv_acc(np.stack(F), y) for k, y in Y.items()} for name, F in feats.items()}
    json.dump(res, open(OUT / a.run / "probe.json", "w"), indent=1)
    keys = list(Y)
    print("chance", {k: round(v, 2) for k, v in chance.items()})
    print("control x60", {k: round(v[0], 2) for k, v in res["control_x60"].items()})
    for st, d in res["stages"].items():
        for name, r in d.items():
            print(f"stage {st:>5} {name:18s} " + "  ".join(f"{k} {r[k][0]:.2f}±{r[k][1]:.2f}" for k in keys))


if __name__ == "__main__":
    main()

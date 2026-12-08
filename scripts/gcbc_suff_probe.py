"""Sufficiency probe for a carried memory on the info-gathering expert data (2026-12-05).

At every expert DECISION point (right after a tilted probe has been put down: the bar lies flat, the gripper is still
at the old probe point), the expert's next grip is the middle of the interval implied by ALL tilts so far, a
deterministic function of the history (ideal error 0). A 2-layer MLP (5-fold by episode) reads it, and the true CoM c,
from the memory alone, from the 2 frames a memoryless policy sees, or both. Probes are for evaluation only.

    OGBAR_VER=v5 pixi run python scripts/gcbc_suff_probe.py --mem dmt=outputs/com_post/ogpost5_a4rr_infomix_b8_s0/updater.pt \
        --mem imprint_s0=outputs/gcbc/v2_imprint_s0/policy.pt
A .pt under outputs/gcbc/ is a policy checkpoint: its jointly trained updater (EMA) is used.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--mem", action="append", default=[], help="name=path (updater.pt or a gcbc policy.pt)")
ap.add_argument("--kf", action="append", default=[], help="name=gcbc run dir of a P_key-frames policy (its encoder, EMA)")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--out", default="outputs/gcbc/suff_probe.json")
A = ap.parse_args()
sys.argv = ["gcbc_v2.py", "train", "--device", A.device]
spec = importlib.util.spec_from_file_location("g", ROOT / "scripts/gcbc_v2.py"); g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
from ogbar.play import SEGMENTS  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

D = g.load_data()
st = zarr.open_group(str(ROOT / "data/ogbar_v5_search.zarr"), "r"); seg = st["segment_type"][:]
gs_all = st["grasp_offset_s"][:] * 100
meta = {m["episode_index"]: m for m in map(json.loads, open(ROOT / "data/ogbar_v5_search_episodes.jsonl"))}
PR = SEGMENTS.index("probe")
E, T, NEXT, C, KK = [], [], [], [], []
for e in np.r_[D["tr"], D["val"]]:
    s0, e1 = D["starts"][e], D["ends"][e]; sg = seg[s0:e1]; gs = gs_all[s0:e1]
    runs, t = [], 0
    while t < len(sg):                                  # one run = one probe (a new grip point starts a new run)
        if sg[t] == PR:
            u = t
            while u + 1 < len(sg) and sg[u + 1] == PR and not abs(gs[u + 1] - gs[u]) > 0.05:
                u += 1
            runs.append((t, u)); t = u + 1
        else:
            t += 1
    used = set()
    for d in meta[e]["search"]:
        if d["level"]:
            continue
        cand = [r for r in runs if r not in used and abs(np.nanmedian(gs[r[0]:r[1] + 1]) - d["s"]) < 0.3]
        if not cand:
            continue
        r = cand[0]; used.add(r); tt = s0 + r[1] + 1
        if tt < e1:
            E.append(e); T.append(tt); NEXT.append(0.5 * (d["lo"] + d["hi"])); C.append(meta[e]["c_cm"]); KK.append(d["k"])
E, T, NEXT, C, KK = map(np.array, (E, T, NEXT, C, KK))
ue = np.array(sorted(set(E)))
print(f"{len(T)} decision points in {len(ue)} episodes; by probe index {np.bincount(KK).tolist()}", flush=True)


def updater_from(path):
    ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    if "updater_ema" in ck:
        upd = g.Updater(torch.load(ROOT / ck["args"]["updater"], map_location="cpu", weights_only=False)["model"])
        upd.load_state_dict(ck["updater_ema"])
    else:
        upd = g.Updater(ck["model"])
    return upd.to(g.dev).eval()


feats = {}
u0 = updater_from(A.mem[0].split("=", 1)[1]) if A.mem else updater_from("outputs/com_post/ogpost5_a4rr_infomix_b8_s0/updater.pt")
with torch.no_grad():                                    # frame features: the first updater's frame encoder
    xn = u0.encode(D["lat"][torch.from_numpy(T)].to(g.dev)).cpu().numpy()
    xp = u0.encode(D["lat"][torch.from_numpy(np.maximum(T - 5, D["starts"][E]))].to(g.dev)).cpu().numpy()
feats["frames x_t-5, x_t (no memory)"] = np.c_[xp, xn]
for spec_ in A.mem:
    nm, path = spec_.split("=", 1)
    upd = updater_from(path); g.MD = int(upd.b0.shape[0])
    feats[nm] = g.all_b(upd, D, ue)[torch.from_numpy(T)].numpy()
for spec_ in A.kf:                                       # P_key-frames: event log up to t-1 -> 512-d z
    nm, run = spec_.split("=", 1); ck = torch.load(ROOT / run / "policy.pt", map_location="cpu", weights_only=False)
    if "ev" not in D:
        g.load_events(D, ck["args"]["student"])
    S = {k: v.to(g.dev) for k, v in torch.load(ROOT / run / "stats.pt").items()}
    upd = g.KFMem(D["ev"]["n_cls"]).to(g.dev).eval(); upd.load_state_dict(ck["updater_ema"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        feats[nm] = np.concatenate([upd(*g.kf_inputs(D, S, T[i:i + 256])).float().cpu().numpy()
                                    for i in range(0, len(T), 256)])
res = dict(n=int(len(T)), episodes=int(len(ue)), expert_interval_mid_vs_c_cm=float(np.abs(NEXT - C).mean()), rows=[])
for tname, y in (("next_grip", NEXT), ("com", C)):
    print(f"== {tname}: predict-mean |err| {np.abs(y - y.mean()).mean():.2f} cm", flush=True)
    for nm, X in feats.items():
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, E):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            m = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=600, early_stopping=True, random_state=0)
            pred[te] = m.fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
        err = np.abs(pred - y)
        row = dict(target=tname, features=nm, mae_cm=float(err.mean()), median_cm=float(np.median(err)),
                   r2=float(1 - ((pred - y) ** 2).mean() / y.var()),
                   mae_by_k={int(k): float(err[KK == k].mean()) for k in range(5) if (KK == k).sum() > 30})
        res["rows"].append(row)
        print(f"  {nm:32s} |err| {row['mae_cm']:5.2f} cm (median {row['median_cm']:.2f}), R2 {row['r2']:.3f}, by probe "
              + " ".join(f"k{k}:{v:.1f}" for k, v in row["mae_by_k"].items()), flush=True)
(ROOT / A.out).write_text(json.dumps(res, indent=1) + "\n")
print("wrote", A.out)

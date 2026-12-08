"""Decoded belief around the CoM flip (user 2026-12-05, "it should pick it up and be like wtf").

1. Read-out: a 2-layer MLP maps each memory (dmt b, imprint b, P_key-frames z; raw, as logged in the rollouts) to the
   true CoM c (cm), fitted on the expert demos (every 5th frame of the training episodes, c constant there). It is only
   a lens: it reports what c the memory currently encodes.
2. Applied to the memory traces logged in the flip rollouts (gcbc_v2.py rollout --flip --tag flip): b every 5 frames,
   P_key-frames z at every re-plan (every 20 frames). Bar-runs that were flipped and have |c| >= 4.5 cm, both seeds.
3. Plot: decoded c * sign(c_old) / |c_old| against frames since the flip (old CoM = +1, new CoM = -1); median over
   bar-runs with the interquartile band; the true c (black) for reference.

    OGBAR_VER=v5 pixi run python scripts/gcbc_flip_belief.py
-> figures/gcbc_flip/belief_flip.{png,pdf}, outputs/gcbc/flip_belief.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--n-fit", type=int, default=60000)
A = ap.parse_args()
sys.argv = ["gcbc_v2.py", "train", "--device", A.device]
spec = importlib.util.spec_from_file_location("g", ROOT / "scripts/gcbc_v2.py"); g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
sys.path.insert(0, str(ROOT / "scripts"))
import figure_style  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

D = g.load_data()
G = ROOT / "outputs/gcbc"
rng = np.random.default_rng(0)
tr = np.array(D["tr"])
rows = np.concatenate([np.arange(D["starts"][e], D["ends"][e], g.K) for e in tr])
rows = np.sort(rng.choice(rows, min(A.n_fit, len(rows)), replace=False))
C = 100 * D["com"][rows]
ARMS = [("dmt", "b: frozen DMT updater (world model)", figure_style.HIGHLIGHT),
        ("imprint", "b: IMPRINT fine-tuned", figure_style.INTERESTING[0]),
        ("keyframes", "P_key-frames", "#0d948f")]
W = np.arange(-100, 801, 20)                                # frames since the flip, binned every 20
res = {}


def readout(X):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=400, early_stopping=True, random_state=0).fit((X - mu) / sd, C)
    return lambda Z: m.predict((np.asarray(Z) - mu) / sd), float(m.best_validation_score_)


curves = {}
for arm, lab, col in ARMS:
    tr_all = []
    for s in (0, 1):
        run = f"v2_{arm}_s{s}"; ck = torch.load(G / run / "policy.pt", map_location="cpu", weights_only=False)
        if arm == "keyframes":
            if "ev" not in D:
                g.load_events(D, ck["args"]["student"])
            S = {k: v.to(g.dev) for k, v in torch.load(G / run / "stats.pt").items()}
            upd = g.KFMem(D["ev"]["n_cls"]).to(g.dev).eval(); upd.load_state_dict(ck["updater_ema"])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                X = np.concatenate([upd(*g.kf_inputs(D, S, rows[i:i + 512])).float().cpu().numpy() for i in range(0, len(rows), 512)])
        else:
            u = g.Updater(torch.load(ROOT / ck["args"]["updater"], map_location="cpu", weights_only=False)["model"])
            if arm == "imprint":
                u.load_state_dict(ck["updater_ema"])
            u = u.to(g.dev).eval(); g.MD = int(u.b0.shape[0])
            with torch.no_grad():
                X = g.all_b(u, D, tr)[torch.from_numpy(rows)].numpy()
        f, r2 = readout(X); res[f"{run}_readout_r2_val"] = r2
        for l in sum([open(p).readlines() for p in sorted((G / run).glob("rollout_flip_s*.jsonl"))], []):
            r = json.loads(l)
            if r["flip_t"] is None or abs(r["com_offset_cm"]) < 4.5:
                continue
            if arm == "keyframes":
                p = G / run / "ztrace_flip" / f"bar{r['bar']:04d}.npy"
                if not p.exists():
                    continue
                z = np.load(p); t, Z = z[:, 0], z[:, 1:]
            else:
                Z = np.array(r["b_trace"]); t = g.K * np.arange(len(Z))
            y = f(Z) * np.sign(r["com_offset_cm"]) / abs(r["com_offset_cm"])
            tr_all.append(np.interp(W, t - r["flip_t"], y, left=np.nan, right=np.nan))
    Y = np.array(tr_all) if tr_all else np.zeros((0, len(W))); curves[arm] = Y
    if not len(Y):
        continue
    res[arm] = dict(n=len(Y), median=np.nanmedian(Y, 0).round(3).tolist(),
                    at_minus20=float(np.nanmedian(Y[:, W == -20])), at_plus400=float(np.nanmedian(Y[:, W == 400])))
    print(arm, len(Y), "median decoded (old=+1,new=-1) at -20:", res[arm]["at_minus20"], "+400:", res[arm]["at_plus400"], flush=True)

import matplotlib.pyplot as plt  # noqa: E402
figure_style.apply(11)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot([W[0], 0, 0, W[-1]], [1, 1, -1, -1], color="#000000", lw=1.5, label="true CoM")
for arm, lab, col in ARMS:
    Y = curves[arm]
    if not len(Y):
        continue
    ax.fill_between(W, np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0), color=col, alpha=0.15, lw=0)
    ax.plot(W, np.nanmedian(Y, 0), color=col, lw=2, label=f"{lab} (n {len(Y)})")
ax.set_xlabel("frames since the CoM flip (20 Hz)"); ax.set_ylabel("CoM decoded from memory\n(+1 = old CoM, -1 = new)")
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.text(0.01, -0.06, "Decoded c = 2-layer MLP read-out of the memory (raw b or z) fitted to the true c on expert demos; shown as "
         "c * sign(c_old) / |c_old|. Median over flipped bar-runs with |c| >= 4.5 cm (2 policy seeds, 200 bars); band = IQR.",
         fontsize=8, color="#6b6b6b", wrap=True)
out = ROOT / "figures/gcbc_flip"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "belief_flip.png", dpi=170, bbox_inches="tight"); fig.savefig(out / "belief_flip.pdf", bbox_inches="tight")
(G / "flip_belief.json").write_text(json.dumps(res, indent=1) + "\n")
print("wrote", out / "belief_flip.png")

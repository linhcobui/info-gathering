"""Does the SD3 latent (or its slow-feature coordinates) line up with the hidden CoM offset c? (2026-11-30)

For the 500 held-out OGBar v4 episodes (4500-4999), take ONE frame per episode:
  (a) frame 100 (whatever the robot is doing then),
  (b) the middle frame of the hold of the episode's first probe (bar lifted; c acts through the tilt).
Representations: raw standardised SD3 latent (1,024), the paper's P_slow coordinates (C-whitened SFA, dt 1, k 42) and
within-episode SFA coordinates (dt 1, k 8), all fitted on training episodes (outputs/slow_error/). PCA is fitted on
those 500 frames. Reported: Pearson r of PC1..PC5 with c, and the 5-fold cross-validated R^2 of a ridge read-out of c
from the whole representation (the best any LINEAR map does). Privileged c / tilt for scoring only.

    pixi run python scripts/slow_error_com_pca.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import slow_error as se  # noqa: E402
import slow_error_loop as sl  # noqa: E402
from figure_style import FAINT, HIGHLIGHT, MUTED, apply  # noqa: E402
from ogbar.tilt import image_tilt, probe_events  # noqa: E402

se.MU, se.SD = se.channel_stats()
OUT = ROOT / "figures/slow_error"
OUT.mkdir(parents=True, exist_ok=True)

eps = np.arange(4500, 5000)
rows = {"frame 100": [], "mid-hold, first probe": []}
for e in eps:
    s0, L = int(se.STARTS[e]), int(se.ENDS[e] - se.STARTS[e])
    if L > 100:
        rows["frame 100"].append((e, s0 + 100))
    pr = [q for q in probe_events(se.g, e, se.STARTS, se.SN, se.GN) if q["hold_end"] - q["hold_start"] >= 20]
    if pr:
        rows["mid-hold, first probe"].append((e, s0 + (pr[0]["hold_start"] + pr[0]["hold_end"]) // 2))

# representations
sfa = np.load(se.OUT / "sfa_linear.npz")
A_paper = sfa["W"] @ sfa["R_dt1"][:, :42]
st = sl.stats()
W, _, R, _ = sl.sfa_basis(st["covw"], st["cd1"])
A_within = W @ R[:, :8]
reps = {"raw SD3 latent (1,024)": lambda x: x, "paper P_slow coords (k 42)": lambda x: x @ A_paper,
        "within-episode SFA coords (k 8)": lambda x: x @ A_within}

res = {}
for name, sel in rows.items():
    idx = np.array([i for _, i in sel])
    c = se.g["com_offset"].get_orthogonal_selection((idx,)).astype(np.float64) * 100          # cm
    tilt = image_tilt(se.g["bar_pos"].get_orthogonal_selection((idx,)), se.g["bar_quat"].get_orthogonal_selection((idx,)))
    x = se.std_lat(se.c["latents"].get_orthogonal_selection((idx,)).astype(np.float32)).reshape(len(idx), -1)
    res[name] = {"n": int(len(idx)), "c": c, "tilt": tilt}
    for rn, f in reps.items():
        z = f(x.astype(np.float64))
        pcs = PCA(5, random_state=0).fit(z)
        P = pcs.transform(z)
        r_c = [float(np.corrcoef(P[:, j], c)[0, 1]) for j in range(5)]
        r_t = [float(np.corrcoef(P[:, j], tilt)[0, 1]) for j in range(5)]
        pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 7)), z, c, cv=5)
        r2 = float(1 - ((pred - c) ** 2).sum() / ((c - c.mean()) ** 2).sum())
        predt = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 7)), z, tilt, cv=5)
        r2t = float(1 - ((predt - tilt) ** 2).sum() / ((tilt - tilt.mean()) ** 2).sum())
        res[name][rn] = dict(P=P, r_c=r_c, r_tilt=r_t, ev=pcs.explained_variance_ratio_.tolist(), r2_c=r2, r2_tilt=r2t)
        print(f"{name:22s} | {rn:32s} | r(PC1..5, c) = {np.round(r_c, 2)} | ridge CV R^2 c = {r2:+.3f} | "
              f"r(PC1..5, tilt) = {np.round(r_t, 2)} | ridge CV R^2 tilt = {r2t:+.3f}")

from matplotlib import pyplot as plt  # noqa: E402
apply()
fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
for i, name in enumerate(rows):
    for j, rn in enumerate(reps):
        ax = axes[i, j]
        d = res[name][rn]
        k = int(np.argmax(np.abs(d["r_c"])))
        ax.scatter(res[name]["c"], d["P"][:, k], s=9, c=HIGHLIGHT if i == 1 else FAINT, lw=0, alpha=0.8)
        ax.set_xlabel("hidden CoM offset c (cm)")
        ax.set_ylabel(f"PC{k + 1} ({100 * d['ev'][k]:.0f}% of variance)")
        ax.set_title(f"{name}: {rn}\nbest PC r = {d['r_c'][k]:+.2f}; linear read-out of c, CV R² = {d['r2_c']:+.2f}",
                     fontsize=8.5)
fig.suptitle("Is c visible in one frame? 500 held-out OGBar v4 episodes, one frame each; PCA per panel; the PC with "
             "the largest |r| with c is plotted", fontsize=9, color=MUTED)
fig.tight_layout()
fig.savefig(OUT / "com_pca.png", dpi=150)
json.dump({n: {rn: {k: v for k, v in d.items() if k != "P"} for rn, d in r.items() if isinstance(d, dict)}
           | {"n": r["n"]} for n, r in res.items()}, open(OUT / "com_pca.json", "w"), indent=1)
print(OUT / "com_pca.png")

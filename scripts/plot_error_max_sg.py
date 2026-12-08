"""Per-episode, per-timestep worst-of-8-draws latent error, P_ctx vs P_z->future, shell game 0-4 training episodes.

Reads the per-episode files of scripts/expected_error_diff_sg.py (--per-swaps 8 --no-ball):
lat_<model> (chunks, 16 draws, 16 target frames) = 2-norm over the 1,024 SD3 latent numbers of (predicted - real).
For predicted frame f: for every prediction of f (chunk starting at f-j, j = 0..15), take the MAX over the first
--draws noise draws; then average those maxima over the predictions of f.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, MODEL_COLOURS, apply  # noqa: E402

STORE, H = "data/shellgame_train04s.zarr", 16
END_LIFT = 4

p = argparse.ArgumentParser()
p.add_argument("--data", default="figures/expected_error_sg_per_swaps")
p.add_argument("--per-swaps", type=int, default=2, help="episodes shown per swap count (1..4)")
p.add_argument("--draws", type=int, default=8)
a = p.parse_args()

from matplotlib import pyplot as plt  # noqa: E402
apply()
g = zarr.open_group(ROOT / STORE, mode="r")
ns, ends = g["n_swaps"][:], g["episode_ends"][:]
st0 = np.r_[0, ends[:-1]]
lifts = g["lifts"]
le, lo, lb = lifts["episode"][:], lifts["onset_frame"][:], lifts["ball_here"][:]
eps = [int(e) for k in (1, 2, 3, 4) for e in np.flatnonzero(ns == k)[:a.per_swaps]]
col = {"P_ctx": MODEL_COLOURS["P_ctx"], "P_future": HIGHLIGHT}
lab = {"P_ctx": r"$P_{\mathrm{ctx}}$", "P_future": r"$P_{z\rightarrow\mathrm{future}}$"}
fig, axes = plt.subplots(len(eps), 1, figsize=(6.4, 1.35 * len(eps)), squeeze=False)
for r, ep in enumerate(eps):
    ax = axes[r, 0]
    d = np.load(ROOT / a.data / f"{ep}.npz")
    s, L = d["starts"], int(d["length"])
    ph = g["phase"][st0[ep]:ends[ep]]
    for i, k in enumerate(np.flatnonzero(ph == END_LIFT)):
        ax.axvspan(k - 0.5, k + 0.5, color="#cdb3ff", alpha=0.5, lw=0, label="cup lift" if (i == 0 and r == 0) else None)
    for o, b in zip(lo[le == ep], lb[le == ep]):
        ax.text(o + 3.5, 1.0, "ball" if b else "empty", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7)
    f = (s[:, None] + np.arange(H)[None]).ravel()
    n = np.bincount(f, minlength=L)
    fr = np.flatnonzero(n > 0)
    fr = fr[fr < L - 2]                                            # drop the 2 tail frames (end-of-episode artefact)
    for name in ("P_ctx", "P_future"):
        v = d[f"lat_{name}"][:, :a.draws].max(1).ravel()          # worst draw per (chunk, target frame)
        y = np.bincount(f, weights=v, minlength=L)[fr] / n[fr]
        ax.plot(fr, y, color=col[name], lw=1.1, label=lab[name] if r == 0 else None)
    ax.set_xlim(7.5, fr[-1] + 0.5)
    ax.set_ylabel(f"ep {ep}\n{int(ns[ep])} swap{'s' if ns[ep] > 1 else ''}", fontsize=8)
axes[-1, 0].set_xlabel("predicted frame (20 Hz)")
fig.text(0.005, 0.5, rf"worst of {a.draws} draws, latent error $\|\hat x - x\|_2$", rotation=90, va="center",
         fontsize=8)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", fontsize=8, frameon=False)
fig.tight_layout(rect=(0.015, 0, 1, 0.97))
out = ROOT / a.data / "error_max_per_episode.png"
fig.savefig(out)
print(out)

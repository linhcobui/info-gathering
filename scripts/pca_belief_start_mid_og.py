"""Teacher belief at the start vs the middle of each episode, PCA view (OGBar v4 SMT; 2026-11-24, replicates the
October figure figures/ogbar_smt/belief_start_vs_mid.png for a v4 smt_sd3 checkpoint).

z*_t = teacher over k5 steps 0..t (frame 0 only at t = 0). PCA (20 components) fitted on the seen (training) episodes'
beliefs at --ref-step, each number standardised by its mean and std there; the same basis for every row.
Rows: model step 0 and --ref-step. Left: PC1 vs PC2. Right: PC1 vs the true c_view at that step (privileged, colour and
read-out only), r over seen episodes, dashed line = PC1 vs c_view fitted at --ref-step.
Markers: triangle = seen, no probe hold ended before this step; circle = seen, probed before this step; star = unseen.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "src"), str(ROOT / "scripts")]
from ogbar.tilt import HALF_LENGTH, probe_events, project, quat_axis_x  # noqa: E402
from world_model.models.smt_sd3.model import smt_from_checkpoint  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from figure_style import FAINT, apply  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--seen", default="0:400")
p.add_argument("--unseen", default="4500:4505")
p.add_argument("--ref-step", type=int, default=100)
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default=None)
p.add_argument("--name", default=None, help="run name for the title (default: the checkpoint's folder)")
a = p.parse_args()
ck_path = ROOT / a.ckpt
model, ck = smt_from_checkpoint(ck_path, map_location=a.device)
model.to(a.device)
run = a.name or ck_path.parent.name
step_ck = int(ck.get("step", 0))
g5 = zarr.open_group(ROOT / "data/cache/ogbar_v4_k5_sd3_64px.zarr", mode="r")
e5 = g5["episode_ends"][:].astype(np.int64); s5 = np.r_[0, e5[:-1]]
RI = g5["raw_index"][:]
st = zarr.open_group(ROOT / "data/ogbar_v4_train.zarr", mode="r")
re_ = st["episode_ends"][:].astype(np.int64); rs_ = np.r_[0, re_[:-1]]
SN, GN = list(st.attrs["probe_stages"]), list(st.attrs["play_segments"])
seen = np.arange(*(int(v) for v in a.seen.split(":")))
unseen = np.arange(*(int(v) for v in a.unseen.split(":")))
eps = np.r_[seen, unseen]
steps = [0, a.ref_step]
D = {t: dict(Z=[], cv=[], probed=[]) for t in steps}
for ep in eps:
    L = int(e5[ep] - s5[ep])
    x = model.norm_latent(torch.from_numpy(g5["latents"][s5[ep]:e5[ep]]).to(a.device))[None]
    av = model.norm_action(torch.from_numpy(g5["action"][s5[ep]:e5[ep]].astype(np.float32)).to(a.device))[None]
    ts = [min(t, L - 1) for t in steps]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.teacher_z(x, model.incoming(av), torch.tensor([ts], device=a.device))[0].float().cpu().numpy()
    he = sorted(q["hold_end"] for q in probe_events(st, ep, rs_, SN, GN))
    c = float(st["com_offset"][rs_[ep]])
    for t, tt, zz in zip(steps, ts, z):
        r = int(RI[s5[ep] + tt])
        bp = st["bar_pos"][r].astype(np.float64); ax = quat_axis_x(st["bar_quat"][r][None].astype(np.float64))[0]
        sgn = 1.0 if project((bp + HALF_LENGTH * ax)[None])[0, 0] > project((bp - HALF_LENGTH * ax)[None])[0, 0] else -1.0
        D[t]["Z"].append(zz); D[t]["cv"].append(100 * c * sgn)
        D[t]["probed"].append(bool(np.searchsorted(he, 5 * tt, side="right") > 0))
for t in steps:
    D[t] = {k: np.array(v) for k, v in D[t].items()}
is_seen = np.r_[np.ones(len(seen), bool), np.zeros(len(unseen), bool)]
Zr = D[a.ref_step]["Z"][is_seen]
mu, sd = Zr.mean(0), Zr.std(0) + 1e-6
pca = PCA(20).fit((Zr - mu) / sd)
kfit = np.polyfit(D[a.ref_step]["cv"][is_seen], pca.transform((Zr - mu) / sd)[:, 0], 1)
if np.corrcoef(D[a.ref_step]["cv"][is_seen], pca.transform((Zr - mu) / sd)[:, 0])[0, 1] < 0:
    pca.components_[0] *= -1; kfit = -kfit                               # orient PC1 so that r >= 0 at the ref step
spread = {t: float(D[t]["Z"][is_seen].var(0).mean()) for t in steps}

apply()
cmap = LinearSegmentedColormap.from_list("cview", ["#0048a6", FAINT, "#850f67"])
norm = Normalize(-12.6, 12.6)
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
for row, t in enumerate(steps):
    Z, cv, pr = D[t]["Z"], D[t]["cv"], D[t]["probed"]
    P = pca.transform((Z - mu) / sd)
    r = np.corrcoef(P[is_seen, 0], cv[is_seen])[0, 1]
    for ax, (xv, yv, xl, yl) in zip(axes[row], ((P[:, 0], P[:, 1], "PC1", "PC2"), (cv, P[:, 0], "true c_view (cm)", "PC1"))):
        for sel, mk, lab, s in ((is_seen & pr, "o", "seen, probed before this step", 14),
                                (is_seen & ~pr, "^", "seen, not yet probed", 14),
                                (~is_seen, "*", "unseen eval episode", 110)):
            if sel.any():
                ax.scatter(xv[sel], yv[sel], c=[cmap(norm(v)) for v in cv[sel]], marker=mk, s=s, label=lab,
                           edgecolors="black" if mk == "*" else "none", linewidths=0.6)
        if xl.startswith("true"):
            xs = np.linspace(-12.6, 12.6, 2)
            ax.plot(xs, np.polyval(kfit, xs), "--", color="#6b6b6b", lw=1, label=f"line fitted at step {a.ref_step}")
            ax.set_title(f"step {t}: PC1 vs true c_view, r = {r:+.2f} (seen)", fontsize=11, loc="left")
            if row == 0:
                ax.legend(fontsize=7, loc="upper left")
        else:
            ax.set_title(f"step {t}: z*_t, PC1 vs PC2 (spread {spread[t]:.4f})", fontsize=11, loc="left")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=axes, shrink=0.5, pad=0.02)
cb.set_label("c_view: CoM offset (cm), + = heavy end on the image's right; privileged, colour only")
fig.suptitle(f"OGBar-SMT v4 {run}: teacher belief at the start vs the middle of each episode (checkpoint step "
             f"{step_ck}; N = {len(seen)} seen + {len(unseen)} unseen episodes)\nPCA (20 components) fitted on the seen "
             f"episodes' beliefs at step {a.ref_step}, each number standardised by its mean and std there; the same "
             "basis for every row", fontsize=9, x=0.02, ha="left")
out = ROOT / (a.out or f"figures/ogbar_b/belief_start_vs_mid_{run}_s{step_ck}")
out.parent.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight")
print("wrote", f"{out}.png", {t: round(float(np.corrcoef(pca.transform((D[t]['Z'] - mu) / sd)[is_seen, 0], D[t]['cv'][is_seen])[0, 1]), 3) for t in steps}, "spread", spread)

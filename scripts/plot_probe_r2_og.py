"""OGBar SMT decoder arms: how linearly decodable the hidden CoM c_view is from z, vs SMT training step.

Reads logs/probe_steps_<arm>_<step>.log (written by probe_steps_og.py): R^2 of a ridge (= linear, lightly
L2-regularised) regression z -> c_view, 5-fold cross-validated over training episodes 0-399, at model step 0
(first frame) and model step 100 (after probes).
Output: figures/ogbar_b/probe_r2_arms.png
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from figure_style import HIGHLIGHT, INTERESTING, FAINT, apply  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARMS = [  # (log name, label, colour)
    ("fpd256k1", "A1  d256 4L, K=1 (400 eps)", FAINT),
    ("fpd256k8", "A2  d256 4L, K=8 (400 eps)", INTERESTING[3]),
    ("fpd256k8_128px", "A3  d256 4L, K=8, 128 px target (400 eps)", INTERESTING[4]),
    ("fpd64l2k8", "B1  d64 2L, K=8 (400 eps)", INTERESTING[2]),
    ("fpd128l2k16", "B2  d128 2L, K=16 (400 eps)", INTERESTING[1]),
    ("fpd128l2k8", "A4  d128 2L, K=8 (400 eps)", INTERESTING[0]),
    ("a4full", "A4-full  d128 2L, K=8 (4,500 eps)", HIGHLIGHT),
]


def read(name):
    pts = {0: [], 100: []}
    for f in (ROOT / "logs").glob(f"probe_steps_{name}_*.log"):
        m = re.fullmatch(rf"probe_steps_{re.escape(name)}_(\d+)\.log", f.name)
        if not m:
            continue
        for ms, r2 in re.findall(r"model step (\d+) .*?ridge R2 (-?[\d.]+)", f.read_text()):
            pts[int(ms)].append((int(m.group(1)), float(r2)))
    return {k: sorted(v) for k, v in pts.items()}


apply()
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
for name, label, col in ARMS:
    pts = read(name)
    for ax, ms in zip(axs, (0, 100)):
        if pts[ms]:
            x, y = zip(*pts[ms])
            ax.plot([s / 1000 for s in x], y, "-o", ms=3, lw=2.2 if col == HIGHLIGHT else 1.4, color=col,
                    label=label, zorder=3 if col == HIGHLIGHT else 2)
for ax, t in zip(axs, ("model step 0 (first frame, nothing seen yet)", "model step 100 (after the first probes)")):
    ax.set_title(t, fontsize=9)
    ax.set_xlabel("SMT training step (thousands)")
    ax.set_ylim(-0.1, 1.0)
axs[0].set_ylabel(r"$R^2$ of linear read-out  $z \rightarrow c$")
axs[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.set_size_inches(10.2, 3.0)
fig.tight_layout()
out = ROOT / "figures/ogbar_b/probe_r2_arms.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print(out)

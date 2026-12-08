"""Illustrative (made-up numbers) bar chart: memory performance on seen vs unseen trajectories for 3 WMs.
Unseen = new combinations of states / transitions that are each covered in the train set (e.g. new swap permutations)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np
import matplotlib.pyplot as plt
from figure_style import apply, HIGHLIGHT, RIVAL, INTERESTING, MUTED

apply(font_size=10)
models = [  # name, colour, (seen, unseen)
    ("WM A (full history)", HIGHLIGHT, (0.95, 0.52)),
    ("WM B (compressed history latent)", INTERESTING[0], (0.92, 0.88)),
    ("WM C (natural-language narration)", RIVAL, (0.55, 0.47)),
]
groups = ["seen trajectories", "unseen trajectories"]
x, w = np.arange(len(groups)), 0.24
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for i, (name, c, vals) in enumerate(models):
    xs = x + (i - 1) * w
    ax.bar(xs, vals, w * 0.92, color=c, label=name)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=c)
ax.set_xticks(x, groups)
ax.tick_params(axis="x", length=0, labelcolor="black")
ax.set_ylim(0, 1.05)
ax.set_ylabel("memory performance metric\n(e.g. F1 of revealed cup)")
ax.set_title("Illustrative: generalisation of hidden-state inference to unseen trajectories", fontsize=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8.5, handlelength=1.2)
ax.text(0.5, -0.42, "unseen = new combinations of states and transitions, each covered in the train set",
        transform=ax.transAxes, ha="center", color=MUTED, fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"figures/generalisation_illustration.{ext}", bbox_inches="tight")

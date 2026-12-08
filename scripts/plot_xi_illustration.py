"""Illustrative (made-up numbers) plot of memory performance vs correlation horizon xi_max / xi_min.
Each eval setting gives ONE score, plotted twice: at its xi_min (dashed) and at its xi_max (solid)."""
import sys; sys.path.insert(0, "scripts")
import matplotlib.pyplot as plt
from figure_style import apply, HIGHLIGHT, RIVAL, INTERESTING, MUTED, FAINT

apply(font_size=10)
XI_MIN = [20, 50, 90]     # frames from last informative event to recall
XI_MAX = [60, 120, 180]   # frames from first informative event to recall (same 3 settings, paired by index)
models = [  # name, colour, score per setting
    ("WM A (full history)", HIGHLIGHT, [0.95, 0.92, 0.89]),
    ("WM B (compressed history latent)", INTERESTING[0], [0.88, 0.70, 0.52]),
    ("WM C (natural-language narration)", RIVAL, [0.74, 0.58, 0.42]),
]
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.axhline(1 / 3, color=MUTED, ls=":", lw=1)
ax.text(198, 1 / 3 - 0.015, "chance (3 cups)", ha="right", va="top", color=MUTED, fontsize=8)
for name, c, p in models:
    for x0, x1, y in zip(XI_MIN, XI_MAX, p):      # same setting -> same score at both horizons
        ax.plot([x0, x1], [y, y], color=FAINT, lw=0.8, zorder=0)
    ax.plot(XI_MAX, p, "-", color=c, lw=2, marker="o", ms=6)
    ax.plot(XI_MIN, p, "--", color=c, lw=1.6, marker="o", ms=6, mfc="white", mew=1.6)
    ax.text(XI_MAX[-1] + 4, p[-1], name + r",  $\xi_\mathrm{max}$", color=c, va="center", fontsize=8.5)
    short = name.split(" (")[0]
    below = short == "WM A"
    ax.text(XI_MIN[-1] + (0 if below else 4), p[-1] - (0.03 if below else 0), short + r",  $\xi_\mathrm{min}$",
            color=c, va="top" if below else "center", ha="center" if below else "left", fontsize=8.5,
            bbox=dict(fc="white", ec="none", pad=0.5))
ax.text(0.01, 0.03,
        r"solid: $\xi_\mathrm{max} = t_\mathrm{recall} - t^\mathrm{first}_\mathrm{cue}$     "
        r"dashed: $\xi_\mathrm{min} = t_\mathrm{recall} - t^\mathrm{last}_\mathrm{cue}$     "
        "grey: same eval setting", transform=ax.transAxes, color=MUTED, fontsize=8.5)
ax.set_xlim(0, 200); ax.set_ylim(0, 1)
ax.set_xlabel("time (frames)")
ax.set_ylabel("memory prediction performance\n(e.g. F1 of revealed cup)")
ax.set_title("Illustrative: performance vs. time since first / last informative event", fontsize=10)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"figures/xi_horizon_illustration.{ext}", bbox_inches="tight")

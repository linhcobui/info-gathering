"""Illustrative (made-up numbers) figure for 'inference of unknown states from indirect evidence', one image:
left  = evidence gain: performance before vs after evidence that should shrink the uncertainty (Delta = after - before);
right = violation rate: share of predictions on outcomes the evidence has ruled out (ideal = 0)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
from figure_style import apply, HIGHLIGHT, RIVAL, INTERESTING, MUTED, FAINT

apply(font_size=10)
A = ("WM A (full history)", HIGHLIGHT)
B = ("WM B (compressed history latent)", INTERESTING[0])
C = ("WM C (natural-language narration)", RIVAL)
IDEAL = ("ideal observer (Bayes-optimal)", FAINT)

fig, (axg, axv) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1]))

# ---------- left: evidence gain ----------
# 5 cups, ball never revealed. before: no cup lifted (ideal P(true cup) = 1/5); after: 3 cups seen empty (ideal 1/2)
# one bar per model: light bar = after evidence, drawn behind; dark bar = before evidence, in front. Visible light part = Delta.
gain = [(*IDEAL, (0.20, 0.50)), (*A, (0.20, 0.41)), (*B, (0.20, 0.47)), (*C, (0.20, 0.25))]
light = lambda c, f=0.55: tuple(1 - f * (1 - ch) for ch in to_rgb(c))      # blend towards white
ideal_delta = 0.50 - 0.20
for i, (name, c, (b, a)) in enumerate(gain):
    tc = MUTED if c == FAINT else c
    axg.bar(i, a, 0.62, color=light(c, 0.45 if c == FAINT else 0.4), zorder=1)
    axg.bar(i, b, 0.62, color=c, zorder=2)
    axg.text(i, b / 2, f"{b:.2f}", ha="center", va="center", fontsize=8, color="white" if c != FAINT else "black", zorder=3)
    axg.text(i, a + 0.012, f"{a:.2f}", ha="center", va="bottom", fontsize=8, color=tc)
    note = r"$\Delta$" + f" = +{a - b:.2f}" + ("" if c == FAINT else f"\n({(a - b) / ideal_delta:.0%} of ideal)")
    axg.text(i, a + 0.06, note, ha="center", va="bottom", fontsize=8, color=tc)
axg.set_xticks(range(4), ["ideal\nobserver", "WM A", "WM B", "WM C"])
axg.tick_params(axis="x", length=0, labelcolor="black")
axg.set_ylim(0, 1.0)
axg.set_ylabel("memory performance metric\n(e.g. probability on the true cup)")
axg.set_title(r"(a) evidence gain:  $\Delta$ = performance after $-$ before  (higher is better)", fontsize=10)
axg.legend(handles=[Patch(color=MUTED, label="before evidence (no cup lifted)"),
                    Patch(color=light(MUTED, 0.4), label="after evidence (3 of 5 cups seen empty)")],
           loc="upper left", fontsize=8.5, handlelength=1.2)

# ---------- right: violation rate ----------
viol = [(*A, (0.12, 0.18)), (*B, (0.03, 0.05)), (*C, (0.31, 0.38))]
x, w = np.arange(2), 0.24
for i, (name, c, vals) in enumerate(viol):
    xs = x + (i - 1) * w
    axv.bar(xs, vals, w * 0.92, color=c)
    for xi, v in zip(xs, vals):
        axv.text(xi, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=c)
axv.set_xticks(x, ["shell game\n(ball under a cup\nalready seen empty)",
                   "CoM bar\n(tilt direction contradicting\nearlier tilts)"])
axv.tick_params(axis="x", length=0, labelcolor="black", labelsize=8.5)
axv.set_ylim(0, 0.5)
axv.set_ylabel("violation rate\n(share of predictions on ruled-out outcomes)")
axv.set_title("(b) violation rate  (lower is better, ideal = 0)", fontsize=10)

fig.legend(handles=[Patch(color=c, label=n) for n, c in (IDEAL, A, B, C)], loc="lower center", ncol=4,
           fontsize=8.5, handlelength=1.2, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Illustrative: inference of unknown states from indirect evidence", fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(f"figures/inference_illustration.{ext}", bbox_inches="tight")

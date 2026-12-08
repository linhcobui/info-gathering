"""Discounted return of the insert task (user 2026-12-07): reward 1 at the insertion step t, return gamma^t (0 if not
inserted within 1,500 steps), mean over the same 200 fresh test bars x 2 seeds, arms trained on all 2,670 expert demos.
One panel per gamma (0.99 / 0.995 / 0.999); error bars = 95% bootstrap CI over the 400 bar-runs.

    pixi run python scripts/plot_gcbc_discounted.py   -> figures/gcbc_n200/discounted_return_2670.{png,pdf}
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INK, INTERESTING, MUTED, OBVIOUS, apply  # noqa: E402

apply(11)
ARMS = [("none", "no memory", OBVIOUS[2]), ("keyframes", "P_key-frames", INTERESTING[3]),
        ("kl11gru", "ours\n(KL z)", HIGHLIGHT), ("priv", "true CoM\n(privileged)", OBVIOUS[1])]


def load(run):
    R = {}
    for f in glob.glob(str(ROOT / "outputs/gcbc" / run / "rollout_test_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["bar"]] = r
    assert len(R) == 200, run
    return R


D = {k: [load(f"v2_{k}_s{s}") for s in (0, 1)] for k, _, _ in ARMS}
ret = lambda r, g: g ** r["inserted_at"] if r["inserted_at"] is not None and r["inserted_at"] < 1500 else 0.0
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(14, 4.9))
for ax, g in zip(axs, (0.99, 0.995, 0.999)):
    top = 0
    for i, (k, lab, col) in enumerate(ARMS):
        x = np.array([ret(r, g) for R in D[k] for r in R.values()]); bs = rng.choice(x, (10000, len(x))).mean(1)
        m, lo, hi = x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5); top = max(top, hi)
        ax.bar(i, m, 0.62, color=col, zorder=2)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, capsize=4, elinewidth=1.1, zorder=3)
        ax.text(i, hi * 1.01 + 0.004 * top, f"{m:.3f}" if g < 0.999 else f"{m:.2f}", ha="center", va="bottom", fontsize=9.5)
    # paired ours - P_key-frames
    d = np.array([ret(D["kl11gru"][s][b], g) - ret(D["keyframes"][s][b], g) for s in (0, 1) for b in D["kl11gru"][s]])
    bs = rng.choice(d, (10000, len(d))).mean(1)
    base = np.mean([ret(r, g) for R in D["keyframes"] for r in R.values()])
    ax.text(0.02, 0.98, f"ours − P_key-frames: {100 * d.mean() / base:+.0f}%\n95% CI [{100 * np.percentile(bs, 2.5) / base:+.0f}%, "
            f"{100 * np.percentile(bs, 97.5) / base:+.0f}%]", transform=ax.transAxes, ha="left", va="top", fontsize=9,
            color=HIGHLIGHT if np.percentile(bs, 2.5) > 0 else MUTED)
    ax.set_ylim(0, top * 1.35)
    ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], fontsize=9.5)
    ax.set_title(f"γ = {g}  (reward halves every {np.log(0.5) / np.log(g):.0f} steps)", loc="left", fontsize=12)
axs[0].set_ylabel("mean discounted return  E[γ^t_insert]")
fig.text(0.01, 0.005, "Reward 1 at the step the bar is inserted (0 if not inserted within 1,500 steps); arms trained on all "
         "2,670 expert demos; same 200 fresh test bars x 2 seeds; error bars = 95% bootstrap CI over the 400 bar-runs.\n"
         "Top-left text: ours minus P_key-frames on the same (bar, seed), relative to P_key-frames' mean, with its paired 95% "
         "bootstrap CI (orange = above 0).", fontsize=7.5, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = ROOT / "figures/gcbc_n200"; out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"discounted_return_2670.{ext}", dpi=200)
print(out / "discounted_return_2670.png")

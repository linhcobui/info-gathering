"""Phase (rate–distortion) plot of the annealed Gaussian runs with every eval-v2-scored checkpoint annotated.

Lines: as scripts/rate_rd_compare.py panel b (seed 0 anneals, the agent, the control, the 8-d b ramp). Annotated
points: the checkpoints we scored on eval v2, labelled "seen / unseen 4-8" exact find (reward MLP on the frozen memory,
mean of 3 MLP seeds). Read-out "noisy" (samples mu + sigma*eps: what the decoder reads) where available, else the
noise-free centre mu (marked μ). The b star's number is a different test: the WORLD MODEL conditioned on the carried b
after DMT (docs/CARRIED_B.md), not this MLP probe.

    pixi run python scripts/rate_phase_annotated.py   -> figures/rate_annealing/phase_annotated.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rate_rd_compare as C  # noqa: E402
from figure_style import apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"
# carried by the 3-frame residual DMT updater on the raw 512-d belief centre mu (docs/RATE_ANNEALING_RESULTS.md §3),
# scored like the 8-d b: reward MLP on the carried code (reward_mlp_probe.py --eval-from-cache), ball-cup accuracy
# (argmax over the 3 lift questions); seen = 0-4 seen orders, unseen = 4 unseen + 5-8 swaps
CARRIED = {("ra_m1_gkl_s0", "stage_13"): "bpost_gkl13_mu512_s0", ("ra_m1ctl_gmc_s0", "stage_14"): "bpost_ctl14_mu512_s0"}


def carried(run, ckpt=None):
    n = CARRIED.get((run, ckpt)) if ckpt else run
    f = L / str(n) / "reward_mlp_probe/eval_v2_per_episode.csv"
    if n is None or not f.exists():
        return None
    d = pd.read_csv(f)
    s = d.seen & (d.n <= 4)
    return d.argmax[s].mean(), d.argmax[~s].mean()


def score(run, ckpt):
    for read, tag in (("noisy", ""), ("mu", " μ")):
        d = "rate_reward_probe" if read == "mu" else f"rate_reward_probe_{read}"
        f = L / run / d / ckpt / "per_episode.csv"
        if f.exists():
            p = pd.read_csv(f)
            g = p.groupby("ep").agg(e=("exact", "mean"), n=("n", "first"), seen=("seen", "first"))
            sa = g.seen & (g.n <= 4)
            return g.e[sa].mean(), g.e[~sa].mean(), tag
    return None


def point(run, step):
    for line in (L / run / "validation.jsonl").read_text().splitlines():
        v = json.loads(line)
        if v["step"] == step:
            return v["fit/rate_mc"], v["fit/decoder"] + v["fit/reward"]
    return None


# (run whose validation gives the point, step, run/ckpt that was scored, label, text offset)
PTS = [("ra_m1_gmc_s0", 6000, ("ra_m1_gmc_s0", "stage_m1"), "MC start", (10, 18)),
       ("ra_m1_gmc_s0", 28500, ("ra_m1_gmc_s0", "stage_14"), "MC stage 14 (λ*)", (-150, -45)),
       ("ra_m1_gmc_s0", 30000, ("ra_m1_gmc_s0", "stage_15"), "MC stage 15", (14, 10)),
       ("ra_m1ctl_gmc_s0", 28500, ("ra_m1ctl_gmc_s0", "stage_14"), "control, same step", (-40, -34)),
       ("ra_m1_gkl_s0", 21000, ("ra_m1_gkl_s0", "stage_09"), "KL stage 9 (λ*)", (45, -40)),
       ("ra_m1_gkl_s0", 27000, ("ra_m1_gkl_s0", "stage_13"), "KL stage 13", (-60, 52)),
       ("ra_m1_gkl_s0", 30000, ("ra_m1_gkl_s0", "stage_15"), "KL stage 15", (12, 8)),
       ("ra_agent_gmc_s0", 30000, ("ra_agent_gmc_s0", "final"), "agent final", (-70, 26))]


def main():
    apply(8.5)
    fig, ax = plt.subplots(1, 1, figsize=(11.5, 7))
    C.draw(ax, C.ANNEAL, True); C.draw_b(ax); C.axes(ax, (-0.05, 1300), (0.0115, 0.025))
    for run, step, (sr, sc), lab, off in PTS:
        xy, s = point(run, step), score(sr, sc)
        if xy is None or s is None:
            continue
        ax.scatter(*xy, s=110, facecolors="none", edgecolors="black", lw=1.3, zorder=6)
        txt, ec, lw = f"{lab}\nseen {s[0]:.2f} / unseen {s[1]:.2f}{s[2]}", "#b3b3b3", 0.6
        cr = carried(sr, sc)
        if cr is not None:                     # user 2026-12-04: only the carried seen / unseen, nothing else
            txt = f"{lab} (carried)\nseen {cr[0]:.2f} / unseen {cr[1]:.2f}"
            if cr[1] > 0.9:
                ec, lw = "#ff9500", 1.6
        ax.annotate(txt, xy, textcoords="offset points", xytext=off,
                    fontsize=7, zorder=7, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ec, lw=lw),
                    arrowprops=dict(arrowstyle="-", color="#6b6b6b", lw=0.6))
    bb = carried("bpost_infomix_b8_s0")
    ax.annotate("8-d b ★ (separate bottleneck)\ncarried by DMT updater: seen %.2f / unseen %.2f (cup acc.)\n"
                "world model conditioned on it: eval v2 1.00 / 1.00" % bb, (0.79, 0.0181),
                textcoords="offset points", xytext=(-215, -70), fontsize=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#b3b3b3", lw=0.6),
                arrowprops=dict(arrowstyle="-", color="#6b6b6b", lw=0.6))
    ax.set_title("Phase plot: where the scored checkpoints sit, and how they generalise", loc="left")
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Seed-0 Gaussian anneals, rate–distortion path (light = cold, dark = hot). Circled: checkpoints scored on "
                 "eval v2, labelled seen / unseen 4–8 exact find\n(reward MLP on the frozen memory, mean of 3 MLP seeds; "
                 "noisy read-out of μ + σε unless marked μ). Seen = 109 episodes, unseen = 314.\n"
                 "(carried): the 512-d belief centre μ carried frame by frame by a small updater trained by DMT "
                 "(b_t = b_t−1 + MLP(b_t−1, 3 newest frames, action)); scored by a reward MLP on the carried code, ball-cup accuracy "
                 "(argmax of the 3 lift answers), same test for the 8-d b.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ROOT / "figures/rate_annealing/phase_annotated"
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"{out}.png")


if __name__ == "__main__":
    main()

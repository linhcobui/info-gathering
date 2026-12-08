"""Every Gaussian rate run as end points only, no training trajectories (user, 2026-12-04).

One point = the memory at the END of training at one fixed weight:
  constant weight (from scratch), holds, cooling, extensions, agent, λ = 0 controls  -> their final validation
  annealed runs (λ doubles every 1,500 steps)  -> the end of each stage (each stage = one weight), not connected;
                                                  shade light -> dark = weight low -> high
  8-d b (CARRIED_B min-I ramp)                  -> the end of each of its stages
Every point: one validation on the same 2,048 anchors of monitor episodes 6700-7199 (the 8-d b: held-out batches of 96).
    x  R_mc: leave-one-out Monte Carlo estimate of I(history; z) [nats], same estimator for every run
    y  D: future-head latent MSE (per standardised SD3 number) + reward BCE

    pixi run python scripts/rate_rd_endpoints.py   -> figures/rate_annealing/rd_endpoints.{png,pdf}
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rate_rd_compare as C  # noqa: E402
import rate_phase_annotated as PA  # noqa: E402
from figure_style import HIGHLIGHT, INTERESTING, RIVAL, apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"


REL = "--rel" in sys.argv          # y = D / D of the run's own starting memory (its R0 at stage -1)
XLIN = "--xlin" in sys.argv        # x linear 0-3 nats (the estimator's trustworthy range), higher rates at the edge


def ref(run):
    """D of the fully trained memory this run started from (stage -1 of the seed's anneal); from-scratch runs and
    their descendants use seed 0's."""
    if not REL:
        return 1.0
    m = re.search(r"_s(\d)", run)
    seed = int(m.group(1)) if m and run.startswith(("ra_m1", "ra_agent")) else 0
    base = f"ra_m1ctl_gmc_s{seed}" if run.startswith("ra_m1ctl") else (
        run if run in ("ra_m1_gkl_s0", "ra_b2_gkl_s0") else f"ra_m1_gmc_s{seed}")
    t, x, y = C.path(base, True)
    return float(y[t == -1][0])


def X(x):
    return np.minimum(x, 3.25) if XLIN else x


def final(run):
    V = [v for v in C.lines(run) if "fit/rate_mc" in v]
    v = V[-1]
    return X(v["fit/rate_mc"]), (v["fit/decoder"] + v["fit/reward"]) / ref(run)


def stages(ax, run, col, mk, lab, size=26, z=3):
    t, x, y = C.path(run, True)
    ok = np.isfinite(x) & np.isfinite(y)
    t, x, y = t[ok], X(x[ok]), y[ok] / ref(run)
    c = C.ramp(col)(0.25 + 0.75 * (t - t.min()) / max(1.0, t.max() - t.min()))
    ax.scatter(x, y, c=c, s=size, marker=mk, zorder=z, edgecolors="white" if z > 3 else "none", lw=0.5)
    ax.scatter([], [], color=col, s=size, marker=mk, label=lab)
    for k, xx, yy in zip(t, x, y):
        if not (run == "ra_m1_gkl_s0" and k == 13):          # KL stage 13: carried score only (box)
            tag(ax, (xx, yy), run, "stage_m1" if k < 0 else f"stage_{int(k):02d}")
    return t, x, y


def single(ax, run, col, mk, lab, s=70):
    x, y = final(run)
    ax.scatter([x], [y], color=col, s=s, marker=mk, zorder=4, edgecolors="white", lw=0.6, label=lab)
    tag(ax, (x, y), run, "final")
    return x, y


def tag(ax, p, run, ckpt, off=(5, 4)):
    """Small 'seen / unseen' label: reward MLP on the memory read directly (exact find, mean of the MLP seeds)."""
    r = PA.score(run, ckpt)
    if r is not None and not (XLIN and p[0] >= 3.2):        # no small labels in the piled-up "≥ 3 nats" column
        ax.annotate(f"{r[0]:.2f} / {r[1]:.2f}{r[2]}", p, textcoords="offset points", xytext=off, fontsize=6.5,
                    color="#3a3a3a", zorder=8)


def note(ax, p, txt, off, hl=False):
    ax.annotate(txt, p, textcoords="offset points", xytext=off, fontsize=7.5, zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=HIGHLIGHT if hl else "#b3b3b3", lw=1.6 if hl else 0.6),
                arrowprops=dict(arrowstyle="-", color="#6b6b6b", lw=0.6))


def main():
    apply(8.5)
    fig, ax = plt.subplots(1, 1, figsize=(11.5, 7.5))
    # annealed: one point per stage end
    for s, mk in ((0, "o"), (1, "^"), (2, "v")):
        stages(ax, f"ra_m1_gmc_s{s}", HIGHLIGHT, mk, f"annealed, Monte Carlo, seed {s}: end of each stage")
    t, x, y = stages(ax, "ra_m1_gkl_s0", INTERESTING[0], "s", "annealed, KL bound, seed 0: end of each stage")
    k13 = (x[t == 13][0], y[t == 13][0])
    stages(ax, "ra_b2_gkl_s0", INTERESTING[1], "D", "annealed, KL bound, from a memory that never had uniformity")
    # the 8-d b ramp's stage ends
    S = [json.loads(l) for l in C.B_RUN.read_text().splitlines() if l.strip()]
    bp = [v for v in S if isinstance(v.get("stage"), int)]
    base_b = [v for v in S if v.get("stage") == "base"][-1]
    bref = (base_b["mse"] + base_b["bce"]) if REL else 1.0  # b: its own starting point (full-information b)
    bx, by = X(np.array([v["Cu"] for v in bp])), np.array([v["mse"] + v["bce"] for v in bp]) / bref
    ax.scatter(bx, by, c=C.ramp(INTERESTING[3])(np.linspace(0.25, 1, len(bx))), s=26, marker="P", zorder=3,
               edgecolors="none")
    ax.scatter([], [], color=INTERESTING[3], s=26, marker="P", label="8-d b (separate bottleneck): end of each stage")
    fin = [v for v in S if v.get("stage") == "final"][0]
    bstar = (X(fin["Cu"]), (fin["mse"] + fin["bce"]) / bref)
    ax.scatter(*bstar, marker="*", s=200, color=C.ramp(INTERESTING[3])(1.0), zorder=5, edgecolors="white", lw=0.6,
               label="8-d b: the weight used for the carried b")
    import pandas as pd
    d = pd.read_csv(L / "bpost_infomix_b8_s0/reward_mlp_probe/eval_v2_per_episode.csv")
    sn = d.seen & (d.n <= 4)
    note(ax, bstar, f"8-d b (carried)\nseen {d.argmax[sn].mean():.2f} / unseen {d.argmax[~sn].mean():.2f}", (8, 14))
    # runs with one end point
    for k, mk in (("00", "o"), ("07", "s"), ("15", "D")):
        single(ax, f"ra_b1_gmc_k{k}_s0", RIVAL, mk, f"constant weight from scratch, Monte Carlo, λ₀·2^{int(k)}")
        single(ax, f"ra_b1_gkl_k{k}_s0", "#f58ca0", mk, f"constant weight from scratch, KL bound, β₀·2^{int(k)}")
    single(ax, "ra_b0_gmc_s0", "#b3b3b3", "X", "weight 0 from scratch (B0-G)")
    ctl = None
    for s, mk in ((0, "o"), (1, "^"), (2, "v")):            # at the stage-14 checkpoint (the one scored and carried)
        tc, xc, yc = C.path(f"ra_m1ctl_gmc_s{s}", True)
        p = (X(xc[tc == 14][0]), yc[tc == 14][0] / ref(f"ra_m1ctl_gmc_s{s}"))
        ax.scatter(*p, color="#6b6b6b", s=70, marker=mk, zorder=4, edgecolors="white", lw=0.6,
                   label=f"annealing protocol at weight 0 (control), seed {s}, at the stage-14 step")
        tag(ax, p, f"ra_m1ctl_gmc_s{s}", "stage_14")
        ctl = p if s == 0 else ctl
    for k in ("08", "09", "14", "15"):
        single(ax, f"ra_m1_gmc_s0_hold{k}", INTERESTING[2], "h", None, s=60)
    ax.scatter([], [], color=INTERESTING[2], marker="h", s=60, label="hold at stage 8 / 9 / 14 / 15 for 5,000 steps")
    single(ax, "ra_m1_gmc_s0_cool", INTERESTING[4], "<", "cooled back from stage 15")
    # Monte Carlo heated further (weight x sqrt2 every 2,500 steps): end of each stage, so the collapse shows
    ex = {}
    for s_, mk in ((0, ">"), (1, "<")):
        ex[s_] = stages(ax, f"ra_m1_gmc_s{s_}_ext", INTERESTING[4], mk,
                        f"Monte Carlo heated further from stage 14 / final (seed {s_}): end of each stage", size=70, z=6)
    t0, x0, y0 = ex[0]
    note(ax, (x0[t0 == t0[t0 > 1].min()][0], y0[t0 == t0[t0 > 1].min()][0]),
         "Monte Carlo collapsed: memory gone\n(rate 1.6 → 0 nats in one stage)", (14, 6))
    single(ax, "ra_agent_gmc_s0", "#3b0a55", "*", "annealed by an agent (metallurgist), final", s=150)
    ax.scatter(*k13, s=130, facecolors="none", edgecolors="black", lw=1.3, zorder=6)
    note(ax, k13, "KL stage 13 (carried)\nseen 1.00 / unseen 1.00", (-40, 22), hl=True)
    ax.scatter(*ctl, s=130, facecolors="none", edgecolors="black", lw=1.3, zorder=6)
    note(ax, ctl, "control, seed 0 (carried)\nseen 1.00 / unseen 0.39", (-45, 22))
    C.axes(ax, (-0.05, 1300), (0.0072, 0.0245))
    if XLIN:
        ax.set_xscale("linear"); ax.set_xlim(-0.08, 3.4)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.25]); ax.set_xticklabels(["0", "0.5", "1", "1.5", "2", "2.5", "3", "≥3"])
    if REL:
        ax.set_ylim(0.88, 1.85)        # seed 1's heated-further collapse (2.5-2.8x its very good start) is off the top
        ax.annotate("↑ seed 1 heated further: 0.34 nats at 2.5×, then collapse at 2.7–2.8×", (0.25, 1.85),
                    xytext=(0, -12), textcoords="offset points", fontsize=7, color="#3a3a3a")
        ax.set_ylabel("distortion relative to its own starting memory: D / D(start)")

    ax.set_title("Every Gaussian run, end points only" + (": distortion relative to the start vs information kept"
                 if REL else ""), loc="left")
    ax.legend(fontsize=6.8, loc="upper right", ncol=1, framealpha=0.95)
    fig.text(0.01, 0.0, ("y = D divided by the D of the fully trained memory the run started from (anneals: their stage −1; from-scratch "
             "runs: seed 0's R0; 8-d b: its full-information start). " + ("x: rates above 3 nats (where the estimate only "
             "overstates) piled at the right edge. " if XLIN else "") if REL else "") + "One point = the memory at the end of training at one fixed weight (annealed runs: the end of "
             "each 1,500-step stage, light = low weight, dark = high). Same 2,048 validation anchors for every run. "
             "Small numbers: seen / unseen 4–8 exact find of a reward MLP on the memory read directly (μ + σε, the "
             "channel the decoder reads; μ = noise-free centre), eval v2, mean of the MLP seeds. Boxes (carried): memory "
             "carried frame by frame by a DMT updater, reward-MLP ball-cup accuracy. Seen = 0–4 seen orders, unseen = "
             "4–8 swaps in unseen orders.", fontsize=7, color="#6b6b6b", wrap=True)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = ROOT / "figures/rate_annealing/rd_endpoints"
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"{out}.png")


if __name__ == "__main__":
    main()

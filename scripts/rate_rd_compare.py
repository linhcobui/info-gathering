"""Constant-weight vs annealed Gaussian runs on the same rate–distortion axes (docs/RATE_ANNEALING_PROTOCOL.md).

Constant weight (from scratch): one line through every validation (every 2,000 steps), light = early, dark = late.
Annealed (from R0, or from B0-G at 20k for B2-G): one point per stage end, light = cold, dark = hot (weight doubles
per point). Every point: one validation on the same 2,048 anchors (monitor episodes 6700:7200, micro-batches of 128).
    x  R_mc: leave-one-out Monte Carlo estimate of I(history; z) [nats], the same estimator for every run
    y  D: future-head latent MSE (per standardised SD3 number) + reward BCE

    pixi run python scripts/rate_rd_compare.py  -> figures/rate_annealing/rd_compare_2panel.{png,pdf}, rd_compare_1panel.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import HIGHLIGHT, INTERESTING, RIVAL, apply  # noqa: E402

L = ROOT / "logdir/smt_sd3"


def ramp(hex_):
    c = np.array(to_rgb(hex_))
    return LinearSegmentedColormap.from_list("r", [1 - 0.18 * (1 - c), c, 0.55 * c])


FIXED = [("ra_b0_gmc_s0", "constant: weight 0 (B0-G)", ramp("#b3b3b3"), "o")]
for k, mk in (("00", "o"), ("07", "s"), ("15", "D")):
    FIXED.append((f"ra_b1_gmc_k{k}_s0", f"constant: Monte Carlo, λ₀·2^{int(k)}", ramp(INTERESTING[2]), mk))
    FIXED.append((f"ra_b1_gkl_k{k}_s0", f"constant: KL bound, β₀·2^{int(k)}", ramp(RIVAL), mk))
ANNEAL = [("ra_m1_gmc_s0", "annealed: Monte Carlo, from R0", ramp(HIGHLIGHT), "o"),
          ("ra_m1_gkl_s0", "annealed: KL bound, from R0", ramp(INTERESTING[0]), "s"),
          ("ra_b2_gkl_s0", "annealed: KL bound, from a memory that never had uniformity", ramp(INTERESTING[1]), "D"),
          ("ra_m1ctl_gmc_s0", "annealed protocol, weight 0 (control)", ramp("#6b6b6b"), "o"),
          ("ra_agent_gmc_s0", "annealed by an agent (metallurgist in the loop), every 1,000 steps", ramp(INTERESTING[4]), "P")]


B_RUN = ROOT / "outputs/ball_bottleneck/smtdec_b8_infomix/stages.jsonl"   # the 8-d b min-I ramp that worked


def draw_b(ax):
    """The carried-b pipeline's min-I ramp (docs/CARRIED_B.md): 8-d Gaussian b of R0's z, read by R0's frozen decoder
    through a trained lift-back; rate = the same leave-one-out Monte Carlo estimator (held-out batches of 96)."""
    if not B_RUN.exists():
        return
    S = [json.loads(l) for l in B_RUN.read_text().splitlines() if l.strip()]
    base = [v for v in S if v.get("stage") == "base"][-1]
    pts = [base] + [v for v in S if isinstance(v.get("stage"), int)]
    x = np.array([v["Cu"] for v in pts]); y = np.array([v["mse"] + v["bce"] for v in pts])
    cmap = ramp(INTERESTING[3]); c = np.linspace(0.25, 1.0, len(x))
    seg = np.stack([np.stack([x, y], 1)[:-1], np.stack([x, y], 1)[1:]], 1)
    ax.add_collection(LineCollection(seg, colors=cmap(c[1:]), lw=2.2))
    ax.scatter(x, y, c=cmap(c), s=18, marker="v", zorder=3, edgecolors="none")
    fin = [v for v in S if v.get("stage") == "final"][0]
    ax.scatter([fin["Cu"]], [fin["mse"] + fin["bce"]], marker="*", s=180, color=cmap(1.0), zorder=5,
               label="8-d b, min-I ramp (CARRIED_B; ★ = the λ* used, WM 1.00 on eval v2 after DMT)")


def lines(run):
    f = L / run / "validation.jsonl"
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def path(run, annealed):
    V = lines(run)
    a0 = json.loads((L / run / "config.json").read_text())["arguments"] if V else {}
    if annealed and V and a0.get("lam_mode") == "file":      # agent-controlled: every validation from the warm end on
        V = [v for v in V if v["step"] >= a0["stage_start"]]
        t = np.array([v["step"] for v in V], float)
    elif annealed and V:
        a = a0
        want = {a["stage_start"] + a["stage_steps"] * (k + 1): k for k in range(-1, a["n_stages"])}
        V = [v for v in V if v["step"] in want]
        t = np.array([want[v["step"]] for v in V], float)
    else:
        t = np.array([v["step"] for v in V], float)
    x = np.array([v.get("fit/rate_mc", np.nan) for v in V])
    y = np.array([v.get("fit/decoder", np.nan) + v.get("fit/reward", np.nan) for v in V])
    return t, x, y


def draw(ax, runs, annealed):
    for run, lab, cmap, mk in runs:
        if not (L / run / "config.json").exists():
            continue
        t, x, y = path(run, annealed)
        if len(t) < 2:
            continue
        c = 0.25 + 0.75 * (t - t.min()) / max(1.0, t.max() - t.min())
        pts = np.stack([x, y], 1)
        ax.add_collection(LineCollection(np.stack([pts[:-1], pts[1:]], 1), colors=cmap(c[1:]), lw=2.2))
        ax.scatter(x, y, c=cmap(c), s=18, marker=mk, zorder=3, edgecolors="none")
        ax.scatter(x[-1:], y[-1:], color=cmap(1.0), s=58, marker=mk, zorder=4, label=lab)


def axes(ax, xlim, ylim):
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.5)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks([0, 0.5, 1, 2, 3, 5, 10, 30, 100, 300, 1000])
    ax.set_xticklabels(["0", "0.5", "1", "2", "3", "5", "10", "30", "100", "300", "1000"])
    ax.set_xlabel("rate R_mc: Monte Carlo I(history; z) [nats; trustworthy below ~2.4, an over-estimate above]")
    ax.set_ylabel("distortion D: latent MSE + reward BCE")


NOTE = ("Each point: one validation on N = 2,048 anchors of monitor episodes 6700–7199. Constant weight: from scratch, "
        "a point every 2,000 steps (light = early, dark = late).\nAnnealed: a point per stage end, weight doubling each "
        "point (light = cold, dark = hot). Same rate estimator (leave-one-out Monte Carlo) for every run.\n8-d b (teal): stage ends of its min-I ramp, read through R0's frozen decoder; held-out anchors of the same episodes, batches of 96.")


def main():
    apply(8.5)
    xlim, ylim = (-0.05, 1300), (0.0115, 0.033)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    draw(axs[0], FIXED, False); axes(axs[0], xlim, ylim)
    axs[0].set_title("a  constant rate weight (classical)", loc="left")
    draw(axs[1], ANNEAL, True); draw_b(axs[1]); axes(axs[1], xlim, ylim)
    axs[1].set_title("b  annealed rate weight", loc="left")
    for ax in axs:
        ax.legend(fontsize=7.2, loc="upper right")
    fig.suptitle("Gaussian memory, distortion vs information kept\n" + NOTE, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ROOT / "figures/rate_annealing/rd_compare_2panel"
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out}.pdf", bbox_inches="tight")

    fig, ax = plt.subplots(1, 1, figsize=(10, 6.5))
    draw(ax, FIXED, False); draw(ax, ANNEAL, True); draw_b(ax); axes(ax, xlim, ylim)
    ax.set_title("constant vs annealed rate weight", loc="left")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.suptitle("Gaussian memory, distortion vs information kept\n" + NOTE, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out1 = ROOT / "figures/rate_annealing/rd_compare_1panel"
    fig.savefig(f"{out1}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{out1}.pdf", bbox_inches="tight")
    print(f"{out}.png\n{out1}.png")


if __name__ == "__main__":
    main()

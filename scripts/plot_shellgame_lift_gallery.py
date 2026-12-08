"""Gallery of imagined cup lifts on the eval-wait store: for a few episodes, the real lift of each cup (left / middle /
right) next to two imagined draws of the same lift from P_ctx, P_txt and P_{inf, ctx = h_t}.

    pixi run python scripts/plot_shellgame_lift_gallery.py

Reads <run>/eval_shellgame/wait04_k16[...]_gallery/{frames.npz,per_question.csv} (scripts/eval_shellgame_sd3.py
--store wait04 --episodes ...) and the real branch frames of data/shellgame_eval_wait04.zarr (224 px, shown at 64 px
after PIL BOX, as the models see them). Shows branch frame SHOW (the cup fully up). Writes
figures/shellgame_recall/lift_gallery.{png,pdf}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import MODEL_COLOURS as MC, MUTED, apply  # noqa: E402

SHOW = 6                                                        # branch frames 4-7 are scored; 6 = cup fully up
MODELS = [("sg04s_sd3fm_h8f16_s0", "wait04_k16_ema_060k_gallery", MC["P_ctx"], r"$P_{\mathrm{ctx}}$"),
          ("sg04s_sd3fm_ptxt_s0", "wait04_k16_gallery", MC["P_txt"], r"$P_{\mathrm{txt}}$"),
          ("sg3_sd3fm_full_s0", "wait04_k16_gallery", MC["P_inf"], r"$P_{\infty,\,\mathrm{ctx}=h_t}$")]
CUPS = ["left", "middle", "right"]
DRAWS = 2


def box64(img):
    return np.asarray(Image.fromarray(img).resize((64, 64), Image.BOX))


def main():
    g = zarr.open_group(str(ROOT / "data/shellgame_eval_wait04.zarr"), mode="r")
    runs = []
    for run, sub, c, lab in MODELS:
        d = ROOT / "logdir/sd3fm" / run / "eval_shellgame" / sub
        f = np.load(d / "frames.npz")
        q = pd.read_csv(d / "per_question.csv")
        runs.append((f["frames"], f["episodes"], q, c, lab))
    eps = runs[0][1]
    assert all(np.array_equal(r[1], eps) for r in runs)
    apply()
    rows = 1 + DRAWS * len(runs)
    fig, ax = plt.subplots(rows, 3 * len(eps), figsize=(1.0 * 3 * len(eps) + 0.8, 1.13 * rows + 0.6),
                           gridspec_kw=dict(wspace=0.06, hspace=0.32, left=0.06, right=0.995, top=0.88, bottom=0.04))
    for j, e in enumerate(eps):
        e = int(e)
        final, n, w = int(g["final_slot"][e]), int(g["n_swaps"][e]), int(g["wait"][e])
        for s in range(3):
            col = 3 * j + s
            ax[0, col].imshow(box64(g["branches/rgb"][e, s, SHOW]))
            ax[0, col].set_title(f"lift {CUPS[s]}", fontsize=7, color="#ff9500" if s == final else MUTED)
            for m, (fr, _, q, c, lab) in enumerate(runs):
                p = float(q[(q.ep == e) & (q.slot == s)].p_hat.iloc[0])
                for k in range(DRAWS):
                    A = ax[1 + DRAWS * m + k, col]
                    A.imshow(fr[j, s, k, SHOW])
                    if k == DRAWS - 1:
                        A.text(0.5, -0.06, f"ball in {p * 16:.0f}/16", transform=A.transAxes, ha="center", va="top",
                               fontsize=6, color=c)
        ax[0, 3 * j + 1].text(0.5, 1.28, f"episode {e}: {n} swap{'s' * (n != 1)}, wait {w} frames, "
                                         f"ball under {CUPS[final]}", transform=ax[0, 3 * j + 1].transAxes,
                              ha="center", va="bottom", fontsize=7.5)
    for A in ax.flat:
        A.set_xticks([])
        A.set_yticks([])
        for sp in A.spines.values():
            sp.set_visible(False)
    ax[0, 0].set_ylabel("real", fontsize=8)
    for m, (*_, c, lab) in enumerate(runs):
        for k in range(DRAWS):
            ax[1 + DRAWS * m + k, 0].set_ylabel(f"{lab}\ndraw {k + 1}", fontsize=7.5, color=c)
    fig.text(0.01, 0.985, "Imagined cup lifts, shell game (cups-3)", fontsize=11, ha="left", va="top")
    fig.text(0.01, 0.0,
             "Eval-wait store (0–4-swap eval-v2 episodes + still frames after the last swap). Row 'real': the true "
             f"branch frame {SHOW} (cup fully up), 224 px resized to 64 px with PIL BOX as the models see it; the cup "
             "that holds the ball is titled in orange. Model rows: two of the 16 imagined rollouts of the same lift, "
             f"frame {SHOW}, decoded by the SD3 VAE; 'ball in x/16' = rollouts in which the frozen detector finds the "
             "ball (answer 'ball' iff >= 8).", fontsize=7, color=MUTED, wrap=True, va="top")
    out = ROOT / "figures/shellgame_recall"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"lift_gallery.{ext}", bbox_inches="tight", dpi=200)
    print(out / "lift_gallery.png")


if __name__ == "__main__":
    main()

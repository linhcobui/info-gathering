"""press_button: t-SNE of the carried memory b_t (frozen DMT GRU updater of pb_klh48sv_s0 stage 09) on the 20 held-out
final-test demos (seeds 5000-5019), next to the same t-SNE of the current frame alone (docs/PRESS_BUTTON.md §5.3).

Labels (from the annotations, used only for colour and scoring): r = presses still to do on the current button,
phase = which button the robot is on. Frames during the left / middle presses (phases 1, 2), every 2nd frame.
Score in each panel title: 5-nearest-neighbour accuracy of r on the held-out demos, neighbours taken from the 50
training demos (same representation, same frames rule).

    pixi run python scripts/pb_tsne.py --device cuda:1
    -> figures/press_button/tsne_carried_b.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pb_dmt import carried, load_updater  # noqa: E402
from pb_mem import OUT, PBData, load_ckpt  # noqa: E402
from pb_probe import FIT_ANN, labels  # noqa: E402
import figure_style  # noqa: E402


def frame_feats(D):
    """current frame alone: pooled DINO grids of the 4 cameras pooled again to 4x4, flattened, + joint state."""
    out = []
    for s in range(0, len(D.act), 2048):
        x = D.x[s:s + 2048].float()                                          # (n, 4, 64, 384)
        g = x.reshape(-1, 4, 8, 8, 384).permute(0, 1, 4, 2, 3).reshape(-1, 4 * 384, 8, 8)
        out.append(torch.cat([F.avg_pool2d(g, 2).flatten(1), D.q[s:s + 2048] * 10], 1).cpu())
    return torch.cat(out)


def knn_acc(Xf, yf, Xt, yt, k=5):
    from sklearn.neighbors import KNeighborsClassifier
    return float((KNeighborsClassifier(k).fit(Xf, yf).predict(Xt) == yt).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pb_klh48sv_s0")
    ap.add_argument("--stage", default="09")
    ap.add_argument("--device", default="cuda:1")
    a = ap.parse_args()
    dev = a.device
    _, ck = load_ckpt(OUT / a.run / f"stage_{a.stage}.pt", dev)
    upd = load_updater(OUT / a.run / f"dmt_{a.stage}" / "updater.pt", dev)
    res = {}
    for name, cache, ann in (("fit", ROOT / "data/rmbench/pb50_dino", FIT_ANN),
                             ("test", ROOT / "data/rmbench/pbfinal_dino", ROOT / "data/rmbench/pbfinal_annotation.json")):
        D = PBData(cache, dev, stats=ck["stats"])
        Y, P, _ = labels(D, cache, ann)
        with torch.no_grad():
            b = carried(upd, D).cpu().numpy()
            fr = frame_feats(D)
        ep = np.repeat(np.arange(D.E), D.len)
        res[name] = dict(b=b, fr=fr, r=Y["r"], P=P, ep=ep, E=D.E)
        del D
        torch.cuda.empty_cache()
    # frame features: PCA (fitted on the training demos) to 64 dims
    f, t = res["fit"], res["test"]
    mu = f["fr"].mean(0)
    _, _, V = torch.pca_lowrank((f["fr"][::2] - mu).to(dev), q=64, center=False, niter=4)
    for r in (f, t):
        r["frp"] = ((r["fr"] - mu).to(dev) @ V).cpu().numpy()
    sel = lambda r: np.where(np.isin(r["P"], (1, 2)))[0][::2]
    sf, st = sel(f), sel(t)
    acc_b = knn_acc(f["b"][sf], f["r"][sf], t["b"][st], t["r"][st])
    acc_f = knn_acc(f["frp"][sf], f["r"][sf], t["frp"][st], t["r"][st])
    maj = float((t["r"][st] == np.bincount(f["r"][sf]).argmax()).mean())
    last_b = knn_acc(f["b"][sf], f["r"][sf] == 1, t["b"][st], t["r"][st] == 1)   # last press on this button?
    last_f = knn_acc(f["frp"][sf], f["r"][sf] == 1, t["frp"][st], t["r"][st] == 1)
    last_maj = float(max((t["r"][st] == 1).mean(), 1 - (t["r"][st] == 1).mean()))
    print(f"5-NN 'last press' (r = 1) accuracy: carried b {last_b:.2f}, frame {last_f:.2f}, majority {last_maj:.2f}")
    print(f"5-NN accuracy of r on held-out demos: carried b {acc_b:.2f}, frame {acc_f:.2f}, majority {maj:.2f}")
    from sklearn.manifold import TSNE
    emb_b = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(t["b"][st])
    emb_f = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(t["frp"][st])

    import matplotlib.pyplot as plt
    figure_style.apply()
    cols = {1: "#0048a6", 2: "#0091ff", 3: "#740cad", 4: "#0d948f", 5: "#850f67"}
    rr = np.minimum(t["r"][st], 6)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    panels = [(emb_b, rr, f"carried memory $b_t$ (128-d), colour = presses left\n5-NN accuracy {acc_b:.2f}"),
              (emb_f, rr, f"current frame only (4 cameras + joints), colour = presses left\n5-NN accuracy {acc_f:.2f}"),
              (emb_b, t["P"][st], "carried memory $b_t$, colour = button being pressed")]
    for k, (ax, (E, c, title)) in enumerate(zip(axs, panels)):
        if k < 2:
            for v in sorted(set(c)):
                m = c == v
                ax.scatter(E[m, 0], E[m, 1], s=3, lw=0, color=cols.get(v, "#cdb3ff"),
                           label=f"{v}" if v < 6 else "6+")
            ax.legend(title="presses left $r$", markerscale=4, fontsize=8, title_fontsize=8, loc="upper right")
        else:
            for v, nm, cl in ((1, "left", "#0048a6"), (2, "middle", "#0d948f")):
                m = c == v
                ax.scatter(E[m, 0], E[m, 1], s=3, lw=0, color=cl, label=nm)
            ax.legend(markerscale=4, fontsize=8, loc="upper right")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"press_button, 20 held-out demos (seeds 5000-5019), frames while pressing the left / middle button "
                 f"(every 2nd, N = {len(st)}); majority-class accuracy {maj:.2f}. 5-NN: neighbours from the 50 "
                 f"training demos, same representation.", fontsize=8.5, y=0.995)
    fig.tight_layout()
    out = ROOT / "figures/press_button"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "tsne_carried_b.png", dpi=170)
    json.dump(dict(knn5_carried_b=acc_b, knn5_frame=acc_f, majority=maj, last_press_carried_b=last_b,
                   last_press_frame=last_f, last_press_majority=last_maj, n_points=int(len(st))),
              open(out / "tsne_carried_b.json", "w"), indent=1)
    print("saved", out / "tsne_carried_b.png")


if __name__ == "__main__":
    main()

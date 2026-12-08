"""Raw vs SD3-VAE-decoded first_open frames for drawers the slot reader flags UNREADABLE on the REAL frame.

    pixi run python scripts/drawercube_unreadable_gallery.py --tag v3red --device cuda:0

Episodes: held-out (4500-4999) rows of figures/drawercube_recall/recall_<tag>.csv whose `real_read` (the reader on the
real first_open latent, decoded) contains an UNREADABLE slot; the first --n in episode order (no selection). Per episode:
whole raw 64 px frame | raw drawer crop | decoded drawer crop (ground-truth latent -> SD3 decoder), crops 8x nearest.
Boxes: the reader's 3x3 patch per slot, white = the slot read UNREADABLE. Title: truth / read on the decoded frame
(E empty, R red, ? unreadable). The reader is fitted on decoded frames, so it is not applied to the raw crop.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from drawercube.slot_reader import PIXELS, SlotReader, features  # noqa: E402
from figure_style import INK, MUTED, RIVAL, apply  # noqa: E402
from world_model.encoders.sd3_vae import decode_latents, load_vae  # noqa: E402

STORES = {"v3": ("data/drawercube_v3_train.zarr", "data/cache/drawercube_v3_train_sd3_64px.zarr"),
          "v3red": ("data/drawercube_v3red_train.zarr", "data/cache/drawercube_v3red_train_sd3_64px.zarr")}
LET = "ERYPG?"
R0, R1, C0, C1 = 20, 42, 27, 54                                            # drawer crop (rows, cols) of the 64 px frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v3red", choices=list(STORES))
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="figures/drawercube_slot_reader")
    a = p.parse_args()
    store, cache = STORES[a.tag]
    d = pd.read_csv(ROOT / f"figures/drawercube_recall/recall_{a.tag}.csv", dtype={"truth": str, "real_read": str})
    sel = d[d.real_read.str.contains("5")].head(a.n)
    g, c = zarr.open_group(ROOT / store, mode="r"), zarr.open_group(ROOT / cache, mode="r")
    starts = np.r_[0, g["episode_ends"][:-1]]
    idx = [int(starts[e]) + int(fo) for e, fo in zip(sel.ep, sel.first_open)]
    raw = np.stack([g["rgb"][i] for i in idx])
    vae = load_vae(c.attrs["vae"], a.device, c.attrs.get("vae_revision"))
    dec = decode_latents(vae, torch.from_numpy(np.stack([c["latents"][i] for i in idx]).astype(np.float32)).to(a.device))
    reader = SlotReader.load(ROOT / f"figures/drawercube_slot_reader/reader_{a.tag}.json")
    r_dec = reader.read(features(dec))

    apply()
    cols = 3
    fig, ax = plt.subplots(len(sel), cols, figsize=(6.3, 2.0 * len(sel)), gridspec_kw=dict(width_ratios=[1, 1.2, 1.2]))
    for i, (e, t) in enumerate(zip(sel.ep, sel.truth)):
        for j, (img, title) in enumerate([(raw[i], f"ep {e}: raw frame"), (raw[i][R0:R1, C0:C1], "raw crop"),
                                          (dec[i][R0:R1, C0:C1], "decoded GT latent")]):
            A = ax[i, j]
            A.imshow(img, interpolation="nearest")
            A.set_xticks([]), A.set_yticks([])
            A.spines[:].set_visible(False)
            if j:
                rd = r_dec[i]
                for s, (r, cc) in enumerate(PIXELS):
                    bad = j == 2 and rd[s] == 5
                    A.add_patch(Rectangle((cc - C0 - 1.5, r - R0 - 1.5), 3, 3, fill=False, lw=1.6 if bad else 0.7,
                                          ec="white" if bad else MUTED))
                title += f"\ntruth {' '.join(LET[int(x)] for x in t)}" + (f"   read {' '.join(LET[x] for x in rd)}"
                                                                        if j == 2 else "")
            A.set_title(title, fontsize=7.5, color=RIVAL if (j == 2 and 5 in r_dec[i]) else INK)
    fig.tight_layout()
    fig.text(0.01, 0.0,
             f"drawercube {a.tag}, held-out episodes whose REAL first_open frame the slot reader flags unreadable after the "
             "SD3 VAE (the first {0} in episode order). Middle: raw 64 px render; right: the same frame's stored latent "
             "decoded (ground-truth latent -> SD3 decoder). Boxes = the reader's 3x3 patch per slot (white = read unreadable on the "
             "decoded frame). The reader is fitted on decoded frames, so it reads only the decoded crop. E empty, R red, "
             "? unreadable."
             .format(len(sel)), fontsize=7, color=MUTED, wrap=True, va="top")
    fig.tight_layout()
    out = ROOT / a.out / f"unreadable_raw_vs_decoded_{a.tag}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=200 if ext == "png" else None)
    print(f"{out}.png")


if __name__ == "__main__":
    main()

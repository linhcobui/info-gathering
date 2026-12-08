"""Per-frame decoder-loss weight for the cube-drawer v3red k5 cache: up-weight the frames where the drawer is pulled open
after the hidden period (user 2026-11-28: "when the drawer is opened ... up the losses through those frames").

    w_j = 1 + ALPHA  if raw frame 5j lies in [pull start, first_open] of its episode, else 1
    pull start = first frame after `hidden_end` whose drawer_slide is 5 mm below its value at hidden_end (closed 0.12)
    first_open = the store's mark (drawer fully out, gripper released; ~54 raw frames = ~11 k5 steps after pull start)

Written as `loss_weight_open<ALPHA>` (N,) float32 (train_smt_sd3.py --loss-weight-key; weighted mean over the batch's
target frames). Also writes `open_window` (N,) uint8 = the indicator (for metrics / probes).

  pixi run python scripts/add_open_weight_dc.py --alpha 10
"""
import argparse
import json
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--store", default="data/drawercube_v3red_train.zarr")
p.add_argument("--cache", default="data/cache/drawercube_v3red_k5_sd3_64px.zarr")
p.add_argument("--alpha", type=float, nargs="+", default=[10.0])
a = p.parse_args()

st = zarr.open_group(ROOT / a.store, mode="r")
g = zarr.open_group(ROOT / a.cache, mode="r+")
E = [json.loads(l) for l in open(ROOT / a.store / "episodes.jsonl")]
er = st["episode_ends"][:]; sr = np.r_[0, er[:-1]]
e5 = g["episode_ends"][:]; s5 = np.r_[0, e5[:-1]]
RI = g["raw_index"][:]
slide = st["drawer_slide"][:, 0]
ind = np.zeros(len(RI), np.uint8)
spans = []
for i, ep in enumerate(E):
    assert ep["index"] == i
    mk = ep["marks"]
    he, fo = sr[i] + mk["hidden_end"], sr[i] + mk["first_open"]
    mv = he + int(np.flatnonzero(slide[he:sr[i] + mk["first_open"] + 1] < slide[he] - 0.005)[0])
    raw = RI[s5[i]:e5[i]]
    sel = (raw >= mv) & (raw <= fo)
    ind[s5[i]:e5[i]] = sel
    spans.append(int(sel.sum()))
spans = np.array(spans)
print(f"open window: {ind.mean():.2%} of k5 frames; per episode {spans.min()}-{spans.max()} k5 steps (median {np.median(spans):.0f})")
g.create_dataset("open_window", data=ind, chunks=(1 << 20,), overwrite=True)
g["open_window"].attrs.update(dict(rule="raw frame 5j in [pull start, first_open]; pull start = first frame after hidden_end "
                                        "with drawer_slide 5 mm below its hidden_end value", source=a.store))
for al in a.alpha:
    key = f"loss_weight_open{al:g}"
    w = (1.0 + al * ind).astype(np.float32)
    g.create_dataset(key, data=w, chunks=(1 << 20,), overwrite=True)
    g[key].attrs.update(dict(alpha=al, rule="1 + alpha * open_window", note="user 2026-11-28"))
    print(f"wrote {key}: weighted share of the loss on open frames {(w * ind).sum() / w.sum():.1%}")

"""Gather fresh press_button demos (stock collector, seeds 4000+ / 5000+) into one manifest + one annotation file, in the
same episode order, for scripts/cache_dino_rmbench.py --manifest and scripts/pb_probe.py.

    python scripts/pb_testset.py                          -> validation set, seeds 4000-4019 (data/rmbench/pbtest_*)
    python scripts/pb_testset.py --glob 'pbF_s5*' --name pbfinal   -> final test set, seeds 5000-5019 (pbfinal_*)
"""
import argparse
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--glob", default="pb_s4*")
ap.add_argument("--name", default="pbtest")
A = ap.parse_args()
SRC = sorted(glob.glob(str(ROOT / "submodules/rmbench/data" / A.glob / "_tmp_collect_*/press_button/aloha_agilex")))

eps, ann = [], {}
for d in SRC:
    seeds = open(os.path.join(d, "seed.txt")).read().split()
    a = json.load(open(os.path.join(d, "language_annotation.json")))
    files = sorted(glob.glob(os.path.join(d, "data", "episode_*.hdf5")))
    for f in files:
        k = int(os.path.basename(f)[8:15])
        ann[f"episode_{len(eps)}"] = a[f"episode_{k}"]
        eps.append(dict(path=os.path.relpath(f, ROOT), seed=int(seeds[k])))
json.dump(dict(episodes=eps, sources=SRC), open(ROOT / f"data/rmbench/{A.name}_manifest.json", "w"), indent=1)
json.dump(ann, open(ROOT / f"data/rmbench/{A.name}_annotation.json", "w"), indent=1)
print(len(eps), "test episodes, seeds", [e["seed"] for e in eps])

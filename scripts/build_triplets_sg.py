"""Triplets for the SMT triplet loss (docs/TRIPLETLOSS_TESTS.md §5-6) from the VLM-judged routed pairs.

Pair label (VLM only): same_actions == yes, then positive if c_plus >= c_min and c_minus < 0.5, negative if
c_minus >= c_min and c_plus < 0.5, else skipped. Triplets = every (positive, negative) combination of an anchor;
margin factor c = min(c_plus(a,p), c_minus(a,n)) (the trainer multiplies by --trip-margin); weight per triplet
1 / (#positives x #negatives) of its anchor, so every anchor counts once. Tests from episodes >= 6,700 (the monitor
set the lifts_seen recall store is built from) are dropped. Privileged truth is used only for the printed accuracy.
Writes outputs/triplet_tests/triplets.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--pairs-dir", default="outputs/triplet_tests/vlm_routed")
p.add_argument("--c-min", type=float, default=0.7)
p.add_argument("--max-episode", type=int, default=6700)
p.add_argument("--out", default="outputs/triplet_tests/triplets.json")
a = p.parse_args()
D = ROOT / a.pairs_dir
pairs = {(q["anchor"], q["cand"]): q for q in json.load(open(D / "pairs.json"))}
rows = [json.loads(l) for l in open(D / "judged.jsonl")]
truth = {}
if (D / "scored_pairs.json").exists():
    truth = {(x["anchor"], x["cand"]): x["truth"] for x in json.load(open(D / "scored_pairs.json"))}

by_anchor = {}
for r in rows:
    q = pairs[(r["anchor"], r["cand"])]
    if max(q["A"]["ep"], q["B"]["ep"]) >= a.max_episode:
        continue
    j = r["parsed"] or {}
    if not str(j.get("same_actions", "")).strip().lower().startswith("y"):
        continue
    cp, cm = r["pos"]["c"], r["neg"]["c"]
    if cp is None or cm is None:
        continue
    lab = "pos" if (cp >= a.c_min and cm < 0.5) else "neg" if (cm >= a.c_min and cp < 0.5) else None
    if lab:
        by_anchor.setdefault(r["anchor"], {"A": q["A"], "pos": [], "neg": []})[lab].append(
            dict(test=q["B"], c=cp if lab == "pos" else cm, cand=r["cand"]))

trip, ok = [], []
for an, v in by_anchor.items():
    P, N = v["pos"], v["neg"]
    for p_ in P:
        for n_ in N:
            ref = lambda t: dict(ep=int(t["ep"]), t=int(t["t_q"]))
            trip.append(dict(anchor_test=an, a=ref(v["A"]), p=ref(p_["test"]), n=ref(n_["test"]),
                             c=float(min(p_["c"], n_["c"])), w=1.0 / (len(P) * len(N))))
            if truth:
                ok.append(truth.get((an, p_["cand"])) == "pos" and truth.get((an, n_["cand"])) == "neg")
Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(trip, open(ROOT / a.out, "w"), indent=1)
anchors = {t["anchor_test"] for t in trip}
print(f"{len(trip)} triplets from {len(anchors)} anchors (judged pairs {len(rows)}); mean margin factor "
      f"{np.mean([t['c'] for t in trip]):.3f}" + (f"; privileged check: {np.mean(ok):.3f} correct" if ok else ""))

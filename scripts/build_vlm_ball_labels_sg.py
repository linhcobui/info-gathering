"""Ball-cup labels for the carried b from the VLM tests, nothing privileged (user, 2026-11-20; docs/CARRIED_B.md §9).

Sources: the tests (outputs/reward_entropy_sg/tests.json: found by the reward-entropy label, start at the dip in g, z read
at t_q = o-1) and the VLM's turn-1 answers in every routed pair it judged (outputs/triplet_tests/vlm_routed/judged.jsonl:
actions_* and consequence_* in words). Per test, every answer about it (as clip A or B) is parsed:
  - revealed: the consequence says a ball becomes visible / is revealed / appears (and no negation);
  - which cup: the cup named in that sentence (left / middle|center / right). If none is named, the test's first lifted
    cup. A vote naming a cup that is not lifted in the test window (by the actions) is dropped. Words are mapped to action positions by the VLM's own action descriptions: the word it uses most often for
    each first-lift action index (the action is an input the models get anyway).
In the end-lift phase no swaps happen, so a ball revealed under cup k anywhere in the test window means the ball was
under k at t_q too. Label = majority over the test's answers (ties and "no ball" are skipped). Tests from episodes
>= 6,700 are dropped (the monitor set). The true ball cup is read only to print the label accuracy.
Writes outputs/ball_post/vlm_labels.json: [{ep, t, cls, votes, n}].
"""
import collections
import json
import re
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
tests = json.load(open(ROOT / "outputs/reward_entropy_sg/tests.json"))
pairs = {(q["anchor"], q["cand"]): q for q in json.load(open(ROOT / "outputs/triplet_tests/vlm_routed/pairs.json"))}
rows = [json.loads(l) for l in open(ROOT / "outputs/triplet_tests/vlm_routed/judged.jsonl")]
st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
ends = st["episode_ends"][:]; s0 = np.r_[0, ends[:-1]]; act = st["action"][:]
WORDS = {"left": "left", "leftmost": "left", "middle": "middle", "center": "middle", "centre": "middle",
         "right": "right", "rightmost": "right"}
REVEAL = re.compile(r"ball[^.]*\b(visible|revealed|appears|appear|seen|shows|uncovered)|"
                    r"\b(reveal|reveals|revealing)\b[^.]*ball")
NEG = re.compile(r"\bno (yellow )?ball\b|\bnot (visible|revealed)|\bempty\b|\bnothing\b|without (a |the )?ball")


def first_lift(ep, t_q):
    a = act[s0[ep] + t_q + 1]
    return int(np.argmax(a)) if a.any() else None


def cup_word(text):
    m = re.findall(r"\b(leftmost|rightmost|left|right|middle|center|centre)\b", text.lower())
    return WORDS[m[0]] if m else None


key = {}                                                                 # (ep, t_q) -> test id
for i, t in enumerate(tests):
    key[(t["ep"], t["t_q"])] = i
said = collections.defaultdict(list)                                    # test id -> [(actions text, consequence)]
for r in rows:
    j = r.get("parsed") or {}
    q = pairs[(r["anchor"], r["cand"])]
    for side in "AB":
        tid = key[(q[side]["ep"], q[side]["t_q"])]
        said[tid].append((str(j.get(f"actions_{side}", "")), str(j.get(f"consequence_{side}", ""))))

# word -> action index, from the VLM's own action descriptions of each test's first lift
vote = collections.defaultdict(collections.Counter)
for tid, L in said.items():
    k = first_lift(tests[tid]["ep"], tests[tid]["t_q"])
    for acts, _ in L:
        w = cup_word(acts)
        if k is not None and w:
            vote[k][w] += 1
word_to_idx = {}
for k, c in vote.items():
    word_to_idx[c.most_common(1)[0][0]] = k
print("cup word -> action index (from the VLM's action descriptions):", word_to_idx)

labels, right, n_rev, n_tests = [], 0, 0, 0
for tid, L in said.items():
    t = tests[tid]
    if t["ep"] >= 6700:
        continue
    n_tests += 1
    k0 = first_lift(t["ep"], t["t_q"])
    w_ = act[s0[t["ep"]] + t["start"]: s0[t["ep"]] + t["end"] + 1]
    lifted = set(np.flatnonzero(w_.any(0)).tolist())                       # cups lifted in the window (actions)
    votes = collections.Counter()
    for _, cons in L:
        c = cons.lower()
        if not REVEAL.search(c) or NEG.search(c):
            votes["none"] += 1
            continue
        w = cup_word(c)
        k = word_to_idx.get(w, k0) if w else k0
        if k in lifted:                                                     # a ball can only show under a lifted cup
            votes[k] += 1
    top = votes.most_common(2)
    if top[0][0] == "none" or top[0][0] is None or (len(top) > 1 and top[0][1] == top[1][1]):
        continue
    cls = int(top[0][0]); n_rev += 1
    truth = int(st["ball_slot"][s0[t["ep"]] + t["t_q"]])               # evaluation only
    right += cls == truth
    labels.append(dict(ep=int(t["ep"]), t=int(t["t_q"]), cls=cls, votes=int(top[0][1]), n=int(sum(votes.values()))))
out = ROOT / "outputs/ball_post/vlm_labels.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(labels, open(out, "w"), indent=1)
print(f"{n_tests} tests (episodes < 6,700) with VLM answers; {n_rev} labelled 'ball under cup k'; classes "
      f"{np.bincount([l['cls'] for l in labels], minlength=3).tolist()}; privileged check: {right / max(n_rev, 1):.3f} right")

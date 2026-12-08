"""VLM pair judge for the triplet-loss tests (docs/TRIPLETLOSS_TESTS.md §4-5), shell game 0-4. Pilot.

    pixi run python scripts/triplet_vlm_pairs_sg.py pairs  [--anchors 100 --k 6]   # sample anchors + candidates
    MUJOCO_GL=egl pixi run python scripts/shellgame_render_mp4.py --config configs/shellgame/train04s.yaml \
        --out data/shellgame_train04s_512px --episodes-file outputs/triplet_tests/vlm_pilot/episodes.json
    CUDA_VISIBLE_DEVICES=0 pixi run -e vllm python scripts/triplet_vlm_pairs_sg.py judge
    pixi run python scripts/triplet_vlm_pairs_sg.py score                            # privileged, scoring only

Tests: outputs/reward_entropy_sg/tests.json (entropy flags, start at the dip in g; §2.3c). Each anchor is asked
against K candidates drawn uniformly from the other tests.

Per pair, Qwen3.5-9B (vLLM, FP8 + MTP) sees only the two test clips (512 px, 20 fps, absolute timestamps):
  turn 1 (thinking): the actions in each clip, whether they are the same sequence, and the observable consequences
          -> JSON {actions_A, actions_B, same_actions, consequence_A, consequence_B}
  turn 2 (no thinking, 1 token): "same actions led to the SAME outcome?"      -> c_plus  = P(yes) / (P(yes)+P(no))
  turn 3 (no thinking, 1 token): "same actions led to DIFFERENT outcomes?"    -> c_minus
Pair label: positive if same_actions and c_plus >= c_min and c_minus < 0.5; negative if same_actions and
c_minus >= c_min and c_plus < 0.5; else skip. Prompts never name the objects, colours or task.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/triplet_tests/vlm_pilot"
FPS = 20.0

HEAD = ("You will see two short video clips, A and B. They come from different recordings of the same kind of "
        "scene, in which an agent acts on the scene. The time stamps of each clip count from the start of its own "
        "recording.")
Q1 = ("For each clip, describe in order every action the agent performs: what it does, and to which object at which "
      "position. Then say whether the sequence of actions is the same in A and B: the same actions, on objects at "
      "the same positions, in the same order. Then, for each clip, describe the observable consequence of each "
      "action: what became visible or changed because of it.\n\n"
      "Return only JSON in this form:\n"
      '{"actions_A": "...", "actions_B": "...", "same_actions": "yes" or "no", '
      '"consequence_A": "...", "consequence_B": "..."}')
Q_POS = ("Based on the clips and your answer: can you confidently say that the same actions led to the SAME "
         "observable outcome in A and B? Answer with one word: yes or no.")
Q_NEG = ("Based on the clips and your answer: can you confidently say that the same actions led to DIFFERENT "
         "observable outcomes in A and B? Answer with one word: yes or no.")


DESCRIBE = ("Describe this clip. List, in order, every action the agent performs, the position of the object it acts "
            "on, and the observable consequence of that action: what became visible or changed because of it.\n\n"
            "Also give two canonical signatures, so that clips can be compared exactly as strings:\n"
            "- action_signature: the actions in order as verb-position, one lowercase word each, comma-separated "
            "(for example \"push-right, open-top\").\n"
            "- outcome_signature: for each action in the same order, what became visible because of it, in one or two "
            "lowercase words, or \"nothing\", comma-separated.\n\n"
            "Return only JSON in this form:\n"
            '{"actions": [{"action": "...", "position": "...", "consequence": "..."}], '
            '"action_signature": "...", "outcome_signature": "..."}')


def load_frames_fn(em):
    vids = {}

    def clip(t):
        key = (t["ep"], t["start"], t["end"])
        if key not in vids:
            f, meta, _ = em.episode_frames(t["ep"], t["start"] / FPS, (t["end"] + 1) / FPS, fps=FPS)
            vids[key] = (f, meta, meta["frames_indices"][0] / FPS, (meta["frames_indices"][-1] + 1) / FPS)
        return vids[key]
    return clip


def cmd_describe(a):
    """Routing step: one VLM call per test (single clip) -> action and outcome signatures."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import event_memory_g1 as em
    em.set_dataset("sg04s20")
    tests = json.load(open(ROOT / "outputs/reward_entropy_sg/tests.json"))
    clip = load_frames_fn(em)
    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / "describe.jsonl"
    done = {json.loads(l)["test"] for l in open(out_f)} if out_f.exists() else set()
    todo = [i for i in range(len(tests)) if i not in done]
    if a.limit:
        todo = todo[:a.limit]
    eng = em.Engine(max_model_len=12000, max_num_seqs=a.seqs, video_pixels=22 * 512 * 512, max_videos=1,
                    gpu_mem=a.gpu_mem, seed=a.seed)
    t0 = time.time()
    for b in range(0, len(todo), a.chunk):
        idx = todo[b:b + a.chunk]
        contents = []
        for i in idx:
            f, m, s0_, s1_ = clip(tests[i])
            contents.append([{"type": "text", "text": f"A video clip (seconds {s0_:.2f} to {s1_:.2f} of its recording), "
                                                       "in which an agent acts on a scene:"},
                             {"type": "video", "video": (f, m)}, {"type": "text", "text": DESCRIBE}])
        res = eng.chat(contents, think_budget=a.think, answer_tokens=a.answer)
        with open(out_f, "a") as fh:
            for i, r in zip(idx, res):
                fh.write(json.dumps(dict(test=i, answer=r["answer"], thinking_cut=r["thinking_cut"],
                                         parsed=em.parse_json(r["answer"], key="action_signature"))) + "\n")
        n = b + len(idx)
        print(f"describe {n}/{len(todo)}, {(time.time() - t0) / n:.2f} s/clip", flush=True)


def norm_sig(x):
    return ",".join(w.strip().lower().replace(" ", "") for w in str(x or "").split(",") if w.strip())


def cmd_route(a):
    """Assign candidates to anchors: only tests with the same action signature are paired; each anchor gets up to
    K/2 candidates with the same outcome signature (likely positives) and up to K/2 with a different one (likely
    negatives), topped up from its group. Groups of size 1 are dropped."""
    tests = json.load(open(ROOT / "outputs/reward_entropy_sg/tests.json"))
    D = {r["test"]: r["parsed"] or {} for r in map(json.loads, open(OUT / "describe.jsonl"))}
    act = {i: norm_sig(D[i].get("action_signature")) for i in D}
    out = {i: norm_sig(D[i].get("outcome_signature")) for i in D}
    groups = {}
    for i, k in act.items():
        if k:
            groups.setdefault(k, []).append(i)
    rng = np.random.default_rng(a.seed)
    pairs = []
    anchors = [i for i in sorted(D) if act[i] and len(groups[act[i]]) > 1]
    rng.shuffle(anchors)
    for i in anchors:
        G = [j for j in groups[act[i]] if j != i]
        same = [j for j in G if out[j] == out[i]]; diff = [j for j in G if out[j] != out[i]]
        h = a.k // 2
        pick = list(rng.permutation(same)[:h]) + list(rng.permutation(diff)[:h])
        rest = [j for j in rng.permutation(G) if j not in pick]
        pick += rest[:a.k - len(pick)]
        for j in pick:
            pairs.append(dict(anchor=int(i), cand=int(j), A=tests[int(i)], B=tests[int(j)],
                              route_same_outcome=out[int(j)] == out[i]))
    json.dump(pairs, open(OUT / "pairs.json", "w"), indent=1)
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    print(f"{len(D)} described, {sum(1 for v in D.values() if v)} parsed; {len(groups)} action groups "
          f"(largest {sizes[:8]}); {len(anchors)} anchors, {len(pairs)} pairs")


def cmd_route_latent(a):
    """Assign candidates to anchors from the tests' own frames (label-free, no VLM): distance = L2 between the two
    tests' SD3 latent sequences over their common length. The shell game renders deterministically, so the
    distances fall in bands (docs/TRIPLETLOSS_TESTS.md §4.4):
      d < pos_max            identical clips                 -> candidate positives (same action, same outcome)
      neg_lo <= d < neg_hi   one local change (the outcome)  -> candidate negatives
    Each anchor gets --n-pos random candidates from the first band and --n-neg from the second; the VLM judges all."""
    import zarr
    import torch
    tests = json.load(open(ROOT / "outputs/reward_entropy_sg/tests.json"))
    c = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
    ends = c["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
    n = len(tests); ln = np.array([t["end"] - t["start"] + 1 for t in tests]); Lm = ln.max()
    Z = np.zeros((n, Lm, 1024), np.float32)
    for i, t in enumerate(tests):
        Z[i, :ln[i]] = c["latents"][st0[t["ep"]] + t["start"]:st0[t["ep"]] + t["end"] + 1].astype(np.float32).reshape(ln[i], -1)
    Z = torch.tensor(Z); lt = torch.tensor(ln)
    D = np.zeros((n, n), np.float32)
    for i in range(n):
        mask = (torch.arange(Lm)[None] < torch.minimum(lt[i], lt)[:, None]).float()
        D[i] = ((Z[i][None] - Z).pow(2).sum(-1) * mask).sum(1).sqrt().numpy()
    np.fill_diagonal(D, np.inf)
    rng = np.random.default_rng(a.seed)
    pairs = []
    anchors = rng.permutation(n)
    for i in anchors:
        P = np.flatnonzero(D[i] < a.pos_max); N = np.flatnonzero((D[i] >= a.neg_lo) & (D[i] < a.neg_hi))
        for j in rng.permutation(P)[:a.n_pos]:
            pairs.append(dict(anchor=int(i), cand=int(j), A=tests[int(i)], B=tests[int(j)], route="pos", d=float(D[i, j])))
        for j in rng.permutation(N)[:a.n_neg]:
            pairs.append(dict(anchor=int(i), cand=int(j), A=tests[int(i)], B=tests[int(j)], route="neg", d=float(D[i, j])))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "latent_dist.npy", D)
    json.dump(pairs, open(OUT / "pairs.json", "w"), indent=1)
    print(f"{n} anchors, {len(pairs)} pairs; per anchor: pos band {np.mean((D < a.pos_max).sum(1)):.1f}, "
          f"neg band {np.mean(((D >= a.neg_lo) & (D < a.neg_hi)).sum(1)):.1f}")


def cmd_pairs(a):
    tests = json.load(open(ROOT / "outputs/reward_entropy_sg/tests.json"))
    rng = np.random.default_rng(a.seed)
    anchors = rng.choice(len(tests), a.anchors, replace=False)
    pairs = []
    for i in anchors:
        others = np.setdiff1d(np.arange(len(tests)), [i])
        for j in rng.choice(others, a.k, replace=False):
            pairs.append(dict(anchor=int(i), cand=int(j), A=tests[int(i)], B=tests[int(j)]))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(pairs, open(OUT / "pairs.json", "w"), indent=1)
    eps = sorted({p["A"]["ep"] for p in pairs} | {p["B"]["ep"] for p in pairs})
    json.dump({"episodes": eps}, open(OUT / "episodes.json", "w"))
    print(f"{len(pairs)} pairs from {a.anchors} anchors x {a.k}; {len(eps)} episodes")


def cmd_judge(a):
    sys.path.insert(0, str(ROOT / "scripts"))
    import event_memory_g1 as em
    from vllm import SamplingParams
    em.set_dataset("sg04s20")
    pairs = json.load(open(OUT / "pairs.json"))
    if a.limit:
        pairs = pairs[:a.limit]
    clip = load_frames_fn(em)

    def parts(p):
        fa, ma, a0, a1 = clip(p["A"]); fb, mb, b0, b1 = clip(p["B"])
        return [{"type": "text", "text": HEAD + f"\n\nClip A (seconds {a0:.2f} to {a1:.2f} of its recording):"},
                {"type": "video", "video": (fa, ma)},
                {"type": "text", "text": f"Clip B (seconds {b0:.2f} to {b1:.2f} of its recording):"},
                {"type": "video", "video": (fb, mb)},
                {"type": "text", "text": Q1}]

    eng = em.Engine(max_model_len=16000, max_num_seqs=a.seqs, video_pixels=22 * 512 * 512, max_videos=2,
                    gpu_mem=a.gpu_mem, seed=a.seed)
    tok = eng.llm.get_tokenizer()
    yes_ids = {i for w in ("yes", "Yes", " yes", " Yes", "YES") for i in tok.encode(w, add_special_tokens=False)[:1]}
    no_ids = {i for w in ("no", "No", " no", " No", "NO") for i in tok.encode(w, add_special_tokens=False)[:1]}
    out_f = OUT / "judged.jsonl"
    done = set()
    if out_f.exists():
        done = {(r["anchor"], r["cand"]) for r in map(json.loads, open(out_f))}
    todo = [p for p in pairs if (p["anchor"], p["cand"]) not in done]
    print(f"{len(todo)} pairs to judge ({len(done)} done)", flush=True)
    t0 = time.time()
    for b in range(0, len(todo), a.chunk):
        chunk = todo[b:b + a.chunk]
        res = eng.chat([parts(p) for p in chunk], think_budget=a.think, answer_tokens=a.answer)
        # turns 2 and 3: one token each, thinking off, P(yes) from the logprobs
        prompts, mms = [], []
        for p, r in zip(chunk, res):
            ps = parts(p)
            first = [{"type": q["type"]} if q["type"] == "video" else q for q in ps]
            for q in (Q_POS, Q_NEG):
                msgs = [{"role": "user", "content": first}, {"role": "assistant", "content": r["answer"]},
                        {"role": "user", "content": [{"type": "text", "text": q}]}]
                prompts.append(eng.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                                 enable_thinking=False))
                mms.append({"video": [q2["video"] for q2 in ps if q2["type"] == "video"]})
        sp = SamplingParams(max_tokens=1, logprobs=20, temperature=1.0)
        outs = eng.llm.generate([{"prompt": pr, "multi_modal_data": m} for pr, m in zip(prompts, mms)], sp,
                                use_tqdm=False)
        conf = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            py = sum(np.exp(v.logprob) for k, v in lp.items() if k in yes_ids)
            pn = sum(np.exp(v.logprob) for k, v in lp.items() if k in no_ids)
            conf.append(dict(p_yes=float(py), p_no=float(pn), c=float(py / (py + pn)) if py + pn > 0 else None,
                             token=o.outputs[0].text))
        with open(out_f, "a") as fh:
            for i, (p, r) in enumerate(zip(chunk, res)):
                j = em.parse_json(r["answer"], key="same_actions")
                fh.write(json.dumps(dict(anchor=p["anchor"], cand=p["cand"], answer=r["answer"],
                                         thinking=r["thinking"], thinking_cut=r["thinking_cut"], parsed=j,
                                         pos=conf[2 * i], neg=conf[2 * i + 1])) + "\n")
        n = b + len(chunk)
        print(f"{n}/{len(todo)} pairs, {(time.time() - t0) / n:.1f} s/pair", flush=True)


def cmd_score(a):
    import zarr
    st = zarr.open_group(ROOT / "data/shellgame_train04s.zarr", mode="r")
    c = zarr.open_group(ROOT / "data/cache/shellgame_train04s_sd3_64px.zarr", mode="r")
    ends = st["episode_ends"][:]; st0 = np.r_[0, ends[:-1]]
    act = st["action"][:]; rew = c["reward"][:]
    pairs = {(p["anchor"], p["cand"]): p for p in json.load(open(OUT / "pairs.json"))}
    rows = [json.loads(l) for l in open(OUT / "judged.jsonl")]

    def seg(t, arr):
        return arr[st0[t["ep"]] + t["start"]: st0[t["ep"]] + t["end"] + 1]

    recs = []
    for r in rows:
        p = pairs[(r["anchor"], r["cand"])]
        A, B = p["A"], p["B"]
        n = min(A["end"] - A["start"], B["end"] - B["start"]) + 1
        same_seq = bool((seg(A, act)[:n] == seg(B, act)[:n]).all())
        same_first = bool((act[st0[A["ep"]] + A["start"]] == act[st0[B["ep"]] + B["start"]]).all())
        rev_a, rev_b = int(rew[st0[A["ep"]] + A["flag_start"]]), int(rew[st0[B["ep"]] + B["flag_start"]])
        same_rew = bool((seg(A, rew)[:n] == seg(B, rew)[:n]).all())
        j = r["parsed"] or {}
        sa = str(j.get("same_actions", "")).strip().lower().startswith("y") if j else None
        cp, cm = r["pos"]["c"], r["neg"]["c"]
        lab = "skip"
        if sa and cp is not None and cm is not None:
            if cp >= a.c_min and cm < 0.5:
                lab = "pos"
            elif cm >= a.c_min and cp < 0.5:
                lab = "neg"
        truth = None if not same_seq else ("pos" if same_rew else "neg")
        recs.append(dict(anchor=r["anchor"], cand=r["cand"], json_ok=r["parsed"] is not None, vlm_same=sa,
                         same_seq=same_seq, same_first=same_first, reveal=(rev_a, rev_b), same_reveal=rev_a == rev_b,
                         same_rew=same_rew, c_plus=cp, c_minus=cm, label=lab, truth=truth))
    R = recs
    ok = [x for x in R if x["json_ok"]]
    res = dict(pairs=len(R), json_ok=len(ok))
    tp = sum(x["vlm_same"] and x["same_seq"] for x in ok); fp = sum(x["vlm_same"] and not x["same_seq"] for x in ok)
    fn = sum((not x["vlm_same"]) and x["same_seq"] for x in ok)
    res["Q1_vs_same_action_sequence"] = dict(vlm_yes=tp + fp, truth_yes=tp + fn, precision=tp / max(tp + fp, 1),
                                             recall=tp / max(tp + fn, 1))
    tp1 = sum(x["vlm_same"] and x["same_first"] for x in ok)
    res["Q1_vs_same_first_lift"] = dict(precision=tp1 / max(tp + fp, 1), truth_yes=sum(x["same_first"] for x in ok))
    for lab in ("pos", "neg"):
        L = [x for x in ok if x["label"] == lab]
        res[f"labelled_{lab}"] = dict(n=len(L),
                                      correct_full_test=sum(x["truth"] == lab for x in L) / max(len(L), 1),
                                      correct_first_reveal=sum((x["same_reveal"] if lab == "pos" else not x["same_reveal"])
                                                               and x["same_first"] for x in L) / max(len(L), 1))
    res["skipped_after_Q1_yes"] = sum(x["vlm_same"] and x["label"] == "skip" for x in ok)
    # c_plus / c_minus by truth, on pairs with the same action sequence
    for t in ("pos", "neg"):
        L = [x for x in ok if x["truth"] == t and x["c_plus"] is not None]
        if L:
            res[f"truth_{t}"] = dict(n=len(L), mean_c_plus=float(np.mean([x["c_plus"] for x in L])),
                                     mean_c_minus=float(np.mean([x["c_minus"] for x in L])))
    # triplets: anchor with >= 1 VLM positive and >= 1 VLM negative
    by_a = {}
    for x in ok:
        by_a.setdefault(x["anchor"], []).append(x)
    trip, trip_ok = 0, 0
    for an, L in by_a.items():
        P = [x for x in L if x["label"] == "pos"]; N = [x for x in L if x["label"] == "neg"]
        for p_ in P:
            for n_ in N:
                trip += 1; trip_ok += (p_["truth"] == "pos") and (n_["truth"] == "neg")
    res["triplets"] = dict(n=trip, correct=trip_ok / max(trip, 1),
                           anchors_with_a_triplet=sum(1 for L in by_a.values()
                                                      if any(x["label"] == "pos" for x in L)
                                                      and any(x["label"] == "neg" for x in L)))
    if any("route" in p_ for p_ in pairs.values()):
        for rt in ("pos", "neg"):
            L = [x for x in R if pairs[(x["anchor"], x["cand"])]["route"] == rt]
            res[f"routed_{rt}"] = dict(n=len(L), truly_pos=float(np.mean([x["truth"] == "pos" for x in L])),
                                       truly_neg=float(np.mean([x["truth"] == "neg" for x in L])),
                                       truly_diff_actions=float(np.mean([x["truth"] is None for x in L])),
                                       vlm_pos=float(np.mean([x["label"] == "pos" for x in L])),
                                       vlm_neg=float(np.mean([x["label"] == "neg" for x in L])))
    if any("route_same_outcome" in p_ for p_ in pairs.values()):            # routing quality (route step)
        pr = [(pairs[(x["anchor"], x["cand"])]["route_same_outcome"], x) for x in R]
        res["routing"] = dict(pairs=len(pr), same_action_sequence=float(np.mean([x["same_seq"] for _, x in pr])),
                              same_first_lift=float(np.mean([x["same_first"] for _, x in pr])),
                              routed_same_outcome_n=sum(s_ for s_, _ in pr),
                              routed_same_outcome_truly_same=float(np.mean([x["same_rew"] for s_, x in pr if s_] or [0])),
                              routed_diff_outcome_truly_diff=float(np.mean([not x["same_rew"] for s_, x in pr if not s_] or [0])))
    json.dump(res, open(OUT / "score.json", "w"), indent=1)
    json.dump(recs, open(OUT / "scored_pairs.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pairs", "describe", "route", "route_latent", "judge", "score"])
    p.add_argument("--out", default="outputs/triplet_tests/vlm_pilot")
    p.add_argument("--anchors", type=int, default=100)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--seqs", type=int, default=25)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--think", type=int, default=2000)
    p.add_argument("--answer", type=int, default=1500)
    p.add_argument("--c-min", type=float, default=0.7)
    p.add_argument("--pos-max", type=float, default=1.0)
    p.add_argument("--neg-lo", type=float, default=15.0)
    p.add_argument("--neg-hi", type=float, default=25.0)
    p.add_argument("--n-pos", type=int, default=2)
    p.add_argument("--n-neg", type=int, default=4)
    a = p.parse_args()
    OUT = ROOT / a.out
    {"pairs": cmd_pairs, "describe": cmd_describe, "route": cmd_route, "route_latent": cmd_route_latent,
     "judge": cmd_judge, "score": cmd_score}[a.cmd](a)

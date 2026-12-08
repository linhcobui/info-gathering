"""G1 for P_states (docs/ABLATIONS.md section 12): can Qwen3.5-9B discover a set of hidden states and write a causal
belief over them?

Same three stages as P_txt (scripts/event_memory_g1.py, docs/EVENT_MEMORY_QWEN.md), same model, engine, video
input (512 px mp4, the dataset's P_txt fps, absolute timestamps), same discovery / annotation episodes:

    pixi run -e vllm python scripts/state_memory_g1.py --dataset sg04s20 split        # copies P_txt's episodes.json
    pixi run -e vllm python scripts/state_memory_g1.py --dataset sg04s20 discover     # whole episodes -> hidden variables
    pixi run -e vllm python scripts/state_memory_g1.py --dataset sg04s20 consolidate  # -> one mutually exclusive,
                                                                                      #    exhaustive state set
    (user checks states.json)
    pixi run -e vllm python scripts/state_memory_g1.py --dataset sg04s20 annotate     # causal clips -> belief updates
    pixi run -e vllm python scripts/state_memory_g1.py --dataset sg04s20 export       # per-frame beliefs (npz)

Generality rules (docs/EVENT_MEMORY.md section 1b) hold: no prompt names the task, the objects, the agent or what is
scored; pixels only; the state set is never edited by hand. Privileged data is not read here (scoring is separate,
against the ideal-observer belief, docs/ABLATIONS.md section 12).

Outputs: outputs/state_memory/g1_<dataset>/ (episodes.json, discover/ep*.json, consolidate.json, states.json,
annotate/ep*.json, beliefs_annotate.npz).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_memory_g1 as em  # noqa: E402  (Engine, video input, JSON parsing; set_dataset sets its globals)

ROOT = em.ROOT
OUT = None
MAX_STATES = 512            # = memory_dim of MemoryAdaLNWM; the belief logits fill the first |S| entries

DISCOVER_PROMPT = (
    "Examine this observation sequence. First describe the environment: what is in the scene, what changes, and what "
    "causes the changes. Then identify the hidden state of the environment: the properties that matter for "
    "predicting future observations under subsequent actions but cannot be read from every single frame, because "
    "they are out of sight at some times or are never seen directly and can only be inferred from what happens.\n\n"
    "For each hidden property, give a name, a description, the values it can take (divide a continuous property "
    "into a few ranges), how its value can be observed or inferred, and what can change it. Then list, in time "
    "order, every moment in this sequence at which information about a hidden property became available, with the "
    "time in seconds and the value it indicated. Describe what was observed, rather than what an agent intended or "
    "attempted. Do not introduce distinctions based on episode identity or absolute time. Finally, identify "
    "information that matters for predicting future observations but that these properties cannot represent "
    "reliably.\n\n"
    "Return only JSON in this form:\n"
    '{"environment": "...", "hidden_properties": [{"name": "...", "description": "...", "values": ["..."], '
    '"how_observed": "...", "what_changes_it": "..."}], '
    '"observations": [{"property": "...", "value": "...", "time_s": 0.0}], "unrepresentable": ["..."]}')

CONSOLIDATE_PROMPT = (
    "Below are {k} descriptions of the hidden state of an environment. Each was written independently from a "
    "different observation sequence recorded in the same environment. Merge them into one set of hidden states for "
    "this environment.\n\n"
    "First merge hidden properties and values that are synonymous. Then list the hidden states. Each state is one "
    "complete assignment of a value to every hidden property. The states must be mutually exclusive (no two of them "
    "can hold at the same moment) and exhaustive (at every moment of every sequence in this environment, exactly one "
    "of them holds). Keep distinctions between states when they could imply different future observations; merge "
    "states that cannot be told apart by any future observation. Divide continuous properties into a few ranges. Do "
    "not introduce distinctions based on episode identity or absolute time. Use at most {max_states} states. For "
    "each state give a short name, the value of every property, and how the state can be observed or inferred. "
    "Finally, list information that matters for predicting future observations but that the states cannot "
    "represent.\n\n"
    "Return only JSON in this form:\n"
    '{{"environment": "...", "properties": [{{"name": "...", "description": "...", "values": ["..."]}}], '
    '"states": [{{"name": "...", "values": {{"<property name>": "<value>"}}, "how_observed": "..."}}], '
    '"unrepresentable": ["..."]}}\n\n'
    "{descriptions}")

ANNOTATE_PROMPT = (      # {n} = number of states, {example} = a belief vector of that length
    "Using the fixed set of hidden states, update the belief: the probability of each state given all observations "
    "of this sequence so far: the earlier ones, summarised by the belief recorded so far, and the new ones. A belief "
    "is a vector of {n} probabilities, one per state in the order S1 to S{n}, summing to 1. Give equal probability "
    "to states that the observations so far cannot tell apart, and probability zero only to states that the "
    "observations rule out. Report the belief vector each time it changes during the new observations, at the "
    "earliest time the change can be identified, with the observation interval that supports it and a note saying "
    "what was observed. Return an empty list if the belief does not change.\n\n"
    "Return only JSON in this form (times in seconds from the start of the sequence):\n"
    '{{"updates": [{{"time_s": 0.0, "evidence": [0.0, 0.0], "belief": {example}, "note": "..."}}]}}')


def set_dataset(name):
    global OUT
    em.set_dataset(name)
    OUT = ROOT / "outputs/state_memory" / Path(em.DATASETS[name][0]).name


# ---------------------------------------------------------------------------------------------------- states
def state_ids(states):
    """Mechanical ids S1.. in the order Qwen listed the states (index 0 of the belief vector = S1)."""
    return [f"S{i + 1}" for i in range(len(states["states"]))]


def check_states(states):
    """Mechanical checks of the consolidated set (no edits): every state assigns a listed value to every property,
    no two states share an assignment, |S| <= MAX_STATES. Returns a list of problems (empty = ok)."""
    probs, props = [], {p["name"]: [str(v) for v in p.get("values", [])] for p in states.get("properties", [])}
    seen = {}
    for i, s in enumerate(states.get("states", [])):
        vals = {k: str(v) for k, v in (s.get("values") or {}).items()}
        for k in props:
            if k not in vals:
                probs.append(f"S{i + 1} ({s.get('name')}): no value for {k!r}")
            elif vals[k] not in props[k]:
                probs.append(f"S{i + 1} ({s.get('name')}): {k}={vals[k]!r} not a listed value")
        for k in vals:
            if k not in props:
                probs.append(f"S{i + 1} ({s.get('name')}): unknown property {k!r}")
        key = tuple(sorted(vals.items()))
        if key in seen:
            probs.append(f"S{i + 1} ({s.get('name')}) has the same assignment as S{seen[key] + 1} (not exclusive)")
        seen.setdefault(key, i)
    n = len(states.get("states", []))
    if not 2 <= n <= MAX_STATES:
        probs.append(f"{n} states (need 2..{MAX_STATES})")
    return probs


def states_text(states):
    lines = [f"- {sid}: {s.get('name', '')} ({'; '.join(f'{k} = {v}' for k, v in (s.get('values') or {}).items())})."
             f" Observed or inferred: {s.get('how_observed', '')}"
             for sid, s in zip(state_ids(states), states["states"])]
    return ("Hidden states (fixed; exactly one of them holds at any moment):\n" + "\n".join(lines))


def fmt_belief(b):
    return "[" + ", ".join(f"{p:.2f}" for p in b) + "]"


def annotate_prompt(n):
    example = fmt_belief([0.0] * n) if n <= 8 else "[" + ", ".join(f"p_S{i}" for i in (1, 2)) + f", ..., p_S{n}]"
    return ANNOTATE_PROMPT.format(n=n, example=example)


def history_text(updates, ids):
    """Everything annotated so far in this sequence, carried into every later clip (never restarted): the belief
    vector over time, starting from the uniform vector at 0.0 s, each update with its supporting interval and Qwen's
    own note; the last line is the current belief, the prior for the new observations."""
    n = len(ids)
    lines = [f"t = 0.0 s: {fmt_belief([1.0 / n] * n)} (no observations yet, every state equally likely)"]
    for u in updates:
        ev = u.get("evidence")
        ev = f"evidence {float(ev[0]):.1f} to {float(ev[1]):.1f} s" if (
            isinstance(ev, (list, tuple)) and len(ev) == 2 and all(isinstance(x, (int, float)) for x in ev)) else ""
        extra = "; ".join(x for x in (ev, f"note: {u['note']}" if u.get("note") else "") if x)
        lines.append(f"t = {u['time']:.1f} s: {fmt_belief(u['belief'])}" + (f" ({extra})" if extra else ""))
    return (f"Belief recorded so far in this sequence (vectors over S1 to S{n}; the last one is the current "
            "belief):\n" + "\n".join(lines))


def parse_belief(v, ids):
    """Belief vector (list of len |S|) -> normalised vector, or (None, reason). A list of the wrong length, a
    non-number or an all-zero vector is invalid (the previous belief is kept); negative entries become 0. A dict
    {state id: p} is still accepted (missing ids = 0)."""
    n = len(ids)
    if isinstance(v, dict):
        pos = {sid: i for i, sid in enumerate(ids)}
        if any(str(k).strip() not in pos for k in v):
            return None, "unknown state id"
        b = np.zeros(n)
        for k, x in v.items():
            b[pos[str(k).strip()]] = x if isinstance(x, (int, float)) else np.nan
        why = "dict"
    elif isinstance(v, list):
        if len(v) != n:
            return None, f"length {len(v)} != {n}"
        b, why = np.array([x if isinstance(x, (int, float)) and not isinstance(x, bool) else np.nan for x in v],
                          float), ""
    else:
        return None, "belief is not a list"
    if not np.all(np.isfinite(b)):
        return None, "non-number entry"
    b = np.clip(b, 0, None)
    if b.sum() <= 0:
        return None, "no positive probability"
    return b / b.sum(), why


# ------------------------------------------------------------------------------------------------- commands
def cmd_split(a):
    src = em.OUT / "episodes.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        sys.exit(f"{src} missing: run event_memory_g1.py --dataset ... split first (P_txt's split is reused)")
    shutil.copy(src, OUT / "episodes.json")
    print(f"episodes.json copied from {src}")


def cmd_discover(a):
    eps = json.loads((OUT / "episodes.json").read_text())["discover"][:a.n]
    d = OUT / "discover"
    d.mkdir(parents=True, exist_ok=True)
    eps = [e for e in eps if not (d / f"ep{e:05d}.json").exists()]
    if not eps:
        return
    part_frames = int(a.part_s * em.FPS)
    eng = em.Engine(max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                    video_pixels=(part_frames + 2) * 512 * 512, max_videos=a.max_parts, gpu_mem=a.gpu_mem)
    t0 = time.time()
    for c in range(0, len(eps), a.chunk):
        chunk, contents, nfr = eps[c:c + a.chunk], [], []
        for e in chunk:
            video = em.load_video(e)
            n = len(video)
            dur = n / em.SRC_FPS
            parts, k = [{"type": "text", "text": f"The observation sequence lasts {dur:.1f} s and is shown in "
                                                 f"consecutive parts."}], 0
            for s0 in np.arange(0, dur, a.part_s):
                s1 = min(dur, s0 + a.part_s)
                f, m, _ = em.episode_frames(e, s0, s1, frames=video)
                parts += [{"type": "text", "text": f"Part {k + 1}: seconds {s0:.1f} to {s1:.1f}."},
                          {"type": "video", "video": (f, m)}]
                k += 1
            if k > a.max_parts:
                raise ValueError(f"episode {e} needs {k} parts > --max-parts {a.max_parts}")
            contents.append(parts + [{"type": "text", "text": DISCOVER_PROMPT}])
            nfr.append((n, k))
        res = eng.chat(contents, a.think_budget, a.answer_tokens)
        for e, (n, k), r in zip(chunk, nfr, res):
            r.update(episode=e, episode_frames=n, parts=k, part_s=a.part_s, fps=em.FPS, prompt=DISCOVER_PROMPT,
                     parsed=em.parse_json(r["answer"], key="hidden_properties"))
            (d / f"ep{e:05d}.json").write_text(json.dumps(r, indent=1))
            ok = isinstance(r["parsed"], dict)
            print(f"ep {e}: {r['prompt_tokens']} prompt tokens, {r['new_tokens']} new, cut={r['thinking_cut']}, "
                  f"json={'ok' if ok else 'FAILED'}, properties="
                  f"{[p.get('name') for p in r['parsed'].get('hidden_properties', [])] if ok else None}", flush=True)
        print(f"  {c + len(chunk)}/{len(eps)} episodes, {time.time() - t0:.0f} s", flush=True)


def cmd_consolidate(a):
    files = sorted((OUT / "discover").glob("ep*.json"))
    descs = []
    for f in files:
        p = em.parse_json(json.loads(f.read_text())["answer"], key="hidden_properties")
        if isinstance(p, dict):     # occurrences dropped, as for P_txt
            descs.append(dict(environment=p.get("environment", ""), hidden_properties=p.get("hidden_properties", []),
                              unrepresentable=p.get("unrepresentable", [])))
    text = "\n\n".join(f"Description {i + 1}:\n{json.dumps(v)}" for i, v in enumerate(descs))
    prompt = CONSOLIDATE_PROMPT.format(k=len(descs), max_states=MAX_STATES, descriptions=text)
    eng = em.Engine(max_model_len=a.max_model_len, max_num_seqs=1, video_pixels=25165824, gpu_mem=a.gpu_mem)
    r = eng.chat([[{"type": "text", "text": prompt}]], a.think_budget, a.answer_tokens)[0]
    r.update(n_descriptions=len(descs), n_files=len(files), prompt=prompt,
             parsed=em.parse_json(r["answer"], key="states"))
    (OUT / "consolidate.json").write_text(json.dumps(r, indent=1))
    if not isinstance(r["parsed"], dict):
        sys.exit("consolidation answer has no JSON; see consolidate.json")
    probs = check_states(r["parsed"])
    (OUT / "states.json").write_text(json.dumps(r["parsed"], indent=1))
    (OUT / "states_check.json").write_text(json.dumps(dict(ids=state_ids(r["parsed"]), problems=probs), indent=1))
    print(f"{len(descs)} descriptions merged: {r['prompt_tokens']} prompt tokens, {r['new_tokens']} new, "
          f"cut={r['thinking_cut']}")
    print(states_text(r["parsed"]))
    print("PROBLEMS:\n  " + "\n  ".join(probs) if probs else "mechanical checks ok")


def cmd_annotate(a):
    states = json.loads((OUT / "states.json").read_text())
    ids = state_ids(states)
    if a.range:
        lo, hi = map(int, a.range.split("-"))
        eps, d = list(range(lo, hi + 1)), OUT / "annotate"
    else:
        eps, d = json.loads((OUT / "episodes.json").read_text())["annotate"][:a.n], OUT / "annotate"
    d.mkdir(parents=True, exist_ok=True)
    eps = [e for e in eps if not (d / f"ep{e:05d}.json").exists()]
    if not eps:
        return
    print(f"{len(eps)} episodes to annotate, {len(ids)} states, chunks of {a.chunk}", flush=True)
    eng = em.Engine(max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                    video_pixels=(int(a.clip_s * em.FPS) + 2) * 512 * 512, max_videos=1, gpu_mem=a.gpu_mem)
    head, uniform = states_text(states), np.full(len(ids), 1.0 / len(ids))
    T0, n_calls = time.time(), 0
    for c0 in range(0, len(eps), a.chunk):
        chunk, st = eps[c0:c0 + a.chunk], {}
        for e in chunk:
            dur = em.episode_len(e) / em.SRC_FPS
            st[e] = dict(episode=e, duration=dur, clip_s=a.clip_s, fps=em.FPS, state_ids=ids, calls=[],
                         updates=[], belief=uniform.tolist(), belief_time=None,
                         clips=[(float(s0), float(min(dur, s0 + a.clip_s))) for s0 in np.arange(0, dur, a.clip_s)
                                if min(dur, s0 + a.clip_s) - s0 >= 0.5])
        t0, k = time.time(), 0
        while True:
            live = [e for e in chunk if len(st[e]["calls"]) < len(st[e]["clips"])]
            if not live:
                break
            contents, ranges = [], []
            for e in live:
                s0, s1 = st[e]["clips"][len(st[e]["calls"])]
                f, m, _ = em.episode_frames(e, s0, s1)
                contents.append([{"type": "text", "text": head + "\n\n" +
                                  history_text(st[e]["updates"], ids) +
                                  f"\n\nNew observations, seconds {s0:.1f} to {s1:.1f} of the sequence:"},
                                 {"type": "video", "video": (f, m)}, {"type": "text", "text": annotate_prompt(len(ids))}])
                ranges.append((s0, s1))
            res = eng.chat(contents, a.think_budget, a.answer_tokens)
            for e, (s0, s1), r in zip(live, ranges, res):
                parsed = em.parse_json(r["answer"], key="updates")
                ups = parsed.get("updates", []) if isinstance(parsed, dict) else []
                kept = []
                for u in ups if isinstance(ups, list) else []:
                    if not isinstance(u, dict):
                        continue
                    b, why = parse_belief(u.get("belief"), ids)
                    try:
                        t = float(u.get("time_s"))
                    except (TypeError, ValueError):
                        t = s1
                    u["write_time"], u["valid"], u["invalid_reason"] = min(max(t, s0), s1), b is not None, why
                    if b is not None:
                        kept.append((u["write_time"], b, u.get("evidence"), str(u.get("note") or "")[:300]))
                for t, b, ev, note in sorted(kept, key=lambda x: x[0]):   # time order; all carried to later clips
                    st[e]["updates"].append(dict(time=t, belief=b.tolist(), evidence=ev, note=note, clip=[s0, s1]))
                    st[e]["belief"], st[e]["belief_time"] = b.tolist(), t
                r.update(clip=[s0, s1], parsed=parsed, json_ok=isinstance(parsed, dict), n_valid=len(kept))
                st[e]["calls"].append(r)
            k += 1
            print(f"round {k}: {len(live)} clips, {time.time() - t0:.0f} s, "
                  f"{sum(r['thinking_cut'] for r in res)} thinking cut, "
                  f"{sum(st[e]['calls'][-1]['json_ok'] for e in live)} json ok", flush=True)
            for e in live:
                if len(st[e]["calls"]) == len(st[e]["clips"]):
                    (d / f"ep{e:05d}.json").write_text(json.dumps(st[e], indent=1))
        n_calls += sum(len(st[e]["calls"]) for e in chunk)
        print(f"chunk done: {c0 + len(chunk)}/{len(eps)} episodes, {time.time() - T0:.0f} s", flush=True)
    dt = time.time() - T0
    print(f"{len(eps)} episodes, {n_calls} clips in {dt:.0f} s ({dt / max(n_calls, 1):.1f} s per clip)")


def frame_beliefs(rec, n_frames):
    """Per-frame causal belief (n_frames x |S|): uniform before the first update; an update written at time t
    holds from frame ceil(t * 20 Hz) on (same rule as P_txt's available_at)."""
    ids = rec["state_ids"]
    B = np.full((n_frames, len(ids)), 1.0 / len(ids), np.float32)
    for u in rec["updates"]:
        B[min(n_frames, int(np.ceil(u["time"] * em.SRC_FPS - 1e-6))):] = u["belief"]
    return B


def cmd_export(a):
    files = sorted((OUT / a.dir).glob("ep*.json"))
    out = {}
    for f in files:
        rec = json.loads(f.read_text())
        out[f"ep{rec['episode']:05d}"] = frame_beliefs(rec, int(round(rec["duration"] * em.SRC_FPS)))
    np.savez_compressed(OUT / f"beliefs_{a.dir}.npz", **out)
    print(f"{len(out)} episodes -> {OUT / f'beliefs_{a.dir}.npz'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(em.DATASETS), default="sg04s20")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    s = sub.add_parser("discover")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--chunk", type=int, default=10)
    s.add_argument("--max-model-len", type=int, default=112000)
    s.add_argument("--max-num-seqs", type=int, default=10)
    s.add_argument("--part-s", type=float, default=16.0, help="seconds per video part (P_txt used 4 for sg04s20)")
    s.add_argument("--max-parts", type=int, default=6)
    s.add_argument("--gpu-mem", type=float, default=0.95)
    s.add_argument("--think-budget", type=int, default=8000)
    s.add_argument("--answer-tokens", type=int, default=4000)
    s = sub.add_parser("consolidate")
    s.add_argument("--max-model-len", type=int, default=120000)
    s.add_argument("--think-budget", type=int, default=12000)
    s.add_argument("--answer-tokens", type=int, default=8000)
    s.add_argument("--gpu-mem", type=float, default=0.92)
    s = sub.add_parser("annotate")
    s.add_argument("--n", type=int, default=50, help="the first n episodes of the 'annotate' split")
    s.add_argument("--range", help="A-B: annotate training episodes A..B inclusive (overrides the split)")
    s.add_argument("--chunk", type=int, default=100)
    s.add_argument("--clip-s", type=float, default=4.0)
    s.add_argument("--max-model-len", type=int, default=24000)
    s.add_argument("--max-num-seqs", type=int, default=50)
    s.add_argument("--think-budget", type=int, default=2000)
    s.add_argument("--answer-tokens", type=int, default=3000)
    s.add_argument("--gpu-mem", type=float, default=0.95)
    s = sub.add_parser("export")
    s.add_argument("--dir", default="annotate")
    a = p.parse_args()
    set_dataset(a.dataset)
    dict(split=cmd_split, discover=cmd_discover, consolidate=cmd_consolidate, annotate=cmd_annotate,
         export=cmd_export)[a.cmd](a)


if __name__ == "__main__":
    main()

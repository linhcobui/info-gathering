"""G1 of docs/EVENT_MEMORY.md (P_txt): can Qwen3.5-9B discover an event vocabulary and annotate events causally?

    pixi run -e vllm python scripts/event_memory_g1.py split
    pixi run -e vllm python scripts/event_memory_g1.py discover        # 50 whole training episodes
    pixi run -e vllm python scripts/event_memory_g1.py consolidate     # merge into one schema + mechanical ids
    (user checks the schema's format)
    pixi run -e vllm python scripts/event_memory_g1.py annotate        # 50 other training episodes, causal 4 s clips
    pixi run -e vllm python scripts/event_memory_g1.py score           # vs the privileged event log (scoring only)

Generality rules (docs/EVENT_MEMORY.md section 1b): the prompts never name the task, objects, agent, colours,
containers or what will be scored; the VLM gets pixels only (512 px mp4 frames at 8 fps); the vocabulary is never
edited by hand; discovery episodes are drawn uniformly at random from training. Privileged data (episodes.jsonl
events, colours) is read only by `score`.

Outputs: outputs/event_memory/g1_v3red/ (default --dataset v3red; the first four-colour run is in g1/,
--dataset v3) (episodes.json, discover/ep*.json, schema.json, schema_ids.json, annotate/,
score.json).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # name -> (output dir, 512 px videos, store with the privileged log[, n_train, n_episodes])
    "v3": ("outputs/event_memory/g1", "data/drawercube_v3_train_512px", "data/drawercube_v3_train.zarr"),
    "v3red": ("outputs/event_memory/g1_v3red", "data/drawercube_v3red_train_512px", "data/drawercube_v3red_train.zarr"),
    # shell game, 0-4 swaps with 8 of 81 four-swap sequences (configs/shellgame/train04s.yaml); every episode is
    # training (the eval store is data/shellgame_eval_v2.zarr); mp4s by scripts/shellgame_render_mp4.py
    "sg04s": ("outputs/event_memory/g1_sg04s", "data/shellgame_train04s_512px", "data/shellgame_train04s.zarr", 7200, 7200),
    # same store and prompts, every frame (20 fps) instead of 8 fps: at 8 fps a 6-frame swap is ~2 sampled frames and
    # Qwen logged ~1 shuffle per episode whatever the swap count (user, 2026-11-13: "maybe increase fps? try again")
    # CoM bar, v4 store (docs/OGBAR.md "v4 store"): 5,000 play episodes, train 0-4499; same prompts, 8 fps
    "ogv4": ("outputs/event_memory/g1_ogv4", "data/ogbar_v4_train_512px", "data/ogbar_v4_train.zarr"),
    "sg04s20": ("outputs/event_memory/g1_sg04s_20fps", "data/shellgame_train04s_512px", "data/shellgame_train04s.zarr",
                7200, 7200, 20.0),
}
OUT = VIDEO = STORE = None


def set_dataset(name):
    global OUT, VIDEO, STORE, N_TRAIN, N_EPISODES, FPS
    out, vid, store, *n = DATASETS[name]
    OUT, VIDEO, STORE = ROOT / out, ROOT / vid / "ep{:05d}.mp4", ROOT / store
    if n:
        N_TRAIN, N_EPISODES = n[:2]
    FPS = n[2] if len(n) > 2 else 8.0
MODEL = "Qwen/Qwen3.5-9B"
SRC_FPS = 20.0
FPS = 8.0
FORCE_END = "\n\nI have thought about this enough; time to write the answer.\n</think>\n\n"
N_TRAIN = 4500
N_EPISODES = 5000

DISCOVER_PROMPT = (
    "Examine this observation sequence. Propose a reusable vocabulary of observable events that records information "
    "useful for predicting future observations under subsequent actions. Include events that reveal previously "
    "unavailable information or change the scene, and information that may matter for predicting later "
    "observations.\n\n"
    "Describe what was observed, rather than what an agent intended or attempted. Preserve distinctions between "
    "events when they could imply different future observations. Merge synonymous descriptions. Do not introduce "
    "distinctions based on episode identity or absolute time.\n\n"
    "For each event type, give a name, a definition, observable recognition criteria, and its arguments. For each "
    "argument, list the values it took in this sequence. Then list, in time order, every occurrence of these events "
    "in this sequence with its time in seconds. Finally, identify information that the proposed vocabulary cannot "
    "represent reliably.\n\n"
    "Return only JSON in this form:\n"
    '{"event_types": [{"name": "...", "definition": "...", "recognition_criteria": "...", '
    '"arguments": [{"name": "...", "description": "...", "values": ["..."]}]}], '
    '"occurrences": [{"type": "...", "arguments": {"<argument name>": "<value>"}, "time_s": 0.0}], '
    '"unrepresentable": ["..."]}')

CONSOLIDATE_PROMPT = (
    "Below are {k} event vocabularies. Each was proposed independently from a different observation sequence "
    "recorded in the same environment. Merge them into one reusable vocabulary.\n\n"
    "Merge event types, arguments and argument values that are synonymous. Keep distinctions between events when "
    "they could imply different future observations. Do not introduce distinctions based on episode identity or "
    "absolute time. Every argument must be categorical: list every value it can take, merging synonymous values. "
    "Keep each event type's definition and observable recognition criteria. Finally, list information that the "
    "merged vocabulary cannot represent reliably.\n\n"
    "Return only JSON in this form:\n"
    '{{"event_types": [{{"name": "...", "definition": "...", "recognition_criteria": "...", '
    '"arguments": [{{"name": "...", "description": "...", "values": ["..."]}}]}}], "unrepresentable": ["..."]}}\n\n'
    "{vocabularies}")


# ---------------------------------------------------------------------------------------------------------- utils
def load_video(ep):
    import imageio.v3 as iio
    return list(iio.imiter(str(VIDEO).format(ep), plugin="pyav"))


def episode_frames(ep, t0=0.0, t1=None, fps=None, frames=None):
    """Frames of episode `ep` between t0 and t1 seconds (whole episode if t1 is None), sampled at `fps`, plus the
    metadata Qwen's processor needs for timestamps. Qwen3-VL writes each frame pair's time as text (frame index /
    fps), so the indices are given from the START OF THE EPISODE: the model reads the same absolute seconds that the
    prompt text uses. (Before 2026-11-12 they were relative to the clip, so every clip's timestamps began at 0 while
    the text said "seconds 12.0 to 16.0"; 38% of annotated events then came back in clip time. The v3 and v3red
    discovery runs used those relative indices; discovery times are not used.)"""
    stride = SRC_FPS / (FPS if fps is None else fps)
    frames = load_video(ep) if frames is None else frames
    n = len(frames)
    a = int(round(t0 * SRC_FPS))
    b = n if t1 is None else min(n, int(round(t1 * SRC_FPS)))
    idx = np.unique(np.round(np.arange(a, b, stride)).astype(int))
    idx = idx[idx < b]
    idx = idx[: len(idx) // 2 * 2]                                    # Qwen pairs frames in time
    clip = np.stack([frames[i] for i in idx])
    meta = dict(fps=SRC_FPS, total_num_frames=b, frames_indices=idx.tolist(), duration=b / SRC_FPS,
                do_sample_frames=False, video_backend="pyav")
    return clip, meta, n


def repair_brackets(t):
    """Fix mismatched closing brackets (e.g. '...]}]' for '...]}}') by rewriting each closer to match the open one;
    append missing closers at the end. Strings are respected."""
    out, stack, in_str, esc = [], [], False, False
    pair = {"{": "}", "[": "]"}
    for c in t:
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in pair:
            stack.append(pair[c])
        elif c in "]}":
            if not stack:
                continue
            c = stack.pop()
        out.append(c)
    return "".join(out) + "".join(reversed(stack))


def parse_json(text, key=None):
    """The first JSON object in `text` (code fences allowed) that has `key` (if given); mismatched closing brackets
    are repaired. None if there is none."""
    text = re.sub(r"```(?:json)?", "", text)
    for start in [i for i, c in enumerate(text) if c == "{"]:
        for cand in (text[start:], repair_brackets(text[start:])):
            try:
                obj, _ = json.JSONDecoder().raw_decode(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and (key is None or key in obj):
                return obj
        if key is None:
            break
    return None


def split_thinking(text):
    text = text.split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()
    if "</think>" in text:
        think, ans = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), ans.strip()
    return "", text


class Engine:
    """vLLM Qwen3.5-9B (FP8 + MTP, as scripts/vlm_annotate_vllm.py) with a per-request thinking budget."""

    def __init__(self, max_model_len, max_num_seqs, video_pixels, max_videos=1, gpu_mem=0.92, seed=0, eager=False):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        from transformers import AutoProcessor
        from vllm import LLM
        t0 = time.time()
        # Qwen's video processor caps the TOTAL pixels of a video (default 25.2 M, i.e. ~256 px for a whole episode
        # at 8 fps); raise the cap so every frame keeps the full 512 px.
        size = {"longest_edge": int(video_pixels), "shortest_edge": 4096}
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.processor.video_processor.size = size
        self.llm = LLM(model=MODEL, dtype="bfloat16", quantization="fp8", seed=seed, max_model_len=max_model_len,
                       max_num_seqs=max_num_seqs, gpu_memory_utilization=gpu_mem, enable_prefix_caching=True,
                       speculative_config={"method": "mtp", "num_speculative_tokens": 2},
                       limit_mm_per_prompt={"image": 0, "video": max_videos}, enforce_eager=eager,
                       mm_processor_kwargs={"do_sample_frames": False, "size": size})
        tok = self.llm.get_tokenizer()
        self.stop = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id})
        self.seed = seed
        print(f"vLLM ready in {time.time() - t0:.0f} s", flush=True)

    def chat(self, contents, think_budget, answer_tokens):
        """contents[i]: list of message parts; parts are {'type': 'text', 'text': ...} or
        {'type': 'video', 'video': (frames, meta)}. One user turn each, thinking on with a budget.
        Returns list of dict(thinking, answer, new_tokens, thinking_cut, prompt_tokens)."""
        from vllm import SamplingParams
        texts, mm = [], []
        for parts in contents:
            msg = [{"role": "user", "content": [{"type": p["type"]} if p["type"] == "video" else p for p in parts]}]
            texts.append(self.processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                                            enable_thinking=True))
            vids = [p["video"] for p in parts if p["type"] == "video"]
            mm.append({"video": vids} if vids else None)

        def gen(prompts, budgets, mms, offset=0):
            reqs = [{"prompt": p} if m is None else {"prompt": p, "multi_modal_data": m} for p, m in zip(prompts, mms)]
            sps = [SamplingParams(max_tokens=b, stop_token_ids=self.stop, skip_special_tokens=False,
                                  seed=self.seed * 100003 + offset + i, temperature=1.0, top_p=0.95, top_k=20)
                   for i, b in enumerate(budgets)]
            outs = self.llm.generate(reqs, sps, use_tqdm=False)
            return ([o.outputs[0].text for o in outs], [o.outputs[0].finish_reason == "stop" for o in outs],
                    [len(o.outputs[0].token_ids) for o in outs], [len(o.prompt_token_ids) for o in outs])

        out, done, ntok, nprompt = gen(texts, [think_budget] * len(texts), mm)
        cut = [False] * len(texts)
        todo = [i for i in range(len(texts)) if not done[i]]
        if todo:
            cont, budgets = [], []
            for i in todo:
                if "</think>" not in out[i]:
                    cut[i] = True
                    out[i] += FORCE_END
                    budgets.append(answer_tokens)
                else:
                    budgets.append(max(answer_tokens - len(out[i].split("</think>", 1)[1]) // 3, 200))
                cont.append(texts[i] + out[i])
            more, _, n2, _ = gen(cont, budgets, [mm[i] for i in todo], offset=50000)
            for j, i in enumerate(todo):
                out[i] += more[j]
                ntok[i] += n2[j]
        res = []
        for i in range(len(texts)):
            think, ans = split_thinking(out[i])
            res.append(dict(thinking=think, answer=ans, new_tokens=ntok[i], thinking_cut=cut[i],
                            prompt_tokens=nprompt[i]))
        return res


# ------------------------------------------------------------------------------------------------------ commands
def cmd_split(a):
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(N_TRAIN)
    eps = dict(seed=a.seed, discover=sorted(int(e) for e in perm[:a.n_discover]),
               annotate=sorted(int(e) for e in perm[a.n_discover:a.n_discover + a.n_annotate]),
               note="uniform random draws from training episodes 0-4499 (seeded); no privileged stratification")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "episodes.json").write_text(json.dumps(eps, indent=1))
    print(json.dumps(eps))


def cmd_split_eval(a):
    """Add 50 (seeded, uniform) evaluation episodes from 4500-4999 to episodes.json, for the student test run."""
    eps = json.loads((OUT / "episodes.json").read_text())
    if "eval" in eps:
        print("eval split exists:", eps["eval"])
        return
    rng = np.random.default_rng(a.seed)
    eps["eval"] = sorted(int(e) for e in N_TRAIN + rng.permutation(N_EPISODES - N_TRAIN)[:a.n])
    eps["eval_note"] = f"uniform random draws from evaluation episodes {N_TRAIN}-{N_EPISODES - 1} (seed {a.seed})"
    (OUT / "episodes.json").write_text(json.dumps(eps, indent=1))
    print(eps["eval"])


def cmd_discover(a):
    eps = json.loads((OUT / "episodes.json").read_text())["discover"]
    d = OUT / "discover"
    d.mkdir(parents=True, exist_ok=True)
    eps = [e for e in eps if not (d / f"ep{e:05d}.json").exists()]
    if not eps:
        return
    # vLLM sizes the vision encoder's memory for the largest single video, so an episode is given as consecutive
    # parts of <= --part-s seconds in one prompt (same frames, same 512 px), each labelled with its time range.
    part_frames = int(a.part_s * FPS)
    eng = Engine(max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                 video_pixels=(part_frames + 2) * 512 * 512, max_videos=a.max_parts, gpu_mem=a.gpu_mem)
    t0 = time.time()
    for c in range(0, len(eps), a.chunk):
        chunk = eps[c:c + a.chunk]
        contents, nfr = [], []
        for e in chunk:
            video = load_video(e)
            n = len(video)
            dur = n / SRC_FPS
            parts, k = [{"type": "text", "text": f"The observation sequence lasts {dur:.1f} s and is shown in "
                                                 f"consecutive parts."}], 0
            for s0 in np.arange(0, dur, a.part_s):
                s1 = min(dur, s0 + a.part_s)
                f, m, _ = episode_frames(e, s0, s1, frames=video)
                parts += [{"type": "text", "text": f"Part {k + 1}: seconds {s0:.1f} to {s1:.1f}."},
                          {"type": "video", "video": (f, m)}]
                k += 1
            if k > a.max_parts:
                raise ValueError(f"episode {e} needs {k} parts > --max-parts {a.max_parts}")
            contents.append(parts + [{"type": "text", "text": DISCOVER_PROMPT}])
            nfr.append((n, k))
        res = eng.chat(contents, a.think_budget, a.answer_tokens)
        for e, (n, k), r in zip(chunk, nfr, res):
            r.update(episode=e, episode_frames=n, parts=k, part_s=a.part_s, fps=FPS, prompt=DISCOVER_PROMPT,
                     parsed=parse_json(r["answer"], key="event_types"))
            (d / f"ep{e:05d}.json").write_text(json.dumps(r, indent=1))
            ok = r["parsed"] is not None
            print(f"ep {e}: {r['prompt_tokens']} prompt tokens, {r['new_tokens']} new, cut={r['thinking_cut']}, "
                  f"json={'ok' if ok else 'FAILED'}, types="
                  f"{[t.get('name') for t in r['parsed'].get('event_types', [])] if ok else None}", flush=True)
        print(f"  {c + len(chunk)}/{len(eps)} episodes, {time.time() - t0:.0f} s", flush=True)


def assign_ids(schema):
    """Mechanical ids: event types 1.. in the order given (0 = padding); every distinct argument name is one field
    shared across types, its values numbered 1.. in first-seen order (0 = argument absent)."""
    types = [t["name"] for t in schema["event_types"]]
    fields = {}
    for t in schema["event_types"]:
        for arg in t.get("arguments", []):
            vals = fields.setdefault(arg["name"], [])
            for v in arg.get("values", []):
                v = str(v)
                if v not in vals:
                    vals.append(v)
    return dict(types={n: i + 1 for i, n in enumerate(types)},
                fields={f: {v: i + 1 for i, v in enumerate(vals)} for f, vals in fields.items()},
                type_args={t["name"]: [arg["name"] for arg in t.get("arguments", [])] for t in schema["event_types"]})


def cmd_consolidate(a):
    files = sorted((OUT / "discover").glob("ep*.json"))
    vocabs = []
    for f in files:
        p = parse_json(json.loads(f.read_text())["answer"], key="event_types")
        if p:
            vocabs.append(dict(event_types=p.get("event_types", []), unrepresentable=p.get("unrepresentable", [])))
    text = "\n\n".join(f"Vocabulary {i + 1}:\n{json.dumps(v)}" for i, v in enumerate(vocabs))
    prompt = CONSOLIDATE_PROMPT.format(k=len(vocabs), vocabularies=text)
    eng = Engine(max_model_len=a.max_model_len, max_num_seqs=1, video_pixels=25165824)
    r = eng.chat([[{"type": "text", "text": prompt}]], a.think_budget, a.answer_tokens)[0]
    r.update(n_vocabularies=len(vocabs), n_files=len(files), prompt=prompt,
             parsed=parse_json(r["answer"], key="event_types"))
    (OUT / "consolidate.json").write_text(json.dumps(r, indent=1))
    if r["parsed"] is None:
        sys.exit("consolidation answer has no JSON; see consolidate.json")
    (OUT / "schema.json").write_text(json.dumps(r["parsed"], indent=1))
    ids = assign_ids(r["parsed"])
    (OUT / "schema_ids.json").write_text(json.dumps(ids, indent=1))
    print(f"{len(vocabs)} vocabularies merged: {r['prompt_tokens']} prompt tokens, {r['new_tokens']} new, "
          f"cut={r['thinking_cut']}")
    print(json.dumps(r["parsed"], indent=1))
    print(json.dumps(ids, indent=1))


ANNOTATE_PROMPT = (
    "Using the fixed vocabulary, identify newly observable event occurrences supported by the observations available "
    "so far. Events already recorded must not be reported again; a new occurrence of the same type is a new event. "
    "Return the event type, arguments, supporting observation interval, and earliest time at which the event can be "
    "identified. Return no event when no new occurrence is supported. Do not infer successful outcomes from "
    "attempted actions alone. Report uncertainty or an unrepresentable event explicitly rather than inventing a "
    "code.\n\n"
    "Return only JSON in this form (times in seconds from the start of the sequence; an empty list if there is no "
    "new event):\n"
    '{"events": [{"type": "<event type name, or null if unrepresentable>", "arguments": {"<argument name>": '
    '"<value>"}, "status": "supported | uncertain | unrepresentable", "evidence": [0.0, 0.0], "available_at": 0.0, '
    '"note": "..."}]}')


def schema_text(schema):
    lines = []
    for t in schema["event_types"]:
        args = "; ".join(f"{a['name']} ({a.get('description', '')}): one of {a.get('values', [])}"
                         for a in t.get("arguments", []))
        lines.append(f"- {t['name']}: {t.get('definition', '')} Recognition: {t.get('recognition_criteria', '')}"
                     f"{' Arguments: ' + args if args else ' No arguments.'}")
    return "Event vocabulary (fixed):\n" + "\n".join(lines)


def log_text(log):
    if not log:
        return "Events recorded so far in this sequence: none."
    return "Events recorded so far in this sequence:\n" + "\n".join(
        f"{i + 1}. {e['type']} {json.dumps(e.get('arguments', {}))} at {e['available_at']:.1f} s"
        for i, e in enumerate(log))


def validate(ev, ids):
    """Is this a codable event of the frozen schema? Returns (ok, reason)."""
    t = ev.get("type")
    if t not in ids["types"]:
        return False, f"unknown type {t!r}"
    for k, v in (ev.get("arguments") or {}).items():
        if k not in ids["type_args"][t]:
            return False, f"argument {k!r} not in {t}"
        if str(v) not in ids["fields"].get(k, {}):
            return False, f"value {v!r} not in {k}"
    return True, ""


def episode_len(e):
    """Frame count of an episode's mp4 from the container metadata (falls back to decoding)."""
    import av
    with av.open(str(VIDEO).format(e)) as c:
        n = c.streams.video[0].frames
    if not n:
        import imageio.v3 as iio
        n = sum(1 for _ in iio.imiter(str(VIDEO).format(e), plugin="pyav"))
    return n


def cmd_annotate(a):
    schema = json.loads((OUT / "schema.json").read_text())
    ids = json.loads((OUT / "schema_ids.json").read_text())
    if a.range:
        lo, hi = map(int, a.range.split("-"))
        eps, d = list(range(lo, hi + 1)), OUT / "annotate"
    else:
        eps = json.loads((OUT / "episodes.json").read_text())[a.split][:a.n]
        d = OUT / ("annotate" if a.split == "annotate" else "annotate_eval")
    d.mkdir(parents=True, exist_ok=True)
    eps = [e for e in eps if not (d / f"ep{e:05d}.json").exists()]
    if not eps:
        return
    print(f"{len(eps)} episodes to annotate, chunks of {a.chunk}", flush=True)
    eng = Engine(max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                 video_pixels=(int(a.clip_s * FPS) + 2) * 512 * 512, max_videos=1, gpu_mem=a.gpu_mem)
    head = schema_text(schema)
    T0, n_calls = time.time(), 0
    for c0 in range(0, len(eps), a.chunk):          # episodes are written when finished; chunks bound the loss on a crash
        chunk = eps[c0:c0 + a.chunk]
        state = {}
        for e in chunk:
            n = episode_len(e)
            dur = n / SRC_FPS
            state[e] = dict(episode=e, duration=dur, clip_s=a.clip_s, fps=FPS, calls=[], log=[],
                            clips=[(float(s0), float(min(dur, s0 + a.clip_s))) for s0 in np.arange(0, dur, a.clip_s)
                                   if min(dur, s0 + a.clip_s) - s0 >= 0.5])
        t0, k = time.time(), 0
        while True:
            live = [e for e in chunk if len(state[e]["calls"]) < len(state[e]["clips"])]
            if not live:
                break
            contents, ranges = [], []
            for e in live:
                s0, s1 = state[e]["clips"][len(state[e]["calls"])]
                f, m, _ = episode_frames(e, s0, s1)
                contents.append([{"type": "text", "text": head + "\n\n" + log_text(state[e]["log"]) +
                                  f"\n\nNew observations, seconds {s0:.1f} to {s1:.1f} of the sequence:"},
                                 {"type": "video", "video": (f, m)}, {"type": "text", "text": ANNOTATE_PROMPT}])
                ranges.append((s0, s1))
            res = eng.chat(contents, a.think_budget, a.answer_tokens)
            for e, (s0, s1), r in zip(live, ranges, res):
                parsed = parse_json(r["answer"], key="events")
                evs = (parsed or {}).get("events", []) if isinstance(parsed, dict) else []
                for ev in evs:
                    if not isinstance(ev, dict):
                        continue
                    ok, why = validate(ev, ids)
                    try:
                        t = float(ev.get("available_at"))
                    except (TypeError, ValueError):
                        t = s1
                    ev["write_time"] = min(max(t, s0), s1)                     # clamp to the clip it came from
                    ev["codable"], ev["invalid_reason"] = ok, why
                    if ev.get("status") == "supported" and ok:
                        state[e]["log"].append(dict(type=ev["type"], arguments=ev.get("arguments") or {},
                                                    available_at=ev["write_time"], clip=[s0, s1]))
                r.update(clip=[s0, s1], parsed=parsed, json_ok=parsed is not None)
                state[e]["calls"].append(r)
            k += 1
            print(f"round {k}: {len(live)} clips, {time.time() - t0:.0f} s, "
                  f"{sum(r['thinking_cut'] for r in res)} thinking cut, {sum(r['json_ok'] for r in [c['calls'][-1] for c in [state[e] for e in live]])} json ok",
                  flush=True)
            for e in live:
                if len(state[e]["calls"]) == len(state[e]["clips"]):
                    (d / f"ep{e:05d}.json").write_text(json.dumps(state[e], indent=1))
        n_calls += sum(len(state[e]["calls"]) for e in chunk)
        print(f"chunk done: {c0 + len(chunk)}/{len(eps)} episodes, {time.time() - T0:.0f} s", flush=True)
    dt = time.time() - T0
    print(f"{len(eps)} episodes, {n_calls} clips in {dt:.0f} s ({dt / max(n_calls, 1):.1f} s per clip)")


# ------------------------------------------------------------------------------------------- scoring (privileged)
COLOURS = ["red", "yellow", "purple", "green"]


def truth_events(d):
    """Privileged event log of one episode -> list of (time_s, category, colour or None). Categories: in (cube
    loaded into the drawer), out (unloaded), open, close, move (a table cube moved or stacked)."""
    out = []
    for e in d["events"]:
        w, t = e["what"], e["step"] / SRC_FPS
        m = re.match(r"load cube (\d+)", w) or re.match(r"unload cube (\d+)", w) or \
            re.match(r"play: (?:move|stack) cube (\d+)", w)
        col = d["colors"][int(m.group(1))] if m else None
        cat = ("in" if w.startswith("load") else "out" if w.startswith("unload") else
               "move" if w.startswith("play") else "open" if w == "open" else "close")
        out.append((t, cat, col))
    return out


def map_event(ev, smap):
    """A Qwen log event -> (category, colour or None) through the hand-written scoring map (scoring only)."""
    for rule in smap.get(ev["type"], []):
        args = {k: str(v) for k, v in (ev.get("arguments") or {}).items()}
        if all(args.get(k) in vs for k, vs in rule.get("when", {}).items()):
            colour = None
            if rule.get("colour_field"):
                raw = args.get(rule["colour_field"], "").lower()
                colour = next((c for c in COLOURS if c in raw), None)
            return rule["category"], colour
    return "ignore", None


def match(truth, pred, tol):
    """One-to-one, order-preserving matching within one category: the most pairs with |time difference| <= tol, then
    the fewest colour mismatches, then the smallest total |time difference| (dynamic programme over the two
    time-sorted lists; in 1-D an optimal matching never crosses). truth/pred: lists of (time, colour).
    Returns list of (truth_idx, pred_idx). (Until 2026-11-12 this was greedy by smallest |dt|, which can leave a
    shifted run of events one pair short: e.g. 4 unloads each logged ~2.5 s early scored 3 hits + 1 miss + 1 FP.)"""
    ti = sorted(range(len(truth)), key=lambda i: truth[i][0])
    pj = sorted(range(len(pred)), key=lambda j: pred[j][0])
    n, m = len(ti), len(pj)
    best = [[(0, 0, 0.0)] * (m + 1) for _ in range(n + 1)]       # (pairs, -colour mismatches, -total |dt|)
    move = [[None] * (m + 1) for _ in range(n + 1)]
    for a in range(n + 1):
        for b in range(m + 1):
            if a == 0 and b == 0:
                continue
            cands = []
            if a:
                cands.append((best[a - 1][b], "t"))
            if b:
                cands.append((best[a][b - 1], "p"))
            if a and b:
                (tt, ct), (tp, cp) = truth[ti[a - 1]], pred[pj[b - 1]]
                if abs(tp - tt) <= tol:
                    k, c, d = best[a - 1][b - 1]
                    cands.append(((k + 1, c - (ct != cp), d - abs(tp - tt)), "m"))
            best[a][b], move[a][b] = max(cands, key=lambda x: x[0])
    pairs, a, b = [], n, m
    while a or b:
        mv = move[a][b]
        if mv == "m":
            pairs.append((ti[a - 1], pj[b - 1]))
            a, b = a - 1, b - 1
        elif mv == "t":
            a -= 1
        else:
            b -= 1
    return pairs[::-1]


def cmd_score(a):
    smap = json.loads((OUT / "score_map.json").read_text())
    L = [json.loads(l) for l in open(STORE / "episodes.jsonl")]
    files = sorted((OUT / a.dir).glob("ep*.json"))
    cats = ["in", "out", "open", "close"]                  # "move" is not scored: no clean map
    tot = {c: dict(truth=0, pred=0, matched=0, colour_ok=0, dt=[]) for c in cats}
    per_ep, contents_ok, n_calls, json_ok, uncodable, statuses = [], 0, 0, 0, 0, {}
    for f in files:
        r = json.loads(f.read_text())
        d = L[r["episode"]]
        tr = truth_events(d)
        pr = [(ev["available_at"],) + map_event(ev, smap) for ev in r["log"]]
        for call in r["calls"]:
            n_calls += 1
            json_ok += bool(call["json_ok"])
            for ev in ((call["parsed"] or {}).get("events", []) if isinstance(call["parsed"], dict) else []):
                if isinstance(ev, dict):
                    statuses[ev.get("status")] = statuses.get(ev.get("status"), 0) + 1
                    uncodable += ev.get("status") == "supported" and not ev.get("codable", False)
        for c in cats:
            T = [(t, col) for t, cat, col in tr if cat == c]
            P = [(t, col) for t, cat, col in pr if cat == c]
            pairs = match(T, P, a.tol)
            tot[c]["truth"] += len(T); tot[c]["pred"] += len(P); tot[c]["matched"] += len(pairs)
            tot[c]["colour_ok"] += sum(T[i][1] == P[j][1] for i, j in pairs)
            tot[c]["dt"] += [P[j][0] - T[i][0] for i, j in pairs]
        fo = d["marks"]["first_open"] / SRC_FPS
        inside = sorted(d["colors"][i] for i in d["plan"]["drawer"])
        bag = []
        for t, cat, col in sorted(pr):
            if t > fo:
                break
            if cat == "in":
                bag.append(col)
            elif cat == "out" and col in bag:
                bag.remove(col)
        ok = sorted(str(c) for c in bag) == inside
        contents_ok += ok
        per_ep.append(dict(episode=r["episode"], truth_contents=inside, log_contents=sorted(str(c) for c in bag),
                           contents_ok=ok, n_log=len(r["log"]), n_truth=len(tr)))
    summary = {}
    for c in cats:
        t = tot[c]
        summary[c] = dict(truth=t["truth"], pred=t["pred"], recall=t["matched"] / max(t["truth"], 1),
                          precision=t["matched"] / max(t["pred"], 1),
                          colour_acc=(t["colour_ok"] / max(t["matched"], 1)) if c in ("in", "out", "move") else None,
                          dt_mean=float(np.mean(t["dt"])) if t["dt"] else None,
                          dt_abs_median=float(np.median(np.abs(t["dt"]))) if t["dt"] else None)
    res = dict(n_episodes=len(files), tol_s=a.tol, n_calls=n_calls, json_ok=json_ok / max(n_calls, 1),
               statuses=statuses, supported_but_uncodable=uncodable, categories=summary,
               contents_at_first_open_exact=contents_ok / max(len(files), 1), episodes=per_ep)
    (OUT / ("score.json" if a.dir == "annotate" else f"{a.dir}/score.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="v3red",
                   help="v3red (all cubes red, from 2026-11-11) or v3 (four colours, first G1 run)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n-discover", type=int, default=50)
    s.add_argument("--n-annotate", type=int, default=50)
    s = sub.add_parser("discover")
    s.add_argument("--chunk", type=int, default=10)
    s.add_argument("--max-model-len", type=int, default=112000)
    s.add_argument("--max-num-seqs", type=int, default=10)
    s.add_argument("--part-s", type=float, default=16.0, help="seconds per video part")
    s.add_argument("--max-parts", type=int, default=6)
    s.add_argument("--gpu-mem", type=float, default=0.95)
    s.add_argument("--think-budget", type=int, default=8000)
    s.add_argument("--answer-tokens", type=int, default=4000)
    s = sub.add_parser("consolidate")
    s.add_argument("--max-model-len", type=int, default=120000)
    s.add_argument("--think-budget", type=int, default=12000)
    s.add_argument("--answer-tokens", type=int, default=6000)
    s = sub.add_parser("annotate")
    s.add_argument("--n", type=int, default=50, help="annotate the first n episodes of the split")
    s.add_argument("--range", help="A-B: annotate training episodes A..B inclusive into annotate/ (overrides --split)")
    s.add_argument("--chunk", type=int, default=100, help="episodes annotated together; written when a chunk ends")
    s.add_argument("--split", choices=["annotate", "eval"], default="annotate",
                   help="annotate: the 50 training annotation episodes -> annotate/; eval: the 50 held-out episodes "
                        "(split-eval) -> annotate_eval/")
    s.add_argument("--clip-s", type=float, default=4.0)
    s.add_argument("--max-model-len", type=int, default=24000)
    s.add_argument("--max-num-seqs", type=int, default=50)
    s.add_argument("--think-budget", type=int, default=2000)
    s.add_argument("--answer-tokens", type=int, default=1000)
    s.add_argument("--gpu-mem", type=float, default=0.95)
    s = sub.add_parser("score")
    s.add_argument("--tol", type=float, default=4.0, help="seconds; a logged event matches a true one within this")
    s.add_argument("--dir", default="annotate", help="directory under the G1 dir holding ep*.json logs to score")
    s = sub.add_parser("split-eval")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n", type=int, default=50)
    a = p.parse_args()
    set_dataset(a.dataset)
    dict(split=cmd_split, discover=cmd_discover, consolidate=cmd_consolidate, annotate=cmd_annotate,
         score=cmd_score, **{"split-eval": cmd_split_eval})[a.cmd](a)


if __name__ == "__main__":
    main()

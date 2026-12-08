# $P_\text{txt}$ G1: how Qwen is prompted and fed video

This document covers the exact inputs to Qwen3.5-9B in G1 of [EVENT_MEMORY.md](EVENT_MEMORY.md): vocabulary discovery,
consolidation and causal annotation. Code: `scripts/event_memory_g1.py` (env `vllm`). Current run: red-only drawercube
(`--dataset v3red`, default), outputs in `outputs/event_memory/g1_v3red/`.

The prompts follow the generality rules of [EVENT_MEMORY.md](EVENT_MEMORY.md) §1b:
- No prompt names the task, the objects, the agent, colours, containers, or what will be scored.
- The model gets pixels and these instructions only.
- The vocabulary is never edited by hand.

## 1. Model and serving

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3.5-9B` (vision-language, thinking mode) |
| Engine | vLLM 0.32 (cu129), offline `LLM.generate`, one RTX 4090 |
| Weights | bf16 checkpoint, FP8 on-the-fly quantisation (`quantization="fp8"`) |
| Speculative decoding | MTP, 2 speculative tokens |
| Prefix caching | on (the vocabulary text is a shared prefix across annotation calls) |
| `gpu_memory_utilization` | discovery 0.95; annotation 0.85 (0.95 with 50 sequences ran out of memory in the vision encoder) |
| `max_num_seqs` | discovery 10; annotation 25 |
| `max_model_len` | discovery 112,000; consolidation 120,000; annotation 24,000 |
| Sampler | `VLLM_USE_FLASHINFER_SAMPLER=0` |
| Chat template | Qwen's own, `enable_thinking=True`, one user turn, no system prompt |

## 2. How the video goes in

Source: the 512 px mp4 rendered with each episode (`data/drawercube_v3red_train_512px/ep*.mp4`, 20 fps). It is the
same camera as the 64 px world-model store, at higher resolution.

| Setting | Value |
|---|---|
| Frames | decoded from the mp4 (pyav), subsampled to **8 fps** (every 2.5th source frame, rounded) |
| Resolution | **512 × 512**, no resizing. The processor's total-pixel cap (default 25.2 M per video) is raised to (frames + 2) × 512² so that it never downscales |
| Frame count | even (Qwen merges 2 consecutive frames into one temporal patch) |
| Frame sampling in the processor | off (`do_sample_frames=False`); frames are passed as an array with metadata |
| Tokens | patch 16, 2 × 2 spatial merge, 2-frame temporal merge → **256 tokens per 2 frames**; a 4 s clip (32 frames) = 4,096 video tokens |
| Timestamps | Qwen3-VL puts a text token such as `<12.1 seconds>` before each 2-frame patch, computed as frame index ÷ 20 fps from the metadata. Indices are given **from the start of the episode**, so the model reads the same absolute seconds as the prompt text (see §7 for the bug this fixed) |

### Per stage

**Discovery** (whole episodes, not causal):
- 50 training episodes, drawn uniformly at random with seed 0 from episodes 0–4,499.
- Each episode goes into one prompt as consecutive **16 s video parts** (128 frames, 16,384 tokens each), at most 6 parts.
- Parts are used because vLLM sizes the vision encoder's memory for the largest single video, and a whole 50 s episode as one video did not fit.
- Episodes took 2–6 parts; prompts were 24–91 k tokens.

**Consolidation:** text only, no video.

**Annotation** (causal):
- 50 other training episodes.
- Each episode is cut into **non-overlapping 4 s clips** (32 frames). A trailing clip shorter than 0.5 s is dropped.
- Each call sees **only its own clip** plus the text log of events written so far for that episode. No earlier frames are given.
- Calls are batched across episodes, round by round: round k = clip k of every episode not yet finished.

## 3. Message layout

One user turn. Parts are in this order (`[video]` = the frame array):

**Discovery**
```
The observation sequence lasts {duration:.1f} s and is shown in consecutive parts.
Part 1: seconds 0.0 to 16.0.   [video]
Part 2: seconds 16.0 to 32.0.  [video]
...
{DISCOVER_PROMPT}
```

**Consolidation**
```
{CONSOLIDATE_PROMPT with {k} = number of parsed vocabularies and {vocabularies} =
 "Vocabulary 1:\n<json>\n\nVocabulary 2:\n<json> ..."}
```
- Each `<json>` is only that episode's `event_types` and `unrepresentable` fields.
- Its listed occurrences are dropped.

**Annotation** (one call per clip)
```
{vocabulary text}

{log text}

New observations, seconds {s0:.1f} to {s1:.1f} of the sequence:
[video: frames s0..s1]
{ANNOTATE_PROMPT}
```

The vocabulary text is generated mechanically from `schema.json`. For the red run it is:
```
Event vocabulary (fixed):
- MoveArm: The robot arm moves through the workspace to a new location without interacting with objects. Recognition: The robot arm changes position relative to objects (e.g., approaches or retreats) without grasping, touching, or pushing any object. Arguments: target (The destination or area the robot is moving towards.): one of ['red_cube', 'drawer', 'general_workspace']
- PickUpCube: The robot grasps a red cube and lifts it from a surface or container. Recognition: The robot gripper closes around a red cube and lifts it vertically from its resting position (floor or drawer). Arguments: object (The object being picked up.): one of ['red_cube']; source (The location from which the cube is picked up.): one of ['floor', 'drawer']
- PlaceCube: The robot releases a red cube it is holding onto a surface or into a container. Recognition: The robot gripper opens and the cube settles onto a surface (floor, drawer) or is released into the drawer. Arguments: object (The object being placed.): one of ['red_cube']; destination (The location where the cube is placed.): one of ['floor', 'drawer', 'on_top_of_cube']
- OpenDrawer: The robot pulls the drawer handle to extend the drawer outward. Recognition: The robot grasps the drawer handle and pulls it away from the cabinet body, increasing the gap and revealing the interior. Arguments: object (The object being manipulated (typically the handle).): one of ['drawer_handle']
- CloseDrawer: The robot pushes the drawer handle to retract the drawer into the cabinet. Recognition: The robot grasps the drawer handle and pushes it towards the cabinet body until it is flush with the main structure. Arguments: object (The object being manipulated (typically the handle).): one of ['drawer_handle']
- PushCube: The robot slides a red cube across a surface without lifting it. Recognition: The robot gripper is in contact with a red cube, and the cube moves horizontally on the ground surface. Arguments: object (The object being pushed.): one of ['red_cube']
- StackCube: The robot places a red cube on top of another stationary red cube. Recognition: The robot lifts a red cube and releases it directly onto the top surface of another red cube. Arguments: object (The cube being placed on the stack.): one of ['red_cube']; target_stack (The existing cube that receives the new cube.): one of ['red_cube']
- TouchCube: The robot makes contact with a red cube without lifting or grasping it for transport. Recognition: The robot gripper lowers onto a red cube and makes contact, remaining in contact for a period before releasing, without lifting the cube. Arguments: object (The object being touched.): one of ['red_cube']
- HoldObject: The robot maintains a static grip on an object without significant movement. Recognition: The gripper remains closed around the object, and the object stays in a consistent position relative to the arm, with no significant displacement or transfer. Arguments: object (The object being held.): one of ['red_cube', 'drawer_handle']
- GraspCube: The robot closes its gripper around a red cube, often initiating a pickup or touch. Recognition: Visual confirmation of the gripper fingers closing and maintaining contact with a red cube, typically prior to lifting or just touching. Arguments: object (The object being grasped.): one of ['red_cube']
```

The words "robot", "drawer" and "red cube" in this text come from Qwen's own discovery; none of the prompts written by
us contain them.

The log text is `Events recorded so far in this sequence: none.` before the first event, and afterwards, e.g.:
```
Events recorded so far in this sequence:
1. PlaceCube {"object": "red_cube", "destination": "drawer"} at 5.1 s
```

## 4. Prompts (verbatim)

### DISCOVER_PROMPT
```
Examine this observation sequence. Propose a reusable vocabulary of observable events that records information useful for predicting future observations under subsequent actions. Include events that reveal previously unavailable information or change the scene, and information that may matter for predicting later observations.

Describe what was observed, rather than what an agent intended or attempted. Preserve distinctions between events when they could imply different future observations. Merge synonymous descriptions. Do not introduce distinctions based on episode identity or absolute time.

For each event type, give a name, a definition, observable recognition criteria, and its arguments. For each argument, list the values it took in this sequence. Then list, in time order, every occurrence of these events in this sequence with its time in seconds. Finally, identify information that the proposed vocabulary cannot represent reliably.

Return only JSON in this form:
{"event_types": [{"name": "...", "definition": "...", "recognition_criteria": "...", "arguments": [{"name": "...", "description": "...", "values": ["..."]}]}], "occurrences": [{"type": "...", "arguments": {"<argument name>": "<value>"}, "time_s": 0.0}], "unrepresentable": ["..."]}
```

### CONSOLIDATE_PROMPT
```
Below are {k} event vocabularies. Each was proposed independently from a different observation sequence recorded in the same environment. Merge them into one reusable vocabulary.

Merge event types, arguments and argument values that are synonymous. Keep distinctions between events when they could imply different future observations. Do not introduce distinctions based on episode identity or absolute time. Every argument must be categorical: list every value it can take, merging synonymous values. Keep each event type's definition and observable recognition criteria. Finally, list information that the merged vocabulary cannot represent reliably.

Return only JSON in this form:
{"event_types": [{"name": "...", "definition": "...", "recognition_criteria": "...", "arguments": [{"name": "...", "description": "...", "values": ["..."]}]}], "unrepresentable": ["..."]}

{vocabularies}
```

### ANNOTATE_PROMPT
```
Using the fixed vocabulary, identify newly observable event occurrences supported by the observations available so far. Events already recorded must not be reported again; a new occurrence of the same type is a new event. Return the event type, arguments, supporting observation interval, and earliest time at which the event can be identified. Return no event when no new occurrence is supported. Do not infer successful outcomes from attempted actions alone. Report uncertainty or an unrepresentable event explicitly rather than inventing a code.

Return only JSON in this form (times in seconds from the start of the sequence; an empty list if there is no new event):
{"events": [{"type": "<event type name, or null if unrepresentable>", "arguments": {"<argument name>": "<value>"}, "status": "supported | uncertain | unrepresentable", "evidence": [0.0, 0.0], "available_at": 0.0, "note": "..."}]}
```

## 5. Decoding

| Setting | Discovery | Consolidation | Annotation |
|---|---|---|---|
| Thinking | on | on | on |
| Thinking budget (tokens) | 8,000 | 12,000 | 2,000 |
| Answer budget (tokens) | 4,000 | 6,000 | 1,000 |
| temperature / top_p / top_k | 1.0 / 0.95 / 20 | same | same |
| Seed | 0 (per request: 100003·seed + index) | same | same |

The thinking budget is enforced in two phases:
1. Generate up to the thinking budget.
2. If the model has not closed its thinking by then, append
   `\n\nI have thought about this enough; time to write the answer.\n</think>\n\n` and continue for up to the answer budget.

`thinking_cut` records when that happened. Cut rates in the red run:
- discovery: 41 of 50;
- consolidation: not cut;
- annotation: 626 of 633 clips in the clip-time run. The 2,000-token budget is almost always used up.

## 6. What happens to the answers

**Parsing.**
- Thinking is split off at `</think>`.
- The first JSON object containing the required top-level key (`event_types` or `events`) is taken.
- Mismatched closing brackets are repaired. If parsing still fails, the call counts as a JSON failure.

**Consolidation output.**
- `schema.json` is the parsed answer, unedited.
- `schema_ids.json` gives mechanical integer ids:
  - event types 1…, in the order Qwen listed them (0 = padding);
  - every argument name is one field, its values numbered 1… in first-seen order (0 = argument absent).

**Annotation, per returned event.** An event enters the episode's log only if:
- `status == "supported"`, and
- its type, argument names and argument values all exist in the frozen schema (exact string match).

Uncertain, unrepresentable and non-codable events are kept in the call record but not logged.

**Write time** = `available_at`, clamped to the clip it came from ($[s_0, s_1]$). The log is fed back in the next clip's prompt.

**Not shown to Qwen:**
- the privileged event log, the scoring map, other episodes;
- anything about what is scored.

## 7. Known issues

**Clip-relative timestamps (fixed 2026-11-12).** The first red annotation run passed frame indices relative to each clip:
- The video's timestamp tokens started at `<0.1 seconds>` in every clip, while the text said "seconds 12.0 to 16.0".
- 38% of events came back in clip time and were clamped to the clip start.

That run is kept in `annotate_cliptime/` and should not be used for conclusions. Discovery used the same relative indices
for its 16 s parts; discovery times are not used anywhere.

**Thinking almost always cut in annotation:** see §5.

## 8. Runs

| Stage | Episodes | Wall time | Output |
|---|---|---|---|
| split | 50 discovery + 50 annotation (seed 0) | – | `episodes.json` |
| discover | 50, all JSON ok | 65 min | `discover/ep*.json` |
| consolidate | 50 vocabularies → 10 types | 3 min | `schema.json`, `schema_ids.json`, `consolidate.json` |
| annotate (clip time, buggy) | 50 eps, 633 clips | 43 min (4.1 s/clip) | `annotate_cliptime/` |
| annotate (absolute time) | 50 eps, 633 clips, JSON ok 99.4% | 43 min (4.1 s/clip) | `annotate/` |
| score | scoring map written once by Claude (`score_map.json`) | – | `score.json` |

## 9. Results (absolute-time run, 50 annotation episodes)

Matching: a logged event (mapped by `score_map.json`) matches a true event of the same category if their times differ
by at most 4 s, one-to-one, order-preserving, maximising the number of pairs (`match` in the script; greedy until
2026-11-12, which under-counted runs of events that are all shifted the same way). Recall = matched / true events,
precision = matched / logged events, summed over the 50 episodes. Timing = mean logged minus true time of matched pairs.

| Category | True | Logged | Recall | Precision | Mean timing |
|---|---|---|---|---|---|
| in (cube into drawer) | 109 | 107 | 0.88 | 0.90 | −1.7 s |
| out (cube out of drawer) | 109 | 97 | 0.78 | 0.88 | −1.6 s |
| open | 50 | 109 | 0.88 | 0.40 | −2.8 s |
| close | 100 | 84 | 0.72 | 0.86 | −2.4 s |

Drawer count at the first reopening, from the log (+1 per "in", −1 per "out" up to that time) equal to the true count:
0.78 of episodes (majority-class guess 0.21). G1 bar (load recall ≥ 0.9) not met: 0.88.

**Claude comparison, episode 1479 only** (the episode where Qwen gets the count wrong and logs false opens):
`scripts/event_memory_g1_claude.py` gives Sonnet 5.5 and Opus 5.5 subagents the same protocol, i.e. the same
vocabulary and prompt text and the same 32 frames per clip at 512 px (as two 4 × 4 sheets with time labels, since they
take images rather than video), with their own log fed back. Causality is enforced: a clip's frames are rendered
only after the previous answer is in. Of the 11 scored true events, Qwen matched 6 and logged 5 false ones (count 2 vs
true 4). Sonnet and Opus both matched all 11 with no false events (count 4). Video:
`outputs/event_memory/g1_v3red/videos/ep01479_qwen3.5-9b_vs_sonnet_vs_opus.mp4`.

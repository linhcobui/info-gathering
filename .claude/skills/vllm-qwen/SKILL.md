---
name: vllm-qwen
description: Running Qwen3.5-9B (vision-language, thinking mode) with vLLM in this repo — the separate pixi env `vllm` and why its pins are what they are, the shared offline `Engine` class (FP8 + MTP, prefix caching, thinking budget enforced in two phases), the OpenAI-style `vllm serve` server used for single-image yes/no questions (VLM key frames on OGBar, non-thinking), yes/no probabilities from one-token logprobs, feeding 512 px mp4 video with absolute timestamps, per-stage settings (discovery / consolidation / annotation), measured throughput, GPU-memory limits on the shared 4090, and pitfalls (harmless start-up OOM warning, vision-encoder OOM, clip-relative timestamps, cut answers). Use when writing, running, debugging or speeding up any Qwen / VLM / vLLM job here — P_txt event annotation, P_states belief annotation, the VLM key-frame baseline (keyframe_vlm.py), triplet pair judging, clip labelling, or a new VLM pipeline.
---

# Qwen3.5-9B with vLLM

Full reference for the G1 pipelines: [docs/EVENT_MEMORY_QWEN.md](../../../docs/EVENT_MEMORY_QWEN.md) (P_txt) and
[docs/ABLATIONS.md](../../../docs/ABLATIONS.md) §12 (P_states). This skill is the how-to; those docs hold prompts and
results.

## 1. Environment

- Run everything with `pixi run -e vllm python ...` (env defined in `pixi.toml`, feature `vllm`, no default feature).
- Pins: vLLM 0.32.0 **+cu129** wheel (URL in `pixi.toml`), torch 2.13 cu129, torchcodec 0.17 from the **cu126**
  index, Python 3.12. The driver is 560 (CUDA 12.6): PyPI's default vLLM / torchcodec wheels link CUDA 13 and fail.
- Set `VLLM_USE_FLASHINFER_SAMPLER=0` (the `Engine` does it): the system nvcc is too old for FlashInfer's JIT.
- Weights: `Qwen/Qwen3.5-9B` in the HF cache (bf16 checkpoint, ~19 GB), quantised to FP8 on load.
- The older HF-transformers env `vlm` (`scripts/vlm_annotate.py`, 4-bit, ~11 min per clip) is only for debugging
  single clips; use vLLM for anything batched.

## 2. Use the shared Engine, don't build a new one

`scripts/event_memory_g1.py` → `Engine(max_model_len, max_num_seqs, video_pixels, max_videos=1, gpu_mem, seed)` and
`engine.chat(contents, think_budget, answer_tokens)`. New pipelines import it (as `scripts/state_memory_g1.py` does):

```python
sys.path.insert(0, "scripts"); import event_memory_g1 as em
em.set_dataset("sg04s20")                       # sets em.VIDEO, em.FPS, episode counts (DATASETS table)
f, meta, n = em.episode_frames(ep, t0, t1)      # frames at the dataset's fps + metadata for timestamps
eng = em.Engine(max_model_len=24000, max_num_seqs=25, video_pixels=(n_frames + 2) * 512 * 512, gpu_mem=0.85)
res = eng.chat([[{"type": "text", "text": head}, {"type": "video", "video": (f, meta)},
                 {"type": "text", "text": prompt}]], think_budget=2000, answer_tokens=3000)
parsed = em.parse_json(res[0]["answer"], key="events")   # first JSON object with that key, brackets repaired
```

What `Engine` fixes for you:
- FP8 + MTP speculative decoding (2 tokens) + prefix caching; Qwen's own chat template, `enable_thinking=True`, one
  user turn, no system prompt; temperature 1.0 / top-p 0.95 / top-k 20, per-request seed `100003·seed + index`.
- **Thinking budget in two phases**: generate up to `think_budget`; if `</think>` has not appeared, append
  "I have thought about this enough; time to write the answer.\n</think>" and continue for `answer_tokens`.
  `res[i]["thinking_cut"]` records it.
- The video processor's total-pixel cap is raised to `video_pixels` so frames stay at 512 px (the default cap
  silently downsamples a whole episode to ~256 px).

Add a new dataset as a row of `DATASETS` in `event_memory_g1.py`:
`(output dir, 512 px mp4 dir, store[, n_train, n_episodes[, fps]])`.
Rows now: `v3`, `v3red`, `sg04s`, `sg04s20`, `ogv4`. The `v3` row's videos (`data/drawercube_v3_train_512px`) are
**gone** (the v3 multicolour store was deleted); the other four video folders exist.

**Yes/no probability without sampling** (`scripts/triplet_vlm_pairs_sg.py`, turns 2 and 3): after a thinking turn,
ask the question with `enable_thinking=False`, `SamplingParams(max_tokens=1, logprobs=20)`, and set
P(yes) = Σ exp(logprob) over the "yes" token ids ÷ (that + the same over the "no" ids). That ratio was the triplet
margin's confidence (docs/TRIPLETLOSS_TESTS.md §4.2).

## 2b. Server mode: one image, one short answer (VLM key frames)

For many tiny requests (one image, a yes/no answer), run vLLM's OpenAI-compatible server instead of the offline
`Engine`, so several worker processes (and policy rollouts) share one model. Used by the Keyframe baseline of
Workspace Models on OGBar v5 (`scripts/keyframe_vlm.py`, arm `vlmkf`; GCBC details in the ogbar skill).

```bash
bash scripts/keyframe_vlm_server.sh                                   # vllm serve Qwen/Qwen3.5-9B on :8011
MUJOCO_GL=egl pixi run python scripts/keyframe_vlm.py label --workers 24   # demos -> outputs/keyframe_vlm/<store>/
pixi run python scripts/keyframe_vlm.py summary
```

- Server (`keyframe_vlm_server.sh`, env vars with defaults): `GPU=0`, `QUANT=fp8` (`none` = bf16, needs ~21 GB free),
  `MEM=0.45` (FP8 weights ~11 GiB; fits next to another user's ~13.5 GB job on the shared 4090), `OFFLOAD=0`
  (`OFFLOAD=3` keeps 3 GiB of weights in CPU RAM when even that does not fit), `SEQS=24`. Fixed: `--max-model-len 2048`,
  one image and no video per prompt, prefix caching, seed 0, `VLLM_USE_FLASHINFER_SAMPLER=0`.
- Client (`keyframe_vlm.ask`): plain HTTP to `/v1/chat/completions`, image as base64 PNG, **thinking off**
  (`chat_template_kwargs={"enable_thinking": false}`), temperature 0, `max_tokens 3`, "yes" = first word is yes.
  The paper used Qwen3-VL-8B-Instruct; the user said to use our Qwen3.5-9B and **not download another model**
  (2026-12-07).
- Labelling replays demos **closed-loop** (open-loop action replay drifts), so the VLM sees the same frames as the
  policy rollout would.
- Output on disk: `outputs/keyframe_vlm/ogbar_v5_search/` (`config.json` + one `epNNNNN.json` per demo).

## 3. Video input rules (each was a bug once)

- Source = the 512 px mp4 rendered with each episode (20 fps), subsampled to the dataset's fps: **8 fps** drawercube
  and OGBar, **20 fps** shell game (`sg04s20`; at 8 fps a 6-frame swap is ~2 frames and Qwen missed swaps).
- Frame count must be even (Qwen merges 2 frames into one temporal patch): 256 tokens per 2 frames at 512 px.
- **Timestamps are absolute**: `episode_frames` gives frame indices from the start of the episode, so the
  `<12.1 seconds>` tokens match the times written in the prompt. Clip-relative indices (before 2026-11-12) made 38 %
  of events come back in clip time.
- Label every video in text ("Part 2: seconds 16.0 to 32.0.", "New observations, seconds s0 to s1 of the
  sequence:"). Unlabelled images make the model spend its thinking on which is which.
- vLLM sizes the vision encoder's memory for the **largest single video**, so a long episode goes in as several
  parts (`--part-s 16`, `--max-parts 6`), not one video.
- Prompts must be general: no task, object, agent or colour words (docs/EVENT_MEMORY.md §1b).

## 4. Settings per stage (what has worked on one RTX 4090)

| Stage | max_model_len | max_num_seqs | gpu_mem | think / answer tokens |
|---|---|---|---|---|
| discovery (whole episodes, parts) | 112,000 | 10 | 0.95 | 8,000 / 4,000 |
| consolidation (text only) | 120,000 | 1 | 0.92–0.95 | 12,000 / 6,000–8,000 |
| annotation (4 s causal clips) | 24,000 | 25 | **0.85** | 2,000 / 3,000 |

- Annotation at 0.95 with 50 sequences ran out of memory in the vision encoder → 0.85 and 25 sequences.
- Answer cap 1,000 cut a third of the 20 fps shell-game answers mid-JSON (empty logs); use ≥ 3,000.
- The thinking budget is almost always used up (annotation: 626 of 633 clips cut; discovery: ~40 of 50). Treat
  `thinking_cut` as normal, not as failure; check `json_ok` instead.
- Batch across episodes round by round (round k = clip k of every unfinished episode); write each episode's file
  when it finishes so a crash loses at most one chunk; skip episodes whose output file exists (resumable).

## 5. Throughput (measured)

| Job | Speed |
|---|---|
| clip labelling, 8 clips, FP8 + MTP | 10.7 s/clip (FP8 15.5, bf16 20.6, bf16 + MTP 37.8) |
| drawercube annotation, 4 s at 8 fps, 25 in flight | ~4.1 s/clip → 500 episodes (~12 clips each) ≈ 7 h |
| shell-game annotation, one ≤ 3.8 s clip per episode at 20 fps | ~8 s/clip → 549 episodes ≈ 70 min |
| discovery, 50 drawercube episodes | ~65 min; consolidation ~3 min |
| vLLM start-up | ~40 s (weights cached) |

Labelling all 5,000 drawercube or OGBar episodes with Qwen would take ~70 h; that is why P_txt (and P_states) label
0–499 with Qwen and distil a student for the rest.

## 6. GPUs and pitfalls

- Run on the **4090** (`CUDA_VISIBLE_DEVICES=0`); the offline `Engine` jobs need the card mostly free (gpu_mem
  0.85–0.95 ≈ 21–23 GB). The 3060 Ti (8 GB) cannot hold it. The machine is shared: check `nvidia-smi` first, do not
  start next to a training run on the 4090, and if another user's job holds part of it, use the FP8 server at a low
  `MEM` (§2b) or wait (`scripts/gcbc_vlmkf_chain.sh` waits for free GPU memory).
- `expandable_segments: memory mapping failed with OOM ... (free: ~38 MB)` right after start-up is **harmless**:
  vLLM's memory profiling fills the card on purpose. It is a real failure only if the log then shows a traceback or
  the job exits.
- `Triton kernel JIT compilation during inference` warnings on the first batch are harmless.
- Run long jobs in the background with a chain script (`scripts/*_chain.sh`) and a log under `logs/`; monitor the
  log for `json=`, `round`, `Traceback`, `failed`.
- Qwen at 9B misses fast events (39 of 151 shell-game swaps) and over-reports drawer opens (precision 0.40). Sonnet /
  Opus subagents on the same frames (as image sheets, `scripts/event_memory_g1_claude.py`) got 11/11 on one episode:
  a useful check when Qwen's errors look like perception, not prompting.

## 7. Pipelines that use it

| Script | What |
|---|---|
| `scripts/event_memory_g1.py` | P_txt: event vocabulary discovery → consolidation → causal event annotation → score (v3red, shell game `sg04s20`, OGBar v4 via `scripts/ogv4_qwen_discover.sh`) |
| `scripts/state_memory_g1.py` | P_states: hidden-state discovery → mutually exclusive, exhaustive states → causal belief vectors → per-frame export. Shell game done 2026-11-19/21 (`outputs/state_memory/g1_sg04s_20fps/`): belief at the end-lift onset at chance (0.33, ideal observer 0.76); the WM on it (`sg04s_sd3fm_pstates_s0`, chain `scripts/pstates_sg04s_chain.sh`) sits at the P_ctx floor. docs/ABLATIONS.md §12 |
| `scripts/keyframe_vlm.py` + `keyframe_vlm_server.sh` | VLM key frame: a frame chosen by the VLM in the loop (Workspace Models' Keyframe baseline), OGBar v5 GCBC arm `vlmkf`, server mode (§2b), 2026-12-07. 200-demo GCBC result (partial report): vlmkf 24.0 % inserted vs none 44.0 % (ogbar skill) |
| `scripts/triplet_vlm_pairs_sg.py` | triplet-loss pair judge on shell-game test clips: thinking turn + two one-token logprob turns (§2); routed full run `scripts/triplet_vlm_route_chain.sh` → `outputs/triplet_tests/vlm_routed/`. docs/TRIPLETLOSS_TESTS.md §4 |
| `scripts/qwen_value_sg.py` | can Qwen score a test clip given the history (value function V(h, τ)) on the shell game, 2026-11-21. Pilots of 40 questions: accuracy 0.64–0.74, AUROC 0.64–0.77 (`outputs/qwen_value_sg/summary.json`); the full `task_still` run (`qwen_value_full.sh`) wrote `task_still.jsonl` but is not in the summary. Not written up in any doc |
| `scripts/vlm_annotate_vllm.py` | one-off "action / consequence" labels for short clips (staged multi-turn) |
| `scripts/event_memory_g1_claude.py` | same protocol with Claude subagents (comparison only) |

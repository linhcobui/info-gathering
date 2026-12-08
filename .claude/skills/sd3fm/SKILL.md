---
name: sd3fm
description: The SD3-VAE flow-matching world model ("SD3 flow WM", "prediction flow matching", sd3fm; dcv3red / sg04s / ogv4 / ogv5 runs) — frozen SD3 VAE latents, the adaptive_wm WorldModel (spatial + causal temporal attention), x-prediction with diffusion forcing, how actions / noise level / memory enter, the 8-frame trainer and its memory flags, the full-context (whole-past, block-masked) trainer, the memory variants (P_ctx, P_ctx=h_t, P_txt and P_key-frames via an event-log encoder + AdaLN, P_txt+ft / P_key-frames+ft recurrent students, any frozen per-frame memory via --memory-key, episode codes, SMT fine-tuning), the runs on cube-drawer, shell game and OGBar with status and results, the evaluations (rollout MSE, cube-drawer recall vs xi, shell-game eval v2, OGBar tilt recall) and the pitfalls. Use when training, changing, explaining, comparing or evaluating any SD3 flow-matching world model.
---

# SD3-VAE flow-matching world model

Fixed settings of the reference run, every number: [docs/SD3FM_WM.md](../../../docs/SD3FM_WM.md) (source of truth for
the 8-frame recipe). Memory variants and their results: [docs/ABLATIONS.md](../../../docs/ABLATIONS.md) (cube-drawer
§3–§6, recurrent student §10, P_z→future §11, P_states §12, OGBar §9), [docs/EVENT_MEMORY.md](../../../docs/EVENT_MEMORY.md).
Environment skills: drawercube, shellgame, ogbar. Memory built on top of this WM has its own skills: smt-sd3,
smt-objectives (P_z→future / history / reward), carried-belief (carried b, DMT).

Memory names are the user's only (never invent arm labels): **P_ctx** (no memory beyond the 8-frame window),
**P_ctx=h_t** (the whole real past; renamed from P_∞ 2026-11-16), **P_txt** (VLM event log), **P_key-frames** (event log
+ the latent frame of each event), **P_states** (VLM-written belief over discovered states), **P_txt+ft** /
**P_key-frames+ft** (recurrent student distilled from them, fine-tuned with the WM), **P_txt\*** / **P_key-frames\***
(equal-steps controls: the parent trained 50k more steps), **P_z→future** (and P_z→history, P_z→future+reward: frozen
SMT memory z). Presentation names (`--pres`): P_ctx = No memory, P_ctx=h_t = History of observations, P_txt = VLM event
annotation, P_key-frames = VLM events + keyframes.

## Pipeline

1. **Encode once**: `scripts/cache_sd3_latents.py` → `data/cache/<store>_sd3_64px.zarr` (latents (N,16,8,8) float16 =
   1.5305 (μ − 0.0609) of the frozen SD3 VAE, posterior mean; plus `action`, `episode_ends`). Wrapper
   `src/world_model/encoders/sd3_vae.py` (`load_vae`, `decode_latents`). Caches on disk (2026-12-08):
   `drawercube_v3red_train`, `shellgame_train` (0–3 swaps), `shellgame_train04s` (0–4), the shell-game eval stores,
   `ogbar_v4_train`, `ogbar_v5_train` and other OGBar stores. **DELETED**: `drawercube_train` (v1, 2026-11-21),
   `drawercube_v3_train` (multicolour, 2026-11-22).
   Frameskip-5 caches for SMT stage 1 (`*_k5_sd3_64px.zarr`, built by `scripts/build_drawercube_k5_cache.py` /
   `build_ogbar_k5_cache.py`); a per-k5-step memory is spread to raw frames by `scripts/expand_k5_memory.py` (raw
   frame f gets step f // 5, causal).
2. **Train**: `scripts/train_sd3fm.py` (8-frame windows, all memory variants except the whole past) or
   `scripts/train_sd3fm_full.py` (whole real past).
3. **Evaluate**: validation in the trainer + the task scripts below.

## Network (submodule `submodules/adaptive_wm/IsaacLab_wm/model.py`, used unchanged)

- 5.5 M params: width 256, 4 blocks, 4 heads, patch 2 → 16 patch tokens + 1 state token (proprio off, constant 0)
  = 17 tokens per frame.
- Block: pre-RMSNorm spatial attention (17 tokens of one frame, bidirectional) → temporal attention (same token
  position across frames, causal) → SwiGLU MLP (hidden 1024). QK RMS-norm.
- **Actions and noise level: additive, at the input only.** Frame j gets its *incoming* action a_{j−1} (the action
  that produced it; 0 at the first frame of a window/episode), standardised per channel with train-episode mean/std,
  through `action_in` (Linear A→256, SiLU, Linear) plus `noise_in(sinusoidal(1000 τ_j))`, added to all 17 tokens of
  frame j. Not AdaLN, not tokens (`condition="tokens"` exists, unused). A target chunk receives all 16 of its actions
  up front (open-loop rollouts).
- Temporal position: `temporal_rope` (1-D RoPE in temporal attention). **Default on for new runs since 2026-11-11**;
  the cube-drawer P_ctx `dcv3red_sd3fm_h8f16_s0`, `dcv3_sd3fm_h8f16_s0`, `sg3_sd3fm_h8f16_s0` and `dc_sd3fm_h8f16_s0`
  were trained **without** it (additive frame-index code 0–23) and are not rerun (P_ctx is the memoryless floor).
- Output: x-prediction of every frame's clean latent; loss on target frames only.

## Flow matching (`flow_matching.py`)

x^τ = τ x + (1 − τ) ε, τ = 1 clean (x = clean latent, ε = Gaussian noise, τ = noise level). x-pred, x-MSE on targets.
Diffusion forcing: each target frame its own τ ~ U(0,1); context clean. Sampler: Euler ODE, 16 steps, staggered
(frame h starts h steps later, 31 calls per chunk). Optimiser: AdamW 1e-4, 500-step warm-up then constant, betas
(0.9, 0.99), wd 0.01 on matrices, clip 1, EMA 0.9999 (warm-started), bf16, compiled. Validation and `final_ema.pt` use
EMA weights.

## Model variants (all wrap `WorldModel` and load its weights unchanged; files in `src/world_model/models/sd3fm/`)

| Class (file) | Memory enters as | Trainer flag | Notes |
|---|---|---|---|
| `WorldModel` (submodule) | none (P_ctx) | — | 8 context + 16 target frames |
| `FullContextWM` (`full_context.py`) | whole real past (P_ctx=h_t) | `train_sd3fm_full.py` | episodes packed with a flex-attention block mask (`block_mask_for`); each 16-frame chunk sees every clean frame before it + its own noisy frames causally. CUDA only. `norm_before_rope=True` (default): QK-norm, then RoPE in fp32 → logits depend only on i − j. The submodule order (RoPE then norm) leaks the absolute frame index; `sg3_sd3fm_full_s0` was trained with that leaky order. Data: `episodes.py` (`EpisodeStore`, `segment`, `pack`, `ChunkSampler`) |
| `MemoryAdaLNWM` (`adaln_memory.py`) | one vector per frame, size `memory_dim`, AdaLN-Zero in every block | `--memory-key <cache key>` | c = MLP(m); per block a zero-initialised Linear(SiLU(c)) gives shift b, scale g, gate a for each of the 3 sub-layers; h = norm(x)(1+g)+b, x += (1+a) f(h) ⇒ exactly `WorldModel` at start. +2.44 M params. The memory is any frozen per-frame array in the latent cache (`smt_z/<run>` from `scripts/cache_smt_memory.py`, carried b, Qwen belief), taken at the window's last context frame. Used by P_z→future / history / reward, carried b, P_states |
| `EventLogAdaLNWM` (`event_encoder.py`) | event log → `EventLogEncoder` (bidirectional, 2 blocks, width 512, RoPE on event **order**, one output token) → `MemoryAdaLNWM` | `--events FILE.npz` (+ `--key-frames` for P_key-frames: + `FrameEnc` of the SD3 latent at each event's firing frame) | P_txt / P_key-frames. Encoder co-trained from scratch with the WM. Log = every event written at or before the last context frame (frozen while imagining) |
| `RecurrentMemoryWM` (`recurrent_student.py`) | recurrent student z_i = f_u(z_{i−1}, o_i) replaces log + encoder | `--recurrent-student DIR` (event clock) or `--frame-student DIR` (per-frame clock, `FrameRecurrentStudent`, `--episodes-per-step 8`, full BPTT from frame 0) + `--init-from` the parent's `latest.pt` | P_txt+ft / P_key-frames+ft. Stage 1 = `scripts/train_recurrent_student.py` (`logdir/recurrent_student/`) |
| `EpisodeCodeWM` (`adaln_memory.py`) | one free learned code per training episode | `--episode-code 16` | OGBar fit test (2026-11-23); no encoder, so nothing for unseen episodes |
| SMT fine-tune (`src/world_model/models/smt_sd3/finetune.py`) | SMT teacher trained with a new `MemoryAdaLNWM` | `--smt-finetune DIR --smt-memory posterior\|teacher` (+ `--smt-cache/--smt-frameskip` for a k5 SMT, `--init-wm-from` a P_ctx backbone) | skill smt-objectives |
| `EventMemoryWM` (`event_memory.py`) | event tokens as keys/values in spatial attention | none | built + tested 2026-11-11, **never used by any trainer or run** (the user chose AdaLN) |

Other flags: `--lift-key KEY --lift-frac 0.5` draws that share of every batch from windows whose predicted frames
contain an event (OGBar lift onsets).
Whatever fills a memory, the memory of a target chunk must be built only from frames **before** the chunk starts.

## Trainers

- `scripts/train_sd3fm.py`: windows of n_history 8 + horizon 16 at every start. **`--batch-size` default is 256, every
  run used 128** — pass it. `--steps` overrides `--epochs`. `--temporal-rope` default on; `--resume` takes the run's
  saved value (RoPE buffers are not in the state dict). Validation every `--validate-every`, `latest.pt` + `final_ema.pt`.
- `scripts/train_sd3fm_full.py`: one step = chunks adding up to ≥ chunks_per_step × 16 target frames (default
  128 × 16 = 2,048, like 128 windows) from `--episodes-per-step` episodes (0 = as many as needed). Random 16-frame grid
  offset per episode per step; frame 0 never a target. Saves **only `latest.pt`** every validation (copy it to keep
  mid-run checkpoints). Tests `tests/test_sd3fm_full.py`.
- Tests: `tests/test_sd3fm_{train,full,adaln_memory,event_encoder,event_memory}.py`, `tests/test_recurrent_student.py`.
- Compare runs at **equal optimiser steps and equal target frames per step**, never epochs; state steps × batch
  beside every result. GPUs: 4090 (cuda:0, shared with other users) and 3060 Ti (cuda:1, 8 GB, use `--vram-limit-gb`,
  `--grad-accum 2` for 128 windows).
- Never launch training without an explicit go from the user.

## Runs (`logdir/sd3fm/<run>`, wandb project info-gathering-wm)

Rollout = latent MSE averaged over 1–16 steps ahead (EMA weights, held-out windows); copy = repeat the last frame.

**Cube-drawer** (full recall table: skill drawercube; held-out episodes 4,500–4,999):

| Run | Memory | Steps × target frames/step | Status / result |
|---|---|---|---|
| `dc_sd3fm_h8f16_s0` | P_ctx, v1 two-drawer | 520k × 2,048 | done; rollout 0.0034 vs copy 0.037; **its data DELETED** 2026-11-21 (`final_ema.pt` kept) |
| `dcv3_sd3fm_h8f16_s0` | P_ctx, multicolour v3, no RoPE | 200k × 2,048 | done; 0.0064 vs copy 0.067; reveal collapses to an EMPTY drawer; recall 0.17 = always-empty level. **Checkpoints and data DELETED** 2026-11-22 (logs only) |
| `dcv3red_sd3fm_h8f16_s0` | P_ctx, no RoPE | 200k × 2,048 | done; 0.0047 vs 0.068; recall 0.27 |
| `dcv3red_sd3fm_full_c32_s0` | P_ctx=h_t, RoPE, norm-before-RoPE | 200k × **512** (32 chunks from 1 episode) | done 2026-11-13; recall **0.86** = reader ceiling. Batch 4× smaller than the 8-frame runs — say so in any comparison |
| `dcv3red_sd3fm_full_s0` | P_ctx=h_t, first attempt | stopped at ~6k | logs only |
| `dcv3red_sd3fm_ptxt_s0` | P_txt | 200k × 2,048 | done; recall 0.42, count 0.55 |
| `dcv3red_sd3fm_ptxt_boxraw_stopped` | P_txt, raw box-student log | 76k | stopped; 0.24 |
| `dcv3red_sd3fm_ptxt_cont50k_s0` / `…_ptxt_fu_ft50k_s0` / `…_ptxt_fu_frame_ft50k_s0` | P_txt\* / P_txt+ft event clock / P_txt+ft per-frame | 50k on top of P_txt | 0.42 / 0.55 / 0.81 |
| `dcv3red_sd3fm_pkeyframes_s0` | P_key-frames | 200k × 2,048 | done; 0.76 |
| `dcv3red_sd3fm_pkeyframes_cont50k_s0` / `…_pkeyframes_fu_frame_ft50k_s0` | P_key-frames\* / P_key-frames+ft per-frame | 50k on top | 0.76 / 0.84 |
| `dcv3red_sd3fm_preward_s0` | P_z→future+reward (no reward on this env: SMT `dcv3red_k5_smt_unif0p1_s0` with reward weight 0) | 200k × 128 windows (grad-accum 2, 3060 Ti) | done 2026-11-25; rollout 0.0043; recall 0.21 (below P_ctx) |

Deleted: `dc_sd3fm_full_s0` (v1 whole past; at 90k held-out rollout 0.0037 vs ~0.0065 for the 8-frame run).
Held-out flow loss / rollout MSE barely move across variants (P_ctx 0.0019 / 0.0047, P_txt 0.0016 / 0.0038, per-frame
P_txt+ft 0.0015 / 0.0035, P_ctx=h_t 0.0019 / 0.0050); only recall separates them.

**Shell game** (skills shellgame, smt-sd3, smt-objectives, carried-belief):
- `sg3_sd3fm_h8f16_s0` (P_ctx, 0–3 swaps, 19,510 × 2,048, rollout 0.047 vs copy 0.23) and `sg3_sd3fm_full_s0`
  (P_ctx=h_t, 250k, leaky RoPE order): eval v2 0–3 swaps exact find 0.068 / 0.087 — the whole past does not track swaps.
- `sg04s_*` (store `shellgame_train04s`, 0–4 swaps, 60k × 128 windows = P_ctx's plateau): P_ctx `sg04s_sd3fm_h8f16_s0`
  (`ema_060k.pt`) and P_txt eval v2 0–4 exact 0.10; P_z→future `sg04s_sd3fm_psmt_s0` 0.64; P_states 0.10 / 0.09
  (seen / unseen); carried min-I b `sg04s_sd3fm_pbinfomog_s0` 1.00 at 0–10 swaps. The many other `sg04s_sd3fm_p*` /
  `*_ft_posterior_s0` runs belong to smt-objectives and carried-belief.

**OGBar** (skill ogbar; docs/ABLATIONS.md §9, docs/OGBAR_B_OBJECTIVE.md): v4 `ogv4_sd3fm_{h8f16, full_c32, ptxt,
pkeyframes, ptxt_fu_frame_ft50k, …}_s0` — mean imagined tilt error P_ctx 24.8°, P_ctx=h_t 23.4°, P_txt 24.4°,
P_key-frames 15.4°, P_txt+ft per-frame 17.1°; carried-b / episode-code / oracle runs `ogv4_sd3fm_{pa4*, epcode16*,
oracle_cview*, preward_ft_posterior*}`; v5 two-tone `ogv5_sd3fm_{h8f16, pa4rrinfomix, pclub1, ptiltfut_xclub}_s0`.
OGBar results are reported as three columns (first probe / after a level lift / after tilted only).

## Evaluations

- Trainer validation: `flow_loss` (fixed noise), `rollout_mse/{1,4,8,16,mean}`, `copy_mse/*`; prefix `val/` (held-out)
  or `fit/` (training episodes). Rollout MSE cannot see memory (hidden content shows only at reveals).
- Cube-drawer recall (axis 1, long context): `scripts/drawercube_recall_eval.py --tag v3red --run <dir>` (every variant
  above; `--tag` defaults to the deleted v3 store) + `scripts/drawercube_recall_summary.py` (count) + plots
  (`plot_recall_main_v3red.py`, `plot_exp1_recall.py` with model sets in `scripts/exp_models.py`). Details, slot reader
  and references: skill drawercube.
- Shell game: `scripts/eval_shellgame_sd3fm.py` (eval v2 0–4, P_ctx / P_txt / P_key-frames / `--memory-key` runs;
  4 swaps split seen / unseen) and `scripts/eval_shellgame_sd3.py` (0–3 swaps vs xi, handles `FullContextWM`).
  Majority of K = 16 imagined branches, frozen ball detector.
- OGBar: `scripts/ogbar_recall_eval.py` (tilt recall), `scripts/ogbar_probe_split.py` (first / level / tilted columns).
- Reveal analysis (multicolour v3, data now deleted): `scripts/sd3fm_reveal_diversity.py` (`--eta`, `--steps`),
  `scripts/sd3fm_reveal_modes.py` (likelihood / trace / particle guidance), `scripts/sd3fm_entropy_controlled.py`,
  videos `scripts/sd3fm_imagine_segment.py`, `scripts/sd3fm_drawer_open_videos.py`, counterfactual replays
  `scripts/drawercube_counterfactual_reveal.py`.

## Known results and pitfalls

- A memoryless 8-frame model imagines a context-independent reveal: multicolour v3 always an empty drawer (the
  collapse is in the learned field — stochastic samplers, more steps and guidance do not fix it); v3red guesses from
  the "empty table → full drawer" cue.
- Memory helps only where the task score looks: on the cube-drawer the whole past reaches the reader ceiling, the
  event log alone 0.42, its per-frame fine-tuned student 0.81; on the 3-cup shell game the whole past does not track
  swaps (0.087).
- The per-frame `--frame-student` runs draw 8 episodes × 16 windows per step; their controls drew 128 windows from
  random episodes, so batching is not matched — say so.
- Losses keep falling slowly for hundreds of thousands of steps (v1 8-frame: within 10 % of final only after ~330k).
- A zero action after standardisation = the mean action; there is no explicit "no action" signal.
- Flex attention (full-context) needs CUDA; `torch.compile` of the block mask is cached per shape — `pack` buckets
  shapes to keep recompiles rare.
- `scripts/launch_sd3fm_pair.sh` / `launch_sd3fm_full_pair.sh` still point at the deleted v1 cube-drawer paths.
- Disk is tight (~25 GB free, 2026-12-08); a run directory is 30–170 MB, a cache 3–9 GB.

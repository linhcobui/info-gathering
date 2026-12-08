---
name: memory-benchmark
description: Rules for comparing world models on the memory benchmark (shell game; OGBar and cube-drawer follow their own skills) so every model sees the same frames, actions, episodes and scoring — 64 px only (no 224 px, no DINO since 2026-11-07), frameskip 1, 3-D lift actions, the same training store per comparison, equal optimiser steps, majority-of-16 scoring — for DreamerV3, the SD3-VAE flow-matching world models and their memories (P_ctx, P_ctx=h_t, P_txt, P_key-frames, P_states, P_z→future, carried b / DMT), SMT, SATOR. Use when setting up, training, evaluating or tabulating any baseline or method for the memory benchmark, when writing a training config or data loader for one, or when asked whether a comparison is fair.
---

# Memory benchmark: rules for a fair comparison

Every model in a comparison differs only in the model (or, for the SD3 flow WMs, only in the memory). Data, actions,
evaluation episodes and the score are shared. If a run breaks one of these rules, say which and why next to its number.

Background: the proposal (https://claude.ai/artifact/KmQnRV6VqcNkUK3L539Rgx), the dataset spec
[docs/SHELLGAME_DATA.md](../../../docs/SHELLGAME_DATA.md) and the `shellgame` skill (every store on disk, results).
Older memtest stores and their conventions do not apply.

**Changed 2026-11-07 (user): "we're not doing 224 px anymore or dino".** No 224 px model inputs and no DINO / DINO-WM
models; 64 px is the resolution for every model. The DINO-WM rows of earlier versions of this skill are gone.

## The rules

| Setting | Rule for every model |
|---|---|
| Resolution | **64 × 64 for every model.** The shell-game stores are rendered at 224 × 224 (all of them, including those made after 2026-11-07) and are only read through the 64 px PIL BOX cache `data/cache/<store>_64px.zarr`; DreamerV3 reads that cache, the SD3 flow WMs read the frozen SD3-VAE latents of it (16 × 8 × 8, `data/cache/<store>_sd3_64px.zarr`). Nothing reads 224 px. |
| Logging | Every training run logs to **wandb**, project `info-gathering-wm` (Dreamer configs and `scripts/train_sd3fm.py` default), with the config, the git commit and the store paths. |
| Camera | The same `head_on` camera, same position and axes, for every store (the planned slack + yaw store will break this on purpose; say so). |
| Frameskip | **None (k = 1)** on the shell game: one frame = one model step at 20 Hz. A swap is 6 frames; k = 5 would squash it into about one step. (OGBar uses k = 5 with every phase sampled: not these rules, see the `ogbar` / `carried-belief` skills.) |
| Action | **3-D, one lift bit per cup**, one action per step, never concatenated: `[0,0,0]` no-op, `[1,0,0]` lift left, `[0,1,0]` lift middle, `[0,0,1]` lift right, `[1,1,1]` lift all. Same encoding for every model (5-D for 5 cups). |
| Sequence | **Recurrent baselines (DreamerV3): whole episodes as one window**, no cap, no cropping; batches padded by repeating the final frame, padded steps masked out of every loss. **SD3 flow WMs: the same 8-frame context + 16 predicted frames for every memory variant**; anything about the past beyond the window comes only through the memory, built from frames up to the window's last context frame (no leak). State which family a row is. |
| Episodes | The same training store for every row of one table: `shellgame_train.zarr` (0–3) or `shellgame_train04s.zarr` (0–4, 8 of 81 four-swap orders). A row trained on another store is marked (e.g. P_ctx=h_t `sg3_sd3fm_full_s0` on 0–3 in the 0–4 tables), and its seen / unseen split is computed against its own store. |
| Budget | **Equal optimiser steps at a fixed batch, never equal epochs** (`match-training-steps`). Shell game 0–4 SD3 flow WMs: **60k steps × 128 windows** (P_ctx plateaued at 60k; every later sg04s memory WM gets the same). DreamerV3 3-cup: 170k × 64 episodes; 5-cup: 150k × 64. State steps × batch and frames seen beside every number. Memory pretraining stages (SMT 20k × 128, bottleneck, DMT) are extra compute: say so. |
| Scoring | The same evaluation script settings on the same eval episodes (below): K = 16 majority, imagination seed 0. |
| Pixel input | Every model starts from the same uint8 frames. Each encoder's own normalisation (Dreamer's [0, 1], the SD3 VAE's) is part of the model and is fine. |
| Seeds and budget | Rule: at least **3 seeds** each, with parameters, steps × batch and GPU hours. In practice every shell-game result so far is **one seed** (Dreamer 3-cup re-scored with seeds 1–2 of imagination only): say "one seed" beside it. |
| Supervision | Training reads only frames and actions (and, for models that use it, the per-frame reward r_t = ball visible, part of the data). Labels in the store (ball slot, swap pairs, `lifts/`) are for scoring, or for an arm explicitly marked privileged. A VLM (Qwen) label pipeline (P_txt, P_states) is label-free but must be named. |

## Stores

Details and every newer eval store (wait04 / wait4s / wait4u / nowait4u, slack4, lifts_seen / lifts_unseen,
infer_nolift / infer4u) are in the `shellgame` skill. The core:

| | Train | Eval (v2) |
|---|---|---|
| Store | `data/shellgame_train.zarr` (0–3) / `data/shellgame_train04s.zarr` (0–4) | `data/shellgame_eval_v2.zarr` |
| Episodes | 7,200: every combination of 0–3 swaps / 7,200 from 0–4 swaps with only 8 of 81 four-swap orders | 1,831 unique (ball start, swap sequence) pairs, 0–30 swaps: all of them for n = 0, 1, 2 (3, 9, 27), 64 per n after |
| Config | `configs/shellgame/train.yaml` / `train04s.yaml` | `configs/shellgame/eval_v2.yaml` |
| Longest episode | 70 / 76 frames | 194-frame context (30 swaps) + 12-frame branch |

`data/shellgame_eval.zarr` (v1: 1,984 episodes with logged end lifts) is **superseded** by v2; keep it, don't score on it.

Eval contexts are longer than any training episode. Models run over the whole real context; that is the
long-context test. Report how each model handles it (recurrent state, 8-frame window + memory, whole past, etc.).

## Score (eval v2)

Shared code: DreamerV3 `scripts/eval_shellgame.py --v2` (`info_gathering.shellgame_score.ShellgameEvalV2`); SD3 flow
WMs `scripts/eval_shellgame_sd3.py --run <run> --store v2 --max-swaps N` (same detector, same K = 16 majority, same
seed rule; memory models need their memory cached in the store's SD3 cache first).

**Standard scoring for every shell-game eval (v2, fit3, inference, wait, slack, lifts): majority of K = 16 imagined
rollouts.**
- Per question (branch), K = 16 independent imagined rollouts from the same state at the last context frame (for
  Dreamer: one posterior sample, the prior sampled per step in each rollout). p̂ = fraction of the 16 in which the
  detector sees a ball. Answer "ball" iff p̂ ≥ 1/2: **a tie (8 of 16) counts as ball** (`majority_vote`).
  F1, exact find and accuracy are computed on these majority answers; `per_question.csv` keeps p̂ (and `n_ball`).
- Imagination seed **0**: `torch.manual_seed(0)` right after the model is loaded (`--seed`). Record the seed, K and
  the GPU.
- K = 1 (rollout 0 alone, the old score) stays in the Dreamer CSVs as `k1_*` / `sample0` columns; never the headline.
- **Compare models only under the same K, the same seed protocol and the same eval store.** With K = 1 the same
  checkpoint moves by about ±0.05 between imagination seeds or GPUs (fp16 sampling), outside the episode-bootstrap
  CIs, which resample episodes but not rollouts. Majority of 16 is far steadier (SHELLGAME_DATA.md section 8).
- Outputs: Dreamer `<run>/eval_shellgame/{v2_all,fit3,infer}_k16/`, figures `figures/shellgame/<--figure-name>_*`,
  wandb `k16/eval_v2/*`, `k16/fit3/*`, `k16/infer/*`; SD3 flow WMs `logdir/sd3fm/<run>/eval_shellgame/<store>_k16[_<ckpt>]/`.

- **Questions.** Per episode the model observes the real context (settle, start lift, start lower, every swap; it
  ends on the last swap frame, exactly where a training episode's first end lift begins). From that one state it
  imagines **three separate branches, one single-cup lift per cup**: action `[1,0,0]` / `[0,1,0]` / `[0,0,1]` for
  8 frames, then `[0,0,0]` for 4 (a training end lift). Each branch is one question, "is the ball under this
  cup?"; exactly one answer is yes. 3 questions per episode, 5,493 in all.
- **Answer.** A frozen ball-colour pixel detector (`min(R, G) - B > 0.15`, mean count >= 10 pixels at 64 px)
  inside the lifted cup's region, on the branch's 4 fully raised frames (branch frames 4–7) of the decoded
  imagined frames, per rollout; the question's answer is the majority of the 16 (above). On the stored real branch
  frames it is 100% correct (5,493 / 5,493); report that sanity row. It also passes on SD3-VAE round trips (gate 0).
- **Primary: exact find rate**, per episode: pass iff the ball's branch shows the ball AND neither other branch
  shows a ball. Reference: 1/3 (a memoryless model that draws one ball under a random cup); a model that scatters the
  ball scores ~0.10 (the P_ctx floor). **Also F1 score** on "ball here = yes", pooled over every question.
  Reference: always-yes F1 = 0.5 exactly. (The SD3 tables and figures lead with exact find; the original Dreamer
  plan led with F1. Report both.)
- Per-question accuracy (always-no = 2/3) goes in the CSV only.
- **Splits.** 0–3 store: by swap count, buckets 0–3, 4–10, 11–20, 21–30 (headline: 4–30). 0–4 store: **seen** (the
  episode's (ball start, swap sequence) is in that model's training store; 109 of the 0–4 episodes) vs **unseen** (58,
  all 4-swap), plus 5–10 swaps (64 per count) when scored with `--max-swaps 10`.
- **95% CIs by bootstrap over episodes** (each resample keeps an episode's questions together), 2,000 resamples,
  fixed seed, for the Dreamer tables; paired comparisons between models on the same episodes use the exact McNemar
  test. Official write-up figures follow the `experiment-writeup` skill (no CIs there, by user choice).
- State the imagination mode (sampled latents or the mode/mean), K and the seed.

## Score: fit3 and inference (two more shared evals)

Spec: [docs/SHELLGAME_DATA.md](../../../docs/SHELLGAME_DATA.md) sections 6–8. Same detector, bootstrap (episodes,
2,000, seed 0), imagination-mode rule and **majority of K = 16** standard as eval v2; state the mode and K beside
every number.

- **fit3** (`eval_shellgame.py --fit3`, `data/shellgame_fit3.zarr`, eval-v2 layout): eval v2's protocol on every
  (ball start, 3-swap sequence) pair × both revealing starts = 162 training prefixes. Report F1 and exact find
  with CIs, overall and by start type (lift all / single cup, 81 each). Headline: exact find (162), majority of 16.
- **Inference** (`eval_shellgame.py --infer`; SD3 WMs `--store infer_a` / `infer_b`; `data/shellgame_infer.zarr`):
  the start lift shows one EMPTY cup (never the ball); n = 0..3 swaps.
  - **A** (240 episodes): context to the last swap; each cup's lift imagined **K = 16** times from the same
    state; p̂ = fraction of rollouts with a ball. Report mean p̂ at the eliminated / ball / other
    candidate slot and the **Brier score vs the ideal belief** (0, 1/2, 1/2), per n and pooled; references: ideal 0,
    uniform 1/3 = 1/18, always the true slot (the real frames) = 1/6. Headline: pooled Brier.
  - **B** (480 episodes, half "inferred", half "seen"): context continues through one real end lift of a cup ≠ the
    eliminated one; the 2 cups not yet lifted are imagined. Exact find (both right), F1 on yes, accuracy; majority
    of K = 16 (headline) and rollout 0 (K = 1, secondary); by case and n. Headline: inferred-case exact find,
    majority of 16. A model that never draws a ball scores 1.0 on "seen", so never report "seen" alone.
  - "Before" stores for the 33 % → 50 % test: `infer_nolift` (nothing shown, ideal 1/3) and `infer4u` (unseen
    4-swap orders, `kind` 0 before / 1 after); see the `shellgame` skill.
- The detector on the real branches is 100% on both stores (fit3 486/486; A 720/720, B 960/960); report that row.
- Outputs (Dreamer): `<run>/eval_shellgame/{fit3,infer}_k16/` (CSVs, `per_question.csv`, `summary.json`,
  `examples.mp4`); figures `figures/shellgame/<model>_{fit3,infer_a,infer_b}.{png,pdf}`; wandb `k16/fit3/*`,
  `k16/infer/*`. Both read `v2_all_k16/` for their eval-v2 reference, so run `--v2` first.

## Hyperparameters and compute

Every model gets a row here before its first full run. A row is filled from a measured batch-size sweep on the
benchmark's own data, never from a guess.

**Choosing the batch size** (recurrent whole-episode models)
1. Fix everything else: model config, resolution, whole-episode windows (longest training episode = 70 frames).
2. Sweep batch sizes 8, 16, 32, 64, … on the 4090 (24 GB, shared with another user's jobs: check `nvidia-smi`): run
   about 50 training steps each after a short warm-up, recording peak VRAM (`torch.cuda.max_memory_allocated` and
   `nvidia-smi`'s total) and steps per second.
3. Pick the largest batch whose peak VRAM stays under 80% of the GPU (about 19 GB), unless throughput (frames per
   second) stops rising, then take the smallest batch at the plateau.
4. Keep the learning rate and every other hyperparameter at the model's published defaults unless the sweep says
   otherwise; write any change down.
5. Once chosen, keep the batch fixed even if it needs gradient accumulation on a smaller GPU (user: control the
   batch size, not the GPU memory). Accumulation is exact but say so.

**Record per model**

| Model | Input | Batch × window | Params (trained) | Peak VRAM (GB) | Steps/s | Steps | GPU-hours | Other hyperparameters changed from defaults |
|---|---|---|---|---|---|---|---|---|
| DreamerV3 (r2dreamer, `rep_loss: dreamer`) | 64 px, resized from 224 (PIL BOX) | 64 × 70 (whole episodes, padded, masked) | 7.47 M (encoder 0.22 M + RSSM 5.98 M + decoder 1.27 M; 21.4 M built incl. unused actor/critic/reward/cont heads) | 8.2 allocated / 10.1 nvidia-smi | 4.95 (sweep), 5.05 (real run) | 170,000 (3-cup 0–3, seed 0) | ~9.4 per seed (projected from 5.05 steps/s, plus eval) | batch 64 (r2dreamer default 16 × 64-step chunks); reward, continue, actor and critic losses dropped (no rewards; those heads get no gradient); padded steps masked out of every loss. All else size12M defaults: lr 4e-5 LaProp, AGC 0.3, warm-up 1000, free nats 1.0, loss scales dyn 1.0 / rep 0.1 / recon 1.0. 5-cup runs and the 3-cup k3 / mix03 controls: bf16 + gradient accumulation (2–4), 150k |
| SD3 flow WM (adaptive_wm `WorldModel`, `scripts/train_sd3fm.py`) | 64 px → frozen SD3-VAE latents 16 × 8 × 8 | 128 × (8 context + 16 predicted) | 5.5 M (P_ctx); 8.06 M with the AdaLN memory path (`sg04s_sd3fm_preward_s0`) | ~4.2 at batch 128 (compiled; 2026-11-08 measurement) | ~3,100 windows/s on the 4090 alone (compiled) | 60,000 (shell game 0–4) | | width 256, depth 4, 4 heads, patch 2, temporal RoPE, x-prediction + diffusion forcing, 16 denoising steps, AdamW 1e-4, 500 warm-up then constant, EMA 0.9999, bf16 |

Report frames seen (steps × batch × window) beside each score so models can be compared on equal data.

**DreamerV3 sweep** (2026-11-05, RTX 4090, synthetic store with the real shapes: 64 px, window 70, 3-D action, mask;
same DataLoader as training, `torch.compile`, 15 warm-up + 50 timed steps; frames/s counts padded frames):

| Batch | Steps/s | Frames/s | Peak allocated (GB) | nvidia-smi peak (GB) |
|---|---|---|---|---|
| 8 | 27.96 | 15,656 | 1.09 | 2.04 |
| 16 | 16.91 | 18,943 | 2.11 | 2.93 |
| 32 | 9.37 | 20,990 | 4.14 | 5.31 |
| 64 | 4.95 | 22,169 | 8.21 | 10.10 |
| 128 | 2.46 | 22,082 | 16.37 | 18.31 |

128 is under 80% of the GPU but frames/s stops rising after 64, so the batch is 64 (smallest at the plateau).
256 was not run (extrapolates to ~33 GB).

## Before reporting a number, check

1. Same training store (and so the same seen / unseen split) and the same eval store and episode count as every
   other row in the table; any row on another store is marked.
2. 64 px input, frameskip 1, 3-D lift actions, not concatenated.
3. Dreamer: whole episodes, uncropped, padded steps masked. SD3 flow WMs: the same window and recipe, memory only
   from frames up to the last context frame.
4. Equal optimiser steps × batch; seeds stated (one seed is the norm so far: say so); parameters, steps × batch and
   GPU hours beside the score.
5. Scored by the shared evaluations on the shared stores, majority of K = 16 rollouts with imagination seed 0, the
   imagination mode stated.
6. Training never read a label (a VLM label pipeline or a privileged arm is named as such).

## Known gaps in the repo

- `.gitignore`'s `data/` pattern hides every `configs/**/data/` directory, so put benchmark configs in
  `configs/shellgame/` (or `configs/shellgame5/`), not under a `data/` folder.
- `docs/MEMORY_ABLATIONS.md` still mentions 224 px / DINO (the 2026-11-07 rule superseded it).
- DreamerV3 has not been scored on the 0–4 store or on any of the newer eval stores; no SD3 flow WM has been
  scored on fit3 or beyond 10 swaps. Neither family has 3 training seeds.

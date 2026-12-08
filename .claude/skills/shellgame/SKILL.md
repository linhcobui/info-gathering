---
name: shellgame
description: What the shell game (cups-and-ball, "cup game") environment is and how it is used in the world-model memory benchmark — 3- and 5-cup scenes, episode structure, actions and frame alignment, every store on disk (0–3 and 0–4 (train04s, 8 of 81 four-swap orders) training stores, eval v2 / fit3 / infer, the recall stores wait04 / wait4s / wait4u / nowait4u, slack4, the real-lift stores lifts_seen / lifts_unseen, infer_nolift / infer4u, the planned slack + yaw store), majority-of-16 scoring for Dreamer and SD3 flow WMs, results so far (DreamerV3 3 cups only with mixed 0–3 lengths, 5 cups none; SD3 memories P_ctx, P_ctx=h_t, P_txt, P_key-frames, P_states, P_z→future, carried b / DMT), and the pitfalls. Use when working on, explaining, generating data for, training on, evaluating or debugging anything about the shell game / cup game / sg04s / memtest stores.
---

# Shell game (cup game)

The first and main environment of the memory benchmark. Fairness rules for comparing models live in the
`memory-benchmark` skill; the full data spec in [docs/SHELLGAME_DATA.md](../../../docs/SHELLGAME_DATA.md) (3 cups)
and [docs/SHELLGAME5_DATA.md](../../../docs/SHELLGAME5_DATA.md) (5 cups). The 0–4 store and its evals are described in
the generator docstrings named below and in [docs/PAPER_CARRIED_B.md](../../../docs/PAPER_CARRIED_B.md) §2. This
skill is the short mental model. (Checked against disk 2026-12-08.)

## What it tests

Identical red cups stand over one yellow ball. The ball is shown once at the start (a cup lift), then the cups are
swapped around with the ball hidden; at the end a cup is lifted and the model must draw the ball under the right
cup or not. **The hidden variable is the ball's slot.** It can only be known by remembering the reveal and tracking
every swap that touched the ball's cup: no single later frame shows it. One hidden variable per episode (user rule).

It covers the three benchmark axes (`memory-axes`): long context / temporal recall (evidence far from the query; the
wait stores), generalisation (more swaps, or swap orders, than in training) and inference (belief from an empty
lift; calibration is part of this axis).

## Scene and episode (3 cups)

- MuJoCo render, 224 × 224, `head_on` camera, 20 fps; slots at x = −0.12, 0, +0.12 m. **Every model reads 64 px**
  from a cache resized with **PIL BOX** (`data/cache/<store>_64px.zarr`, built by `info_gathering.dataset.build_cache`):
  BOX averaging keeps the small ball from aliasing away. The SD3 flow WMs read SD3-VAE latents (16 × 8 × 8) of that
  64 px cache, `data/cache/<store>_sd3_64px.zarr` (`scripts/cache_sd3_latents.py`); gate 0 (2026-11-08) showed the
  VAE keeps the ball. Nothing reads the 224 px frames directly (user, 2026-11-07: no 224 px, no DINO).
- Fixed phases, no random timing: settle 2 · start lift (4 up + 4 shown) · start lower 4 · **n swaps × 6 frames,
  back to back** · 1–3 end lifts (4 up + 4 shown + 4 down each) · tail 2. Length = **16 + 6n + 12L** frames
  (28–70 for the 0–3 store, ≤ 76 for the 0–4 store). Only the eval stores below add still frames (`wait`, `slack`).
- **Action: one lift bit per cup**, 3-D: `[0,0,0]` no-op, one-hot = lift that cup, `[1,1,1]` = lift all. Swaps are
  scripted with **no action** (`[0,0,0]`), so the model must watch them.
- Start lift: one of `[1,1,1]` or a single cup (which may or may not hold the ball). In the training stores about
  half the episodes do not show the ball at the start (`start_shown = 0`), so their first end-lift reward is pure
  chance (aleatoric).
- **Alignment: action[t] lands on the first frame of the rise, while the cup is still down; the cup moves from
  frame t+1.** So action[t] is taken at frame t and produces frame t+1 (the same convention as drawercube).
- **Frameskip 1** (benchmark rule: a swap is only 6 frames). Older memtest0 used k = 5; that store is gone.
- Per-frame reward r_t = 1 when the ball is visible: not in the stores, added to the SD3 train cache by
  `scripts/add_shellgame_reward.py` (used by the SMT reward head and the carried-b pipeline).

## Stores (all in `data/`, `complete: true`; code `src/info_gathering/shellgame.py`, `dataset_shellgame.py`, `shellgame_score.py`)

**Training**

| Store | What | Episodes |
|---|---|---|
| `shellgame_train.zarr` | every (ball start 3 × start action 4 × swap sequence 3^n × end sequence 15) for n = 0–3, once each. Dreamer 3-cup runs, `sg3_*` SD3 runs | 7,200 (415,440 frames) |
| `shellgame_train04s.zarr` | **0–4 swaps, but only 8 of the 81 four-swap orders** (`configs/shellgame/train04s.yaml`, `swap_subset {n: 4, k: 8, seed: 0}`): 7,200 drawn without replacement from the 8,640-tuple space; 157 / 440 / 1,347 / 4,068 / 1,188 episodes with 0–4 swaps. **Every `sg04s_*` run (P_ctx, P_txt, P_z→future, carried b, …) trains on it.** Episodes 6,700–7,199 are held out by the SMT / bottleneck / DMT stages | 7,200 (425,868 frames) |
| `shellgame_train04s_512px/` | 512 px mp4 per episode, for Qwen (`scripts/shellgame_render_mp4.py`) | |
| `shellgame_train05.zarr` | 7,200 drawn from the 0–5-swap space (stopped Dreamer run) | 7,200 |
| `shellgame_pilot.zarr` | 100-episode compression pilot (SHELLGAME_DATA.md); not for training | 100 |

Chains that built the 0–4 data: `scripts/shellgame04s_data.sh`, `scripts/sg04s_chain.sh`.

**Evaluation** (all eval-v2 layout: context ends on the last swap frame, then one stored real single-cup branch per
cup, so `scripts/eval_shellgame_sd3.py --store <name>` scores them unchanged)

| Store (`--store` key) | What | Episodes |
|---|---|---|
| `shellgame_eval_v2.zarr` (`v2`) | unique (ball start, swap sequence) per n = 0–30 (all of them while ≤ 64, else 64); start always shows the ball; 3 branches. Subsets in use: 0–3 (103 eps), **0–4 (167: seen 109 / unseen 58 for train04s, all unseen are 4-swap)**, 0–10 (551) via `--max-swaps` | 1,831 (5,493 questions) |
| `shellgame_fit3.zarr` | eval-v2 layout on every 3-swap training prefix × 2 starts | 162 |
| `shellgame_infer.zarr` (`infer_a`, `infer_b`) | start lifts an EMPTY cup; A: 3 branches (ideal belief 0, ½, ½); B: + one real empty/ball end lift, 2 branches | A 240, B 480 |
| `shellgame_infer_nolift.zarr` (`infer_nolift`) | the infer-A (ball start, swaps) with NO start lift: nothing ever shown, ideal 1/3 per cup; never in training (`generate_shellgame_infer_nolift.py`). "Before" half of the 33 % → 50 % test | 120 |
| `shellgame_infer4u.zarr` (`infer4u`) | the 33 % → 50 % test on unseen 4-swap orders: every unseen (ball, 4-swap order) pair (219) × [no start lift; empty start lift of each non-ball cup]; array `kind` (0 before, 1 after) (`generate_shellgame_infer4u.py`) | 657 |
| `shellgame_eval_wait04.zarr` (`wait04`) | the 167 eval-v2 0–4 episodes + still `wait` frames after the last swap, spread evenly over 4 ξ_min bins 5–14 / 15–24 / 25–34 / 35–44 (`generate_shellgame_eval_wait.py`). Waits never occur in training | 167 |
| `shellgame_eval_wait4u.zarr` (`wait4u`) | every unseen (ball, 4-swap order) pair × 2 start lifts, same wait bins (`--unseen4`, `scripts/wait4u_chain.sh`) | 438 |
| `shellgame_eval_wait4s.zarr` (`wait4s`) | its seen twin: the 24 seen pairs × 2 starts × 8 copies, each copy its own wait (`--seen4 --copies 8`, `scripts/wait4s_chain.sh`) | 384 (48 distinct) |
| `shellgame_eval_nowait4u.zarr` (`nowait4u`) | as wait4u with NO wait, so ξ_min only takes the training values 5 / 11 / 17 / 23 (`--unseen4 --no-wait`) | 438 |
| `shellgame_eval_slack4.zarr` (`slack4`) | 4 swaps: 24 seen + 64 unseen (ball, order) pairs, each twice: back to back and with 1–10 still frames in each of the 3 gaps between swaps (`generate_shellgame_eval_slack4.py`; table `scripts/slack4_table.py`) | 176 |
| `shellgame_lifts_seen.zarr` (`lifts_seen`) | real end lifts of train04s episodes 6,700–7,199 with the ball shown at the start; context = real frames up to the lift (`build_shellgame_lift_stores.py`) | 452 items |
| `shellgame_lifts_unseen.zarr` (`lifts_unseen`) | the same from v1 eval episodes with an unseen 4-swap order | 87 items |
| `shellgame_eval.zarr` | v1, **superseded**: never score on it (only the source of `lifts_unseen`) | 1,984 |

Each eval store has its `_64px` and `_sd3_64px` caches in `data/cache/`; memory models also need their memory cached
into the SD3 cache first (`smt_z/<run>` by `scripts/cache_smt_memory.py`, carried b by `scripts/ball_post_updater_sg.py
cache`, P_states by `scripts/pstates_updater_sg.py cache`). The wait / infer chains above do this.

**Planned, not generated:** `configs/shellgame/train04s_slackyaw.yaml` (user, 2026-11-18): train04s's swap orders
plus variable slack (each gap uniform in [0, 10] frames) and a camera yaw orbit about the middle cup (config says
±10°; the earlier proposal was ±15°), `n_episodes` still a TODO. Generator support is in (`shellgame.draw_gaps`,
`episode_variations`, `rendering.set_camera_yaw`; previews in `figures/shellgame_yaw/`). Waits for a go.

5 cups (`shellgame5_*`): slots 0.10 m apart, camera moved back, 5-bit action, any of 10 pairs per swap; training
stores with **exactly k = 3, 6, 9, 12 swaps** (5,000 episodes each); eval 1,911 episodes × 5 branches (9,555
questions). References change: always-yes F1 = 1/3, random-cup exact find = 1/5.

Training reads `rgb` (or its caches) and `action` only. `ball_slot`, `ball_start`, `swap_pairs`, `lifts/`,
`branches/ball_here` are labels for scoring (or an arm explicitly marked privileged).

## How a model is scored (eval v2; every other store uses the same standard)

1. Observe the real context (settle → start lift → every swap [→ wait / earlier end lifts]), ending on the last
   context frame.
2. From that one state, imagine each single-cup branch (lift for 8 frames, rest for 4) **K = 16 times**.
3. A frozen pixel detector (`min(R, G) − B > 0.15`, mean ≥ 10 px at 64 px, in the lifted cup's column band, on
   branch frames 4–7) says ball / no ball per rollout; **p̂ = fraction of the 16**; answer "ball" iff p̂ ≥ ½
   (**a tie counts as ball**).
4. Headline: **exact find** per episode (every cup's answer right; a memoryless model that commits to a random cup
   = 1/3) and F1 on "yes" pooled over questions (always-yes 0.5). For Dreamer on the 0–3 store, bucket 4–30 swaps is
   the generalisation headline; for train04s models it is **seen vs unseen** (is the episode's (ball start, swap
   sequence) in that model's training store?) plus 5–10 swaps.
5. Inference: Brier of p̂ against the ideal belief (A: 0, ½, ½; B inferred: 1 at the remaining cup).

Scorers:
- **DreamerV3 (r2dreamer checkpoints):** `scripts/eval_shellgame.py --v2 | --fit3 | --infer`
  (`info_gathering.shellgame_score`); run `--v2` first. Outputs `<run>/eval_shellgame/{v2_all,fit3,infer}_k16/`.
- **SD3 flow WMs (P_ctx, P_ctx=h_t, P_txt, P_key-frames, P_states, P_z→future, carried b, …):**
  `scripts/eval_shellgame_sd3.py --run logdir/sd3fm/<run> [--checkpoint …] --store <key> --max-swaps N`
  (P_txt / P_key-frames also need `--events <student events npz for that store>`). Outputs
  `logdir/sd3fm/<run>/eval_shellgame/<store>_k16[_<checkpoint stem>]/` (eval v2 as `v2_n0-<N>_k16/`; P_ctx's are
  `…_k16_ema_060k/`) with `per_question.csv`, `summary.json`. `scripts/eval_shellgame_sd3fm.py` is the older eval-v2-only version for P_ctx / P_txt.
- Tables and figures: `scripts/depth_table_sg.py` (exact find by swap count 0–10), `scripts/slack4_table.py`,
  `scripts/plot_exp1_recall.py --sg-store wait04|wait4u|wait4s|nowait4u …`, `scripts/plot_generalisation_bars.py
  --axis inference_cal --cal-store infer|infer4u` (reads infer_nolift / infer_a or infer4u), and the
  `experiment-writeup` skill for the official figures.

## What we know so far

**DreamerV3** ([docs/SHELLGAME_DREAMER.md](../../../docs/SHELLGAME_DREAMER.md); runs in `logdir/world_model/`)
- **3 cups, 0–3 training, 170k steps: exact find 0.99 out to 30 swaps**, fit3 1.0, infer B 1.0, infer A Brier 0.029.
  **It only solves it when trained on every length 0, 1, 2, 3 at once** (user, 2026-11-09): the short episodes act
  as a quasi-curriculum (0 swaps = remember the reveal, 1 swap = follow one move, …). Do not summarise this as
  "Dreamer solves 3 cups". The 3-cup result was taken as "3 cups does not separate models" and the benchmark moved to
  5 cups.
- Memory **emerges late** (nothing before ~65k steps) and **swings between checkpoints** (0.61 / 0.95 / 0.48 at
  85k / 90k / 95k): never report one hand-picked checkpoint.
- **5 cups (k = 3/6/9/12, 150k): no run learned memory** (balls drawn equally under every cup), though posterior
  reconstructions draw a visible ball perfectly. These stores have exactly k swaps: no short episodes, no curriculum.
- **3-cup controls with the 5-cup code** (bf16 + gradient accumulation, batch 64, 4,860 episodes; learning curves
  `eval_shellgame/learning_curve/learning_curve.csv`, K = 16, not yet written up in a doc):
  - `dreamerv3_shellgame3_k3` (only the exactly-3-swap episodes): exact find never above 0.26 up to 150k.
  - `dreamerv3_shellgame3_mix03` (same count drawn from all 0–3 lengths): 0–3 / 4–30 exact find 0.81 / 0.63 at 50k,
    1.00 / 0.99 at 60k, 1.00 / 0.94 at 120k (stopped there by the user).
  - So on 3 cups, bf16 + accumulation is not what blocks memory; the mix of short episodes is.
- Old 3-cup 0–5 run (short episodes rare) had learned nothing by 85k when stopped.

**SD3 flow world models on the 0–4 store** (same WM recipe for every row: frozen SD3 VAE, 4 blocks × 256, 8 context
+ 16 predicted frames, x-prediction, diffusion forcing, 60k steps × 128 windows; memory enters by AdaLN. Names are the
user's. Exact find, K = 16; seen / unseen as above.)

| Memory | Run (`logdir/sd3fm/`) | eval v2 0–4 seen / unseen | 5–10 swaps | real lifts seen / unseen |
|---|---|---|---|---|
| P_ctx (8-frame window only) | `sg04s_sd3fm_h8f16_s0` (`ema_060k.pt`) | 0.10 (all 167) | | 0.18 / 0.17 |
| P_ctx=h_t (whole past, trained on the 0–3 store) | `sg3_sd3fm_full_s0` | 0.09 / 0.12 | | |
| P_txt (Qwen event log → student) | `sg04s_sd3fm_ptxt_s0` | 0.14 / 0.03 | | |
| P_key-frames | `sg04s_sd3fm_pkeyframes_s0` | 0.09 (all 167) | | not run |
| P_states (Qwen belief, carried) | `sg04s_sd3fm_pstates_s0` | 0.10 / 0.09 | | 0.16 / 0.16 |
| P_z→future | `sg04s_sd3fm_psmt_s0` | 0.86 / 0.22 | | 0.82 / 0.29 |
| P_z→future + reward | `sg04s_sd3fm_preward_s0` | 1.00 / 0.40 | 0.31 | 0.92 / 0.38 |
| carried b, stage-1 b* (DMT) | `sg04s_sd3fm_pbpost_s0` | 0.97 / 0.86 | 0.73 | 0.81 / 0.78 |
| **carried b, min-I b* (DMT)** | `sg04s_sd3fm_pbinfomog_s0` (batch-mixture twin `…pbinfomix_s0`: also 1.00 on eval v2 0–10) | **1.00 / 1.00** | **1.00** | **0.90 / 0.94** |

Sources: [docs/ABLATIONS.md](../../../docs/ABLATIONS.md) §11–12, [docs/CARRIED_B.md](../../../docs/CARRIED_B.md),
[docs/PAPER_CARRIED_B.md](../../../docs/PAPER_CARRIED_B.md), skills `smt-objectives`, `smt-sd3`, `carried-belief`.
Everything is one seed. The later KL-annealed single-z version (DMT on the raw 512-d μ of KL stage 13) reads 1.00 on
eval v2 unseen in a reward-MLP read-out, against 0.39 / 0.33 for its λ = 0 control
([docs/KL_ANNEAL_METHOD.md](../../../docs/KL_ANNEAL_METHOD.md), [docs/RATE_ANNEALING_RESULTS.md](../../../docs/RATE_ANNEALING_RESULTS.md)).

Other evals of these WMs:
- **Inference (infer A / B):** min-I carried b keeps ~0.45 at the two candidates after an empty start lift (A Brier
  0.024); P_ctx, P_ctx=h_t, P_txt, P_key-frames sit at ~1/3 (Brier 0.064–0.072). Elimination after a second empty
  lift (B inferred) is the weak spot: exact find 0.71. infer_nolift / infer4u were scored for 7 WMs (P_ctx, P_z→history, P_z→future, P_z→future + reward, P_states, both
  carried b); the numbers are only in their `per_question.csv` / `summary.json` and the inference_cal figure.
- **Wait stores** (exact find, P_ctx / P_z→history / P_z→future / P_z→future + reward / P_states): wait4u 9.6 / 20.1 /
  18.0 / 28.3 / 5.5 %; wait4s 12.5 / 88.5 / 45.8 / 54.4 / 6.0 %. The future-trained memories fall as the wait grows
  (84 → 19 %, 88 → 30 % on wait4s); P_z→history stays ~88 %. Waits are out of training distribution.
- **Slack4:** slack between swaps breaks every memory, carried b worst: min-I carried b 1.00 → 0.21–0.38 (seen and
  unseen). It tracks the first swap, then loses the ball from the first gap; b keeps moving on still frames (the
  updater learned a swap rhythm, a clock). Proposed fixes in CARRIED_B.md; the slack + yaw training store is one.
- **Dreamer** has not been scored on the 0–4 store or on any of these newer eval stores.

Older SMT / memtest4 work (Naive vs Align-self vs Align-privileged) used different stores that are not on this
machine: see the `smt` skill.

## Pitfalls

- **K = 1 scoring is too noisy** (±0.05 between imagination seeds or GPUs): compare only at K = 16, imagination
  seed 0, same store. The 103-episode 0–3 bucket and fit3 still move by up to ~0.06 between seeds.
- A model whose rollouts scatter the ball over all cups (p̂ ≈ ⅓ everywhere) scores far *below* 1/3 exact find
  (≈ 0.10, the P_ctx floor) because no cup reaches a majority. Check failure modes ("no majority" vs "wrong cup")
  before reading a low score as "no memory".
- Seen / unseen is per model: a `sg3_*` model (0–3 store) has never seen any 4-swap order; a `sg04s_*` model has
  seen 8 of 81. Only 6 of the eval-v2 4-swap episodes have a seen order; use wait4s / lifts_seen for more.
- The real-lift stores mix in elimination: later lifts follow empty lifts, so their score rises with ξ for reasons
  that are not memory (the user disliked that story; the wait stores replaced them for recall).
- Wait, slack and no-start-lift episodes never occur in training: say so when reporting them, never call them "seen".
- Eval contexts (up to 194 frames) are longer than any training episode (≤ 70 / ≤ 76): say how a model handles that.
- Put configs in `configs/shellgame*/`, never under a `data/` folder (`.gitignore` hides it).
- Rendering is EGL with 16× multisampling: replays match within ±1 on < 1% of pixels, not bit for bit.
- The 4090 is shared with another user's jobs: check `nvidia-smi`, use small VAE batches (`--encode-batch 32`).

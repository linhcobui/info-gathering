---
name: smt-sd3
description: P_z→future (formerly P_SMT; for the other objectives and fine-tuning see the smt-objectives skill), the SMT-pretrained one-token memory for the SD3-VAE flow-matching world model (H4, "SMT for SD3", smt_sd3, smt_z, psmt). Covers stage 1 SMT pretraining on SD3 latents (whole-episode bidirectional teacher → one 512-d z, paired causal target head over every future latent, live-target posterior, uniformity 0.1 (1e-3 collapsed), no prior, RoPE); the frozen teacher z cached into the latent-cache zarr as smt_z/<run>; stage 2 MemoryAdaLNWM via train_sd3fm.py --memory-key; the ball-cup probe; runs and results on the shell game 0–4 and the all-red cube-drawer (v3red, k=5), and pitfalls (memory collapse). Points to the later work that reuses this code (carried b, KL annealing, rate.py estimators, OGBar). Use when training, caching, probing, evaluating, explaining or changing P_SMT / the SMT memory for any SD3 flow WM, or when writing up H4.
---

# P_z→future (first called P_SMT): SMT pretraining of a one-token memory for the SD3 flow WM (H4)

**Name (user, 2026-11-17): P_z→future** in every figure, table and write-up. Run and file names keep `psmt` / `smt_sd3`.

Design and run log: [docs/ABLATIONS.md](../../../docs/ABLATIONS.md) §11. The WM it feeds is in the sd3fm skill. Older
SMT models (smt_prelim / smt_phase1 on R2-Dreamer embeddings, memtest4) are in the smt skill. That code is reused
here but is a different model.

**H4 (user).** Compressing history into a latent with SMT pretraining for future prediction helps *sufficiency* (z
holds what the future needs) but not *minimality* (z also keeps what does not generalise). The user **expects P_SMT
to fail to generalise**, so that is not a bug.

## Later work built on this model (pointers only; read those docs, don't repeat them here)

The same `SmtSD3` / `train_smt_sd3.py` / `cache_smt_memory.py` code is the base of everything below. Names are the
user's: **DMT** (DAgger Memory Training) for training the carried updater, never "BPTT".

| What | Where |
|---|---|
| Other stage-1 objectives (history, both, reward head, VLM triplet, oracle controls) and IMPRINT-style fine-tuning | smt-objectives skill |
| Carried 8-d b (2026-11-20/21): squeeze z into b through the frozen decoder (KL), then min I(h; b), then carry b with DMT; WM eval v2 1.00 at 0–10 swaps | [docs/CARRIED_B.md](../../../docs/CARRIED_B.md), paper draft [docs/PAPER_CARRIED_B.md](../../../docs/PAPER_CARRIED_B.md) |
| Rate / KL annealing of the 512-d z itself (`--memory gauss --rate kl --lam-mode stairs --adapter --save-stages`), then DMT on the cached belief centre mu (2026-12-01 → 04) | carried-belief skill (the recipe); [docs/KL_ANNEAL_METHOD.md](../../../docs/KL_ANNEAL_METHOD.md), [docs/RATE_ANNEALING_RESULTS.md](../../../docs/RATE_ANNEALING_RESULTS.md), [docs/RATE_ANNEALING_PROTOCOL.md](../../../docs/RATE_ANNEALING_PROTOCOL.md) |
| Batch estimators of I(h; z) (`rate_det`, `rate_mc`, `rate_kl`, `channel_info`) | `src/world_model/models/smt_sd3/rate.py`; tested on synthetic data in [docs/RATE_ESTIMATOR_CHECKS.md](../../../docs/RATE_ESTIMATOR_CHECKS.md) (no bug found) |
| Frameskip k = 5 over every phase (`--phase-cache <full-frame cache> --phase-store <store>`, `PhaseAnchors` in `data.py`) | carried-belief skill; rule: k = 5 runs must sample every phase, not only frames 0, 5, 10, … |
| OGBar SMT runs (`ogv4k5_*`, `ogv5*` in `logdir/smt_sd3/`) | ogbar skill, [docs/OGBAR_B_OBJECTIVE.md](../../../docs/OGBAR_B_OBJECTIVE.md) |

`smt_z/` in a latent cache is now a general memory folder: besides SMT teacher z it holds carried codes
(`bpost_*`, `ra_*`) and the P_states belief (`pstates_qwen24_s0`). `train_sd3fm.py --memory-key` takes any (N, d)
array there.

## Design decisions (user, 2026-11-17, all fixed)

- **Base recipe.** The ALL3 Naive SMT recipe (docs/ALL3_RESULTS.md, no alignment term). Naive's own head was a binary
  "ball revealed" logit and it used uniformity at 1e-3. Neither is kept.
- **Inputs.** SD3-VAE latents (16 × 8 × 8 → 1,024), standardised per channel with train stats.
- **Windows.** The encoder and decoder windows cover the longest training episode, W. A history or future shorter
  than W is **padded and masked**: left-padded for the teacher, right-padded for the head.
- **Memory.** z is **one token of 512**, RMS-normalised.
- **Target head.** Predicts **every future latent** to the episode end, with the future fed causally (paired layout,
  docs/WINDOW60.md).
- **Losses.** No prior (the flow WM never imagines z). Uniformity was off at first (user), but `sg04s_smt_s0` collapsed,
  so it went back to Naive's 1e-3 (user, 2026-11-17), which **also collapsed**. Every working run of this
  recipe (deterministic z, no rate term) uses **`--coef-unif 0.1`** from step 0. The script default is still 1e-3, so
  pass it. (Later recipes differ: the KL anneal ramps uniformity to 0 with `--unif-ramp`; some OGBar runs use 0.)
- **Temporal position.** RoPE: offsets only, invariant to how far into the episode a frame is.
- **Stage 2.** The SMT is **frozen** and z comes from the **teacher**, cached in the zarr.
- **Order.** Shell game 0–4 first (done 2026-11-17), then v3red (done 2026-11-24 at frameskip 5, see Runs).

## Stage 1 model: `src/world_model/models/smt_sd3/model.py` (`SmtSD3`)

Symbols:
- x_s = standardised latent of frame s;
- a_s = action taken AT frame s (it produces x_{s+1});
- W = the longest training episode (shell game 0–4: 76; v3red: 1,884 raw frames, 377 steps at frameskip 5).

| Part | What it does |
|---|---|
| Teacher | Bidirectional x_transformers Encoder (d 512, 8 heads, depth 8, rotary, RMSNorm, flash). Input: frames 0..t, token_s = embed(x_s) + act(a_{s−1}), left-padded to W and masked, plus 1 learned register at the end (never masked). Output: z_t = normalize_mem(register). Reuses `smt_prelim/teacher.py` `TeacherEncoder.tokens` |
| Target head | Causal Decoder (depth 4) over [z_t ; u_0 … u_{W−1}], u_j = MLP([x_{t+j} ; a_{t+j}]). Output at u_j → Linear → x̂_{t+j+1}. Targets past the episode end are masked |
| Posterior | Encoder (depth 8) over [z_t ; Linear([x_{t+1} ; a_t])] → token 0 → normalize_mem. Target = teacher z_{t+1}, **live** |
| Loss | decoder MSE (per standardised latent number; mean over an anchor's valid future frames, then over anchors) + post MSE + 1e-3 × uniformity (SMT's log mean exp(−2‖u_i − u_j‖²) over the unit-normalised z_t of ≤ 512 batch anchors; reaches the teacher only) |

What each prediction sees (z_t already summarises x_0..x_t):
- x_{t+1} ← z_t, (x_t, a_t);
- x_{t+2} ← z_t, (x_t, a_t), (x_{t+1}, a_{t+1});
- in general x_{t+j+1} ← z_t, (x, a) of frames t..t+j.

A frame is never an input to its own prediction.

`memory_all_frames(latents, action)` gives z_t for every t of one episode. A prefix longer than W is encoded whole:
rotary is relative, but that is length extrapolation. `smt_from_checkpoint(path)` loads a run.
65.4 M parameters at the defaults.

## Pipeline

1. **Train stage 1.** `scripts/train_smt_sd3.py --cache <sd3 cache> --run-name <run> [--holdout-last N |
   --monitor-episodes a:b]`, writing to `logdir/smt_sd3/<run>/`.
   - Optimiser as Naive: AdamW 3e-4, betas (0.9, 0.95), wd 1e-2, clip 1, bf16, 500 warm-up, batch 128 anchors
     (episode, t) uniform over frames, 20k steps, no EMA.
   - Output files: `latest.pt` at every validation, `final.pt` at the end, plus `config.json`, `training.jsonl` and
     `validation.jsonl`.
   - Validation metrics, every 1,000 steps, prefixed `val/` or `fit/`:
     - `decoder` vs `decoder_copy_baseline` (repeat x_{t+j});
     - `post` and `post_r2`;
     - `teacher_step_change`;
     - `z_spread` (variance of z across anchors);
     - `memory_gain` (decoder MSE with another anchor's z minus with its own; > 0 = z is used).
2. **Cache z.** `scripts/cache_smt_memory.py --run logdir/smt_sd3/<run> --cache <train cache> <eval cache>`.
   - Writes `smt_z/<run>` (N, 512) fp16 into each latent-cache zarr, row-aligned with `latents`. z_t = the teacher
     over frames 0..t of its episode only.
   - The attrs record run, step, commit, `frames_beyond_train_window` and `check_max_abs_diff` (a random-frame
     recompute; ≈ 1e-3 is bf16 rounding).
   - Use `--overwrite` to replace an existing array. On the 3060 Ti keep `--ends-per-call` small (default 4).
   - A z cached in a frameskip-5 cache (`*_k5_*`) is copied out to every raw frame of the 20 Hz cache with
     `scripts/expand_k5_memory.py --k5 <k5 cache> --raw <raw cache> --key smt_z/<run>` before a raw-frame WM can read
     it (as in `scripts/dc_preward_chain.sh`).
   - Device defaults: `train_smt_sd3.py`, `cache_smt_memory.py` and `smt_sd3_probe.py` all default to `cuda:1`, which
     is the 3060 Ti (8 GB) on this machine; the 4090 is `cuda:0`.
3. **Probe.** `scripts/smt_sd3_probe.py --key smt_z/<run> --device cuda:1` (shell game). Linear + MLP probes, both fitted on the GPU (sklearn took > 12 min on the shared CPU). The ball is only non-linearly readable, so report the MLP.
   - A logistic regression from z to the ball cup, fitted on train episodes 0–6,699 (privileged `ball_slot`,
     evaluation only).
   - Scored on monitor frames, and on eval v2 at the last context frame by swap count 0–30, with 4 swaps split into
     seen and unseen orders.
   - Output: `figures/smt_probe/<run>/` (CSV, summary.json, png). The CSV also holds a "start cup" reference.
4. **Train stage 2.** `scripts/train_sd3fm.py --cache <cache> --memory-key smt_z/<run> --run-name <wm run> ...`.
   - The WM is `MemoryAdaLNWM` (memory_dim = z dim), trained from scratch. Each window's memory is the row of its
     **last context frame** (`window_memory`).
   - Recipe = that environment's P_txt: shell game 60k × 128 windows, RoPE, `--batch-size 128`.
   - `config.json["memory"]` stores the key and its source attrs.
5. **Eval stage 2.** The standard score (the one in the axes evals, `eval_shellgame/v2_n0-4_k16`) is
   `scripts/eval_shellgame_sd3.py --run logdir/sd3fm/<wm run> --store v2 --max-swaps 4` (also `--store wait04 / infer_a /
   infer_b`, each needing `smt_z` cached in that store's latent cache). The older `scripts/eval_shellgame_sd3fm.py` also works.
   - It reads the same key from the eval cache and exits if that cache's z comes from a different SMT run or step.
   - v3red: `scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/<wm run>` reads a frozen `memory` run
     through AdaLN (path added 2026-11-24; `--first 0 --last 249` / `--first 250 --last 499` for the seen splits).

Tests: `tests/test_smt_sd3.py` (15) cover:
- window / shift invariance;
- the teacher seeing only its prefix;
- head causality;
- padding never scored;
- per-term gradient attribution;
- `memory_all_frames` == the teacher on each prefix;
- the WM memory index = last context frame;
- the history head (sees only z; targets and gradients; both heads share z);
- the fine-tune memory (no leak, gradients);
- the reward head (causal, targets, gradients, focal loss, separate trunk).

Run them after any change to the model.

## Runs

| Run | What | Status / result |
|---|---|---|
| `sg04s_smt_s0` (**deleted** 2026-11-17, user) | stage 1, shell game 0–4 (`shellgame_train04s_sd3_64px`), W 76, monitor episodes 6,700–7,199 (no held-out split, as sg04s P_txt) | Launched 2026-11-17 11:44 on the 4090 (`scripts/psmt_swap_launch.sh`), ~1,290 anchors/s, ~35 min. **z collapsed**: from ≤ 7k steps, `z_spread` ≈ 7e-8 and `memory_gain` ≈ 0, while decoder 0.003 vs copy 0.115 (see Pitfalls) |
| `logdir/smt_sd3/sg04s_smt_unif_s0` | stage 1 as above + uniformity 1e-3 | **still collapsed** (z spread 1e-6, memory gain 0 at 1k/2k; uniformity loss ≈ 0 = all z equal); stopped at 8k (user) |
| `logdir/smt_sd3/sg04s_smt_unif0p1_s0` | stage 1 + uniformity **0.1** from step 0 (OGBar TENET weight) | **done** 2026-11-17: no collapse (z spread 0.9996, memory gain +0.001–0.003, decoder 0.0021 vs copy 0.115). z cached as `smt_z/sg04s_smt_unif0p1_s0` (train + eval v2). Probe (eval v2, last context frame): MLP 1.00 at 0–3 swaps and on seen 4-swap orders; 0.43 on unseen 4-swap orders; 0.36 at 5–30 swaps. Linear: 1.00/1.00/0.41/0.47 at 0–3. **H4 as predicted.** Full table: docs/ABLATIONS.md §11 |
| `logdir/sd3fm/sg04s_sd3fm_psmt_s0` | stage 2 WM on `smt_z/sg04s_smt_unif0p1_s0`, 60k × 128 windows, RoPE, from scratch | **done** 2026-11-17. Eval v2 0–4: F1 0.69, exact 0.64. Exact by swaps 1.00/0.67/0.81/0.89/0.30; 4-swap seen 1.00 (6 eps) vs unseen 0.22 (58). P_ctx / P_txt score 0.10 exact. H4 as predicted (docs/ABLATIONS.md §11). Chain `scripts/psmt_sg04s_chain.sh` → eval v2 0–4 K 16 (`scripts/eval_shellgame_sd3.py`, out `eval_shellgame/v2_n0-4_k16`) |
| `logdir/smt_sd3/dcv3red_k5_smt_unif0p1_s0` | stage 1 on v3red at frameskip 5 (`data/cache/drawercube_v3red_k5_sd3_64px.zarr`, W 377, action 25-d = 5 concatenated), held-out last 500 eps, uniformity 0.1, no reward (the cache has none), batch 32, activation checkpointing, 20k steps on the 3060 Ti | **done** 2026-11-24 (`scripts/dc_preward_chain.sh`). Final validation: decoder 0.0076 vs copy 0.163, z spread 0.97 (no collapse), but **memory gain 7e-6 (z barely used)**. Slot-occupancy probe from z at the end of the hidden period (`scripts/probe_suff_dc.py`, training eps): slot acc 0.78 / exact 0.41 vs a memoryless frame probe 0.64 / 0.27. The later cube-drawer sufficiency runs `dcv3red_k5_smt_a4k20_w{0,30}_s0` (20-frame decoder chunk, OGBar A4 recipe) reach probe exact 0.89 / 1.00; no WM was trained on them. z cached in the k5 cache and expanded to `drawercube_v3red_train_sd3_64px.zarr` |
| `logdir/sd3fm/dcv3red_sd3fm_preward_s0` | stage 2 WM on that z, P_ctx's v3red recipe (200k × 128 windows, `--grad-accum 2`, 3060 Ti) | **done**. Recall CSVs `figures/drawercube_recall/{,seen/,seen_b/}recall_v3red_dcv3red_sd3fm_preward_s0.csv`. Mean whole-drawer exact (`drawer_acc`, held-out 4500–4999): **0.21**, below P_ctx (0.27), with 19.5 % unreadable draws (P_ctx 3.9 %); seen 0–249 / 250–499: 0.24 / 0.26. Not in any doc; the drawercube skill holds the same numbers and the full recall table. Figures and that skill call it **P_z→future+reward** (the cube-drawer has no reward array, "the name is kept", `scripts/dc_preward_chain.sh`), although stage 1 had no reward head |

**Result 2026-11-17** (`sg04s_smt_unif0p1_s0`, 20k steps × 128 anchors): no collapse (z spread 0.9996, uniformity −3.87), decoder 0.0021 vs copy 0.115, memory gain +0.00125, post R² 0.999. Linear probe of the ball cup from teacher z (logistic regression fitted on 150k frames of train episodes 0–6,699; eval v2 at the last context frame): train frames 0.76; eval 0 / 1 / 2 / 3 / 4 swaps = 1.00 / 1.00 / 0.41 / 0.47 / 0.28 (n = 3 / 9 / 27 / 64 / 64); 4 swaps seen 0.67 (n 6) / unseen 0.24 (n 58); 5–30 swaps 0.31 (chance 1/3; 'guess the start cup' is at the same level). So z is used but does not hold the ball beyond one swap, even on trained swap counts: a sufficiency failure, not only a generalisation one. Figure `figures/smt_probe/sg04s_smt_unif0p1_s0/probe_by_swaps.png`.


Smoke (3060 Ti, 200 steps): 358 anchors/s, 6.7 GB peak.

## Pitfalls

- **Memory collapse without uniformity.** With every future frame fed to the head (paired layout), almost all of the
  decoder loss can be met by copying / extrapolating the fed frames. A constant z also satisfies the live posterior
  loss trivially. sg04s_smt_s0 ended with the same z for every anchor.
  - This is a sufficiency failure (z holds nothing), not the generalisation failure H4 predicts. Say so when writing
    it up; don't present it as "fails to generalise".
  - `post_r2` and `teacher_step_change` are divided by z's variance across anchors, so they are meaningless once z
    is constant (huge negative R²). Read `z_spread` and `memory_gain` first.
  - Uniformity has **zero gradient once all z are equal**, and collapse happens within ~100 steps, so a weak
    weight cannot rescue it: 1e-3 still collapsed (`sg04s_smt_unif_s0`). **0.1 from step 0 works** (z spread 0.99);
    it is the setting of every later deterministic-z run here.
  - Why Naive never collapsed: its uniformity was on, and its head predicted a reward ("ball revealed") that the fed
    frames cannot give, so z had to carry the ball. OGBar-SMT runs 1–3 did collapse without uniformity
    (docs/OGBAR_TENET.md).
- **Teacher sees the episode start.** RoPE removes absolute position from the code, but a whole-prefix teacher can
  still count frames from content.
- **Eval v2 episodes are longer than training.** 0–4 swaps fit in W = 76 (context ≤ 38 frames); 5–30 swaps go up to
  194 frames. The probe's > 4-swap points therefore mix swap generalisation with length extrapolation.
- **v3red is expensive.** At raw frames W = 1,884 (two teacher passes plus one head pass over ~1,885 tokens per
  anchor). The run that was made used frameskip 5 (W 377) with batch 32 and `--checkpoint-activations` on the 3060 Ti.
  Size any new run with a smoke run first.
- **No-reward cube-drawer z is unused.** On v3red z had memory gain ≈ 0 and the WM on it scored below P_ctx. Likely
  cause (the same diagnosis as on OGBar): the decoder sees the future frames, so it needs z only at the drawer opening.
  What made z future-sufficient there (on training eps) was a 20-frame decoder chunk (`--dec-chunk 20`; w0 run), not the
  plain recipe.
- **The latent cache zarr is modified in place** (`smt_z/...`). Never write smoke runs into the real caches; use a
  copy in the scratchpad.
- **No launch without an explicit go** from the user (stage 1 or stage 2).

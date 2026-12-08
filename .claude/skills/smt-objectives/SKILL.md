---
name: smt-objectives
description: SMT memory with new pretraining objectives and fine-tuning for the SD3-VAE flow-matching world model (H4) — P_z→future (predict future), P_z→history (reconstruct past from z alone), both heads on one z, P_z→future+reward (reward head; focal and separate-trunk variants), the VLM triplet loss and its oracle / align + uniformity controls, and IMPRINT-style fine-tuning of the SMT teacher with the WM (posterior version vs teacher-only), with every run, result, figure, script and pitfall from 2026-11-17/20 on the shell game 0–4, plus pointers to what was built on top (carried b with DMT, KL annealing). Use when training, fine-tuning, evaluating, plotting, comparing or explaining any SMT-memory variant (target future / history / both / reward / triplet, frozen or fine-tuned), the real-lift seen/unseen recall stores, or when writing up H4.
---

# SMT + new objectives (H4), shell game 0–4

Base pipeline and stage-1 model details: the smt-sd3 skill. Design log with all tables: docs/ABLATIONS.md §11. Names are
the user's (skill memory `wm-memory-taxonomy`). Never launch training without the user's explicit go.

**H4 (user).** SMT pretraining for future prediction gives sufficiency (z holds what trained sequences need), not
minimality (no generalisation to unseen swap orders). Every result below agrees with it.

**What fixed unseen orders came after this skill's runs** (pointers; details live there):
- Carried 8-d b (2026-11-20/21): squeeze P_z→future+reward's z into b, minimise I(h; b), carry b frame by frame with
  **DMT** (DAgger Memory Training; never call it BPTT) → WM eval v2 1.00 at 0–10 swaps.
  [docs/CARRIED_B.md](../../../docs/CARRIED_B.md), [docs/PAPER_CARRIED_B.md](../../../docs/PAPER_CARRIED_B.md).
- KL annealing of the 512-d z itself, starting from `sg04s_smt_reward_unif0p1_s0` (called R0 there), then DMT on the
  cached belief centre mu (2026-12-01 → 04): carried-belief skill, [docs/KL_ANNEAL_METHOD.md](../../../docs/KL_ANNEAL_METHOD.md).
- The full list of later work on this code is in the smt-sd3 skill ("Later work built on this model").

## Names (user, 2026-11-17)

- **P_z→future** (first called P_SMT, then P_future): orange `#ff9500`.
- **P_z→history:** magenta `INTERESTING[4]`.
- **Both heads:** teal `INTERESTING[3]`, placeholder label P_z→history+future (the user hasn't named it).
- **Fine-tuned versions:** "+ft (posterior)" dotted / "+ft (teacher)" dashed, in the parent's colour. Placeholder
  labels.
- Only one blue per figure (P_ctx=h_t).

## Model (src/world_model/models/smt_sd3/model.py, `SmtSD3(target=...)`)

Shared by every variant:
- One 512-d memory token z_t, from a bidirectional **teacher** over frames 0..t (left-padded to W = 76 and masked;
  RoPE, no QK-norm).
- **Posterior** f_post(z_t, x_{t+1}, a_t) → z_{t+1}. Its loss MSE(f_post, teacher z_{t+1}) is live on BOTH sides (as
  upstream SMT with `detach_rnn=False`; upstream has no one-sided option).
- **Uniformity:** SMT's Gaussian-potential loss on z_t.
- **Stage 1:** 20k steps × 128 anchors, AdamW 3e-4, ~40 min on the 4090.

| `--target` | Head | Sees |
|---|---|---|
| `future` (P_z→future) | causal decoder over [z_t ; (x_{t+j}, a_{t+j})], predicts x_{t+j+1} to the episode end | z + future frames and actions fed causally |
| `history` (P_z→history) | bidirectional encoder over [z_t ; learned query per "k frames back"], predicts x_{t−k} for k ≤ t | **z only** (no frames, no actions) |
| `both` | both heads on the same z (history head has its own output Linear `hist_out`), losses summed 1:1 | as above |

Stage 1: `scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --target T --coef-unif 0.1
--monitor-episodes 6700:7200`.

## Collapse (must know)

- **Uniformity 0 or 1e-3 → z collapses** within ~100 steps: the same z for every anchor (`z_spread` ~1e-7,
  `memory_gain` 0).
- Uniformity has **zero gradient once all z are equal**, so a weak weight can't rescue it. **0.1 from step 0 works**
  (z_spread 0.99).
- Read `z_spread` and `memory_gain` first. `post_r2` is meaningless when z is constant.

## Stage 2

**Frozen.**
1. `scripts/cache_smt_memory.py` writes `smt_z/<smt run>` into each latent-cache zarr: the train, eval_v2, wait04 and
   old-eval (`shellgame_eval`) caches. Then `scripts/build_shellgame_lift_stores.py` rebuilds the lift stores, which
   copy every `smt_z` array.
2. `train_sd3fm.py --memory-key smt_z/<run>`: `MemoryAdaLNWM`; memory = z at the window's last context frame. 60k ×
   128 windows (= sg04s P_txt recipe), ~1 h on the 4090.

**Fine-tuned (IMPRINT-style, user 2026-11-18).** The teacher plays the role of IMPRINT's memory encoder and trains with
a new WM. Code: `src/world_model/models/smt_sd3/finetune.py`, `SmtFinetuneWM`.
- `train_sd3fm.py --smt-finetune <smt dir> --smt-memory posterior|teacher --coef-post 1 --coef-unif 0.1 --grad-accum
  4`. Without accumulation, 128 windows run out of memory on 8 GB.
- **posterior:** memory of a window ending at frame t+1 = f_post(z_t, x_{t+1}, a_t). x_{t+1} and a_t are that window's
  last context frame and its incoming action, so there's no leak; the flow gradient reaches z_t and the teacher. Plus
  the both-live consistency loss and uniformity.
- **teacher:** memory = teacher z_{t+1}; plus uniformity.
- One AdamW at 1e-4, EMA over everything.
- Speed: ~710–800 windows/s on the 4090 (~2.6–3 h), ~360 on the 3060 Ti (~6 h).

Chains: `scripts/psmt_sg04s_chain.sh`, `phist_sg04s_chain.sh`, `pboth_sg04s_chain.sh`, `smtft_sg04s_chain.sh MODE DEV`,
`smtft_hist_sg04s_chain.sh MODE DEV` (train → evals v2 / lifts_seen / lifts_unseen → plots). Never edit a chain
script while it runs (bash reads it as it goes). Copy it instead.

## Evaluation

- **eval v2 0–4:** `scripts/eval_shellgame_sd3.py --run logdir/sd3fm/<wm> --store v2 --max-swaps 4`. Exact find = all
  3 cups right, ball iff ≥ 8 of 16 rollouts. It handles frozen (`memory`) and fine-tuned (`smt_finetune`) runs.
  - Seen = swap sequence in train04s (109 episodes); unseen = not (58, all 4-swap).
- **Real-trajectory recall stores** (`--store lifts_seen | lifts_unseen`; built by
  `scripts/build_shellgame_lift_stores.py`):
  - Every real end lift becomes 3 single-cup questions; the context is the real frames up to the lift's start.
  - Seen = training episodes 6,700–7,199 with start_shown (452 items). Unseen = old-eval 4-swap episodes with an
    unseen order (87 items).
  - **Lifts after the ball was already shown are dropped:** end sequences don't stop at the ball.
  - Later lifts follow empty lifts, so they can be answered by elimination.
  - ξ_min moves in 6-frame steps (5/11/17/23/29); the unseen groups at 23 and 29 hold only 5–6 episodes.
- **Wait store (`wait04`):** inserted still frames that NO model saw in training. On it, z loses the ball
  (probe 1.00 before the wait, 0.64 after). Don't call it "seen".
- **Probe:** `scripts/smt_sd3_probe.py --key smt_z/<run> --device cuda:1`. Linear and MLP probes (GPU; sklearn was
  too slow), ball cup from z at the eval-v2 context end, by swap count 0–30. The ball is only non-linearly readable:
  report the MLP.
- **Figures:**
  - `scripts/plot_exp1_generalisation.py --exp h4|h4b|h4c|h4ft|h4ft2 --envs dc,sg`. Points aligned (no dodge); 5+
    models wrap the legend to 2 rows.
  - `scripts/plot_exp1_recall.py --exp ... --envs sg --sg-split --sg-lifts --xi-min-range 5,29` (user's "1–25 frames
    after the ball's last move"; ξ counted to the first scored frame).
  - Model sets in `scripts/exp_models.py`.

## Runs and results (shell game 0–4; eval v2 exact find, seen / unseen)

| Model | SMT run (logdir/smt_sd3/) | WM run (logdir/sd3fm/) | Probe MLP: trained / unseen-4 | eval v2 seen / unseen | Real lifts seen / unseen |
|---|---|---|---|---|---|
| P_ctx | – | sg04s_sd3fm_h8f16_s0 | – | 0.10 / 0.10 | – |
| P_ctx=h_t (0–3 data) | – | sg3_sd3fm_full_s0 | – | 0.09 / 0.12 | – |
| **P_z→future** | sg04s_smt_unif0p1_s0 | sg04s_sd3fm_psmt_s0 | 1.00 / 0.43 | **0.86** / 0.22 | 0.82 / 0.29 |
| P_z→history | sg04s_smt_hist_unif0p1_s0 | sg04s_sd3fm_phist_s0 | 1.00 / 0.34 | 0.57 / 0.29 | 0.69 / 0.34 |
| both heads | sg04s_smt_both_unif0p1_s0 | sg04s_sd3fm_pboth_s0 | 1.00 / 0.33 | 0.55 / 0.12 | 0.58 / 0.20 |
| **P_z→future + reward** | sg04s_smt_reward_unif0p1_s0 | sg04s_sd3fm_preward_s0 | 1.00 / 0.38 | **1.00** / **0.40** | 0.92 / 0.38 |
| P_z→future + reward + ft (posterior) | (from future + reward) | sg04s_sd3fm_preward_ft_posterior_s0 | – | 0.98 / 0.31 | 0.94 / 0.32 |
| P_z→future + reward + VLM triplet (frozen) | sg04s_smt_rewardtrip_unif0p1_s0 | sg04s_sd3fm_prewardtrip_s0 | 1.00 / 0.36 | 1.00 / 0.47 | 0.99 / 0.40 |
| P_z→future + reward + VLM triplet + ft (posterior) | sg04s_smt_rewardtrip_unif0p1_s0 | sg04s_sd3fm_prewardtrip_ft_posterior_s0 | 1.00 / 0.36 | 1.00 / 0.24 | 1.00 / 0.38 |
| P_z→future + ft (posterior) | (from future) | sg04s_sd3fm_pfuture_ft_posterior_s0 | – | 0.83 / 0.31 | 0.79 / 0.29 |
| P_z→future + ft (teacher) | (from future) | sg04s_sd3fm_pfuture_ft_teacher_s0 | – | 0.15 / 0.03 | 0.17 / 0.17 |
| P_z→history + ft (posterior) | (from history) | sg04s_sd3fm_phist_ft_posterior_s0 | – | 0.58 / 0.17 | 0.69 / 0.36 |
| oracle control 1, triplet (pos = same action + same reward) | sg04s_smt_rewardtrip_oracle_s0 | sg04s_sd3fm_prewardtrip_oracle_s0 | – | 0.09 / 0.10 | 0.15 / 0.17 |
| oracle control 2, triplet (pos = same action + reward 1) | sg04s_smt_rewardtrip_oracle1_s0 | sg04s_sd3fm_prewardtrip_oracle1_s0 | – / 0.41 | 0.09 / 0.10 | 0.17 / 0.14 |
| oracle-2 labels, align + uniformity | sg04s_smt_rewardalign_oracle2_s0 | sg04s_sd3fm_prewardalign_oracle2_s0 | – / 0.43 | 1.00 / 0.41 | 1.00 / 0.33 |

Collapsed / stopped: `sg04s_smt_s0` (unif 0, deleted), `sg04s_smt_unif_s0` (unif 1e-3, collapsed, stopped at 8k).

Oracle rows (docs/TRIPLETLOSS_TESTS.md §10.2–10.3, 2026-11-20): labels made from privileged reward, so they are
controls, not methods. With the triplet loss both oracle WMs ignore z (= P_ctx); the same labels with align +
uniformity keep the memory but unseen orders stay at the base level. The loss form was not what blocked unseen orders.

Other stage-1 runs on disk without a WM row: `sg04s_smt_reward_unif0p1_s1` / `_s2` (seed replicates of the reward
run, R0 replicates in docs/RATE_ANNEALING_STATUS.md), `sg04s_smt_rewardfocal_unif0p1_s0` and
`sg04s_smt_rewardsep_unif0p1_s0` (see Reward below).

**Reading:**
- Every SMT memory holds the ball for trained sequences (probe 1.00) and is at chance on unseen ones.
- The future objective is what the WM uses best. A history-reconstruction objective (alone or added) makes the WM use
  z worse.
- Fine-tuning with the posterior keeps seen and doesn't fix unseen (differences within the 58-episode CIs).
- Fine-tuning the teacher without the posterior destroys the memory. This is the user's prediction: the posterior
  provides the one-step Markov structure.

## Reward (2026-11-18)

`reward` (N,) uint8 in `data/cache/shellgame_train04s_sd3_64px.zarr` (`scripts/add_shellgame_reward.py`): 1 iff
the ball is visible under a lifted cup. That means frames o+1..o+10 after a lift action at o that covers the ball,
for start and end lifts. 20.9 % of frames; detector-checked (0 mismatches in 300 episodes).

**P_z→future+reward** (`--coef-reward 1`, target future or both): `to_reward` = Linear(d→1) on the SAME future-head
output that predicts x_{t+j+1}. The loss is BCE on r_{t+j+1}, averaged over valid frames. Metrics:
- `reward_reveal_acc`: the target frame comes right after a lift action begins, so the cup is still down and the
  answer must come from z. The majority baseline is about 0.66 (`reward_reveal_frac1` ≈ 0.34).
- `reward_reveal_acc_swapz`: the same, using another anchor's z.

Chain: `scripts/preward_sg04s_chain.sh` → SMT `sg04s_smt_reward_unif0p1_s0`, WM `sg04s_sd3fm_preward_s0`, figures
`--exp h4r`, purple `INTERESTING[2]`.

Reward-head follow-ups (2026-11-19, no WM trained on them):
- **Reading the reward without a WM** (`scripts/eval_shellgame_reward_head.py`): the in-decoder Linear reward head
  gets only 0.33 exact on 0–3 swaps, while the WM on the same z gets 1.00. An MLP reader f(z_t, o_t, a_t) → r_{t+1}
  (`scripts/reward_mlp_probe.py`; o_t = the frame, a_t = the action) gets 1.00 on 0–3 swaps and seen 4-swap orders,
  0.24 on unseen ones. So z holds the ball for seen sequences; the shared-trunk Linear head was the bottleneck.
  For carried codes it needs `--eval-from-cache`.
- **Focal loss** (`--reward-loss focal`, `sg04s_smt_rewardfocal_unif0p1_s0`): **worse**. The head went constant
  (p = 0.44) and z lost the ball (MLP probe 0.65). Half of the training episodes hide the start, so the first-lift
  reward there cannot be predicted, and focal loss up-weights exactly those frames.
- **Separate reward trunk** (`--reward-trunk separate`, `sg04s_smt_rewardsep_unif0p1_s0`): done; its outputs
  (`eval_reward_head_v2_n0-8/`, `reward_mlp_probe/` in the run folder) are not written up anywhere.
- Other reward types: `--reward-loss mse` with `--reward-key` (real-valued reward, used for the OGBar tilt reward;
  ogbar skill).

## VLM triplet loss (built and run 2026-11-19/20)

Proposal, test rule and every result: docs/TRIPLETLOSS_TESTS.md (the one doc for tests). Tests are found with the
reward-entropy label and start at the dip in g; Qwen3.5-9B judges pairs of test clips
(`scripts/triplet_vlm_pairs_sg.py`, routed by latent distance via `scripts/triplet_vlm_route_chain.sh`; how to run Qwen:
vllm-qwen skill); margin = VLM confidence. Stage 1 flag: `train_smt_sd3.py --triplets <triplets.json> --coef-trip 1`.
Chain `scripts/ptrip_sg04s_chain.sh`; oracle controls `scripts/ptrip_oracle_sg04s_chain.sh`; align + uniformity
`--align-labels` via `scripts/palign_oracle2_sg04s_chain.sh`. Result: z gets shaped (held-out triplets ordered
0.67 → 0.84) but unseen orders don't move (table above); posterior fine-tuning erases the triplet structure.

## Open ideas (not built)

- **One-sided consistency:** stopgrad on z_{t+1}, pulling earlier memories toward later ones so a reveal's credit
  flows back to the swaps. The user later chose both-live with the WM reading f_post(z_t, ·) instead.
- Narrower decoder for P_z→future on the shell game. The flags now exist (`--dec-d` = future-head width, `--dec-mem` =
  number of z tokens in it) and were used on OGBar (`*_fpd128l2k8_*` runs), not on the shell game.
- Wan-VAE / Wan-DiT memory (discussed only).
- v3red was trained on 2026-11-24 (k = 5; smt-sd3 skill, Runs): the plain no-reward recipe left z unused.

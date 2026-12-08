---
name: carried-belief
description: The carried-belief memory recipe — pretrain a Gaussian SMT memory z with max I(Z;F) (future + reward decoder) and min I(Z;H) (KL to N(0,I), annealed in stairs), save every stage, cache the belief centre mu, then carry it frame by frame with a recurrent DMT updater (GRU cell + stitched multi-episode unrolls, NOT the residual MLP), and use it (GCBC policy, WM memory; the same recipe with a future-ACTION decoder and a rate-limited per-frame view feeds a Diffusion Policy on RMBench press_button, docs/ACTION_POLICY_METHOD.md). Covers commands for OGBar v5, every result and pitfall (residual runaway, adapter missing from stage files, time = event count, CLUB on t failed), and the planned twin-updater reset with soft reset (move the belief back toward the start state inside the latent). Use when pretraining / annealing / carrying / resetting a memory, choosing GRU vs residual, or explaining max I(Z;F) − β I(Z;H).
---

# Carried belief: KL-annealed SMT memory → recurrent DMT updater (→ reset)

Long docs: [docs/KL_ANNEAL_METHOD.md](../../../docs/KL_ANNEAL_METHOD.md) (method, shell game, stage choice),
[docs/RATE_ANNEALING_PROTOCOL.md](../../../docs/RATE_ANNEALING_PROTOCOL.md) / `_RESULTS.md` (evidence),
[docs/GCBC_MEMORY_PLAN.md](../../../docs/GCBC_MEMORY_PLAN.md) (policy use). Names are the user's: **DMT** (DAgger
Memory Training, never "BPTT"), carried b / z, P_key-frames. **No more 8-d b work** (user 2026-12-06): the memory is the
raw 512-d belief centre mu of an annealed stage.

## 1. The objective

Teacher = transformer over the whole history h_t (frames x_0..x_t, actions a_0..a_{t-1}) → Gaussian belief
z_t ~ N(mu_t, sigma_t^2) (512-d). Loss = D + beta * KL:

- **max I(Z;F)** via D = future-head latent MSE (decoder reads ONE sample z_t plus the real future frames/actions,
  causal) + reward BCE. The decoder must see future frames (never a no-obs decoder).
- **min I(Z;H)** via KL(N(mu, sigma^2) || N(0, I)), summed over dims: an upper bound on I(h; z). Penalise KL, not the
  Monte Carlo estimate (that stalls then drops to 0 in one stage).
- **Anneal**: beta_k = beta_0 * 2^k in stairs of 1,500 steps from a fully trained deterministic memory; decoder frozen
  (lr cosine → 0 over the first 5,000 steps), z moves under it through an adapter z~ = z + tanh(g) A(z) (g starts 0);
  sigma heads + gain train only while beta > 0. Save the teacher at every stage, pick one, carry it.
  Information leaves in order of usefulness for the future: on OGBar the CoM goes BEFORE elapsed-time/event-count
  (stage 12 keeps 2 dims with t, none with c), so stage 11 (1.4 nats, 6 active dims) is the one carried.

## 2. Recipe on OGBar v5 (k5 cache `data/cache/ogbar_v5_k5_sd3_64px.zarr`, 200 steps/episode, 25-d actions)

```bash
export OGBAR_VER=v5
# R0: deterministic SMT memory, future (dec_chunk 8, framepool, dec_d 128, dec_mem 8, 2 layers) + reward, 40k x 128
#     -> logdir/smt_sd3/ogv5k5_smt_reward_unif0_fpd128l2k8_s0 (exists; flags in its config.json "arguments")
# calibration (once): sigma_0 = largest noise R0's decoder tolerates (<1 % D rise), beta_0 = KL term at 1 % of D
pixi run python scripts/rate_calibrate.py --run logdir/smt_sd3/ogv5k5_smt_reward_unif0_fpd128l2k8_s0 \
  --cache data/cache/ogbar_v5_k5_sd3_64px.zarr --monitor 4000:4500 --no-rev --out logdir/smt_sd3/rate_calib_ogv5.json
#   -> sigma_0 0.125 (logvar -4.158883), beta_0 1.72e-6
scripts/og_kl_anneal.sh            # 18 stages x 1500 (KL starts ~1070 nats) -> logdir/smt_sd3/ogv5_ra_gkl_s0/stage_XX.pt
# cache the raw belief centre of a stage (N x 512 float16, ~1 GB in the cache: delete unused ones)
pixi run python scripts/rate_bstar_from_ckpt.py --raw --cache data/cache/ogbar_v5_k5_sd3_64px.zarr \
  --ckpt logdir/smt_sd3/ogv5_ra_gkl_s0/stage_11.pt --name ogv5_gkl11_mu512 --device cuda:0
# DMT: GRU cell + 3 episodes stitched back to back, batch 64/3 (equal frames per step), 30k steps
pixi run python scripts/com_post_updater_og.py train --target-key smt_z/ogv5_gkl11_mu512 \
  --name ogpost5_gkl11_gru_s_s0 --cell gru --stitch 3 --batch 21 --steps 30000 --device cuda:0
pixi run python scripts/upd_runaway_eval.py          # runaway on the long search eps + stitch4 accumulation table
# use: GCBC v2 policy with the frozen updater (2 seeds), 200 bars x 1500 steps, then report + frozen-z control
pixi run python scripts/gcbc_v2.py train --mem dmt --updater outputs/com_post/ogpost5_gkl11_gru_s_s0/updater.pt \
  --name v2_kl11gru_s0 --seed 0 --device cuda:0
scripts/gcbc_gru_chain.sh / scripts/gcbc_kl11gru_reeval.sh   # rollouts (4 shards x 50), --freeze-b --tag frozen,
pixi run python scripts/gcbc_suff_probe.py --mem kl11gru=outputs/com_post/ogpost5_gkl11_gru_s_s0/updater.pt
pixi run python scripts/gcbc_v2_report.py            # -> outputs/gcbc/v2_report.md
```

### All phases of the frameskip (user rule 2026-12-07: "you must get t=1, t=6 too and t=2, t=7")

The k5 cache holds ONLY raw frames 0, 5, 10, .. (phase 0): 4 of 5 frames were never trained on. From now on train on
every phase: `train_smt_sd3.py --phase-cache data/cache/ogbar_v5_train_sd3_64px.zarr --phase-store
data/ogbar_v5_train.zarr` (`PhaseAnchors` in src/world_model/models/smt_sd3/data.py: episode e at phase p = pseudo-
episode 5e + p, frames p, p+5, .., action = raw p+5j .. p+5j+4 concatenated, zero past the end; phase 0 == k5 cache
exactly, verified). `--holdout-last` / `--monitor-episodes` / `--train-episodes` stay in REAL episodes. 4.41M train
anchors (5x). Still TODO for phases: per-phase mu targets (rate_bstar_from_ckpt, ~5 GB per stage at 512-d fp16) and
the DMT updater loader (com_post_updater_og.py reads the k5 cache).

## 3. The updater: why GRU (+ stitching) is what we need

Updater input per k5 step: its own state, enc(x_{t-2}), enc(x_{t-1}), enc(x_t) (small conv on the SD3 latent, trained
jointly), the 25-d action bundle; trained by DMT = unrolled on its OWN state, loss sum_t |b_t − mu_t|^2.

- **residual**: b_t = b_{t-1} + MLP(·). Unbounded; fine within the 200-step play horizon, but on long search episodes
  (up to 349 k5 steps = 1,745 frames) it ran away on 43–55 of 2,670 episodes (|b| up to 1.4e7, from step ~211).
- **gru**: h = GRUCell(x, b/s), b = s·h with s = 1.5 x max|target| per dim (float32 state, |h| < 1 → bounded forever).
- **stitch k**: k random training episodes back to back in one unroll, state carried across the joins, the frame
  window restarts at each start → the cell learns to OVERWRITE stale belief when a new episode begins.

Results (stage-11 z; outputs/com_post/upd_runaway_eval.md; error = squared error summed over dims vs the per-episode
target, 4 held-out play episodes run back to back, by 200-step block):

| updater | error blocks 1 / 2 / 3 / 4 | runaways (\|b\|>50) | GCBC inserted ≤ 1500 (2 seeds) |
|---|---|---|---|
| residual | 0.20 / 2e14 / 8e31 / inf | 6–23 | 62.8 % (= no memory 61.8 %) |
| GRU alone | 0.12 / 25 / 32 / 33 (bounded, wrong) | 0 | – |
| **GRU + stitch 3** | **0.12 / 0.12 / 0.12 / 0.13** | **0** | **81.5 %** (8-d b 85.0, key-frames 84.0, priv 90.2) |
| GRU + state noise 0.3 (DART) | 0.40–0.45 everywhere | 0 | – (noise costs fit; not worth it) |

So: yes, GRU is decisively better for long horizons (+18.7 pts on the same z), but only together with stitching (GRU
alone is bounded yet wrong after the first episode). Within one play episode the two cells are similar. Frozen-z
control: the kl11gru policy drops to 1 % / 16 % (it really uses z). Sufficiency probe: z reads the expert's next grip /
the true CoM at R² 0.94 / 0.92 vs 8-d b 0.77 / 0.75. Default all future DMT updaters to `--cell gru --stitch 3`.

With only 200 expert demos for every arm (user 2026-12-07; `gcbc_v2.py --n-train 200`, `outputs/gcbc/v2n200_report.md`,
partial: none and priv 1 seed each) the same z gives NO policy gain: kl11gru 44.8 % vs none 44.0 % (+0.8 [−7.5, +9.0]),
priv 52.5 %, the Workspace-Models VLM key-frame baseline (vlmkf) 24.0 %. Details: skill `ogbar` "Policy demo".

## 4. Time in the latent (2026-12-06/07): keep it, it is an event count

- z reads elapsed step t at R² 0.59 (carried 0.63; 0.86 after per-dim standardisation, because ~500 sub-noise dims of
  std ~0.01 get amplified; the GCBC policy sees that view). The current frame alone: 0.06.
- But the number of play segments done explains 87 % of Var(t), and z reads the time WITHIN the current segment at only
  R² 0.06–0.08. Decoder swap test (scripts/z_time_swap_test.py): another episode's z at the SAME step helps no more
  than at a random step → the decoder takes no clock from z. "Time" = how much has happened (real history: a slide-in
  only follows ≥ 2 probes). User 2026-12-07: time may stay in z.
- CLUB on I(mu_t; t) (`--coef-club-t`, q(t-bin | mu) categorical) FAILED: weight 0.1 collapsed z; 0.01 left q at
  chance while 15-NN still read t (0.65) and destroyed c in the active dims (0.29 → 0.01). Adversarial evasion.

## 5. Next (user design 2026-12-07, NOT launched): twin updaters + reset

"Once our siamese updater twins start diverging really hard, reset. Reset can drop all info (too long ago; humans do
it too, then re-gather info), or keep the same information with much higher uncertainty."

- **Twins**: two GRU+stitch DMT updaters, same target, different seeds. In distribution they agree (each ~0.12 from the
  teacher); disagreement d_t = |b1 − b2|^2 in units of the target's noise sigma is an epistemic-uncertainty signal
  (deep-ensemble / Plan2Explore disagreement). Threshold = high percentile of d_t on TRAINING play episodes (label-free).
- **Hard reset**: b ← the learned start state (the prior belief, as at frame 0) → the policy behaves as at episode start
  and re-probes. Training target for a reset at step s exists: the teacher run on the crop s..t (needs the teacher to
  accept crops = random-crop teacher training).
- **Soft reset** (same info, more uncertainty). User correction 2026-12-07: "the uncertainty doesn't grow. the
  uncertainty is inside the latent space." Do NOT inflate a separate sigma (the CoM never changes, so there is no
  process noise; the updater carries mu only). Measured on stage 11 (training eps 4000-4499, 6 active dims): sigma
  barely moves (0.89 → 0.71 from segment 0 to 5) while the episodes' mu FAN OUT from a common start region (spread
  across episodes 0.35 → 0.80) as evidence comes in. So "how sure" = how far mu has moved from the know-nothing
  region. Soft reset = move back toward it inside the latent: b ← b0 + alpha (b − b0), b0 = the learned start state
  (alpha 1 = nothing, 0 = hard reset): keeps the direction (which side the mass is), loses confidence, like an
  earlier, less-informed state. To check before use: shrunk states lie near real earlier states (in distribution), the
  sign of c survives, the policy re-probes.
- **Tests**: false-alarm rate on training play episodes; triggers on long search episodes; GCBC with vs without reset.
  Caveat: twins flag unfamiliar INPUTS/states, not a wrong-but-familiar belief (e.g. `gcbc_v2.py rollout --flip`).

## 6. The same recipe for an action policy (RMBench press_button, 2026-12-07/08)

Method doc [docs/ACTION_POLICY_METHOD.md](../../../docs/ACTION_POLICY_METHOD.md) (task-agnostic recipe), worked run and
every failed variant [docs/PRESS_BUTTON.md](../../../docs/PRESS_BUTTON.md). Same steps (deterministic memory R0 →
calibrate sigma_0 / lambda_0 → KL anneal in stairs with a frozen decoder + adapter, saving every stage → pick a stage →
GRU DMT with 3 stitched episodes → policy reads the carried b_t). What changes, and why:

- **The decoder predicts future ACTIONS** (H = 48 steps from each slot), given m_t (the memory, = z above) plus the
  observations between t and that slot, so the objective is max I(M_t; F | O_{t+1:}) − lambda I(M_t; H_t), with
  F = the future actions, O_{t+1:} = the later observations, H_t = the history: no credit for what later frames show.
  H must span one "decision cycle" (with H = 16 even a privileged count was ignored).
- **Every per-frame input is rate-limited, the teacher's too** ("shared view"): each frame → a 32-d Gaussian code e_t
  with cost beta_v · KL(q(e | o_t) || N(0, I)). With 50 demos a network that reads full frames fingerprints (demo, t) and
  recalls the next actions without memory; input noise did not stop it, removing the camera from the decoder is
  forbidden (user). beta_v is annealed first on R0, then held fixed.
- **Label-free selection**: both rates (beta_v checkpoint, lambda stage) chosen by the lowest slot-0 policy loss on 20
  held-out validation demos (seeds 4000–4019); the final test (5000–5019) and the sim eval are scored once, never used to
  choose. press_button: beta_v 7.4e-5 (pb_r0h48sv_s0 ckpt 20000), sigma_0 0.3, lambda_0 1.3e-7, lambda x1.5 per
  1,000-step stage, stage 09 (~10 nats) of `pb_klh48sv_s0`.
- **Policy** = XPolicyLab Diffusion Policy unchanged, memory as one extra low-dim observation: version 1 = frozen carried
  b; version 2 = IMPRINT-style end-to-end fine-tune of the memory encoder (EMA 0.999).
- **Checks** on every task: swap test (own memory vs another episode's / an earlier one / the mean; every swap must hurt on
  HELD-OUT demos), privileged-memory diagnostic, probes (labels for diagnosis only).

Status 2026-12-08: the memory is used and generalises (final test, decision frames: own 0.059 vs swaps 0.142–0.151), DMT
carries it to 0.6 % of the target variance, but linear probes read the press count only about half right (0.51 vs
majority 0.22). Closed loop pending (dp_imprint_s0 training; then dp_carried_s0, dp_none_s0). Code: `scripts/pb_mem.py`,
`pb_diag.py`, `pb_dmt.py`, `pb_probe.py`, `dp_mem_train.py`, `dp_mem_eval.py`; outputs `outputs/pb_mem/`,
`outputs/pb_dp/`. (Before press_button, RMBench observe_and_pickup was PAUSED 2026-12-07: docs/RMBENCH_PAUSE.md.)

## 7. Pitfalls

- `stage_XX.pt` (`--save-stages teacher`) holds teacher + logvar head + gain ONLY: no adapter, no decoder. To fine-tune
  a stage, build a full checkpoint (stage keys over final.pt: `logdir/smt_sd3/ogv5_ra_gkl_s0/stage_11_full.pt`) and run
  ~1,500 warm-up steps with beta 0 (`--lam-mode stairs --lam-values <beta> --stage-start 1500 --n-stages 1
  --stage-steps 100000 --dec-freeze 0:0`) so the adapter re-learns to read z; otherwise memory gain ≈ 0 and the KL
  collapses z (happened). Keep every stage file until the stage is chosen.
- OGBar rule: fit before generalisation — decisions on TRAINING episodes (monitor 4000:4500, `--val-monitor`), no
  held-out gates. (The 2026-12-06/07 time probes and metrics.json read-outs used play eps 4500–4999.)
- Fit auxiliary estimators (probes, priors for a rate) on ALL training episodes and score on separate fresh episodes;
  never k-fold within the training set, never cross-fitted heads (user 2026-12-06/07).
- The future / action decoder must see the observations (never proprio-only, never a no-obs decoder). Fight decoder
  memorisation with a rate-limited view, noise or less capacity, not by removing its camera (user 2026-12-07).
- GCBC normalises the memory per dim by its std: sub-noise dims get amplified (consider mu/sigma scaling instead).
- Each 512-d target is ~1 GB in the k5 cache; disk is tight. `pkill -f <pattern>` kills your own shell (exit 144):
  kill by PID. GPU0 is shared with other sessions' RMBench jobs: wait for free memory, use `--grad-accum`.

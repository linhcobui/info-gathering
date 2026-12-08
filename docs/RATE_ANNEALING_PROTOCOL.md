# Rate annealing: protocol as run (pre-registered)

Written 2026-12-01 19:10 EST, after the label-free calibration and the first launches, **before any result past
step 0 was looked at**. It fixes what [RATE_ANNEALING.md](RATE_ANNEALING.md) (deterministic memory) and
[RATE_ANNEALING_GAUSSIAN.md](RATE_ANNEALING_GAUSSIAN.md) (Gaussian memory) left open. Where this file and the plans
differ, this file is what ran. Live status: [RATE_ANNEALING_STATUS.md](RATE_ANNEALING_STATUS.md).
Results will go to `RATE_ANNEALING_RESULTS.md`. References (each checked against the paper, with corrections):
[RATE_ANNEALING_REFS.md](RATE_ANNEALING_REFS.md), BibTeX [rate_annealing.bib](rate_annealing.bib).

Code: model `src/world_model/models/smt_sd3/model.py` (+ `rate.py`), trainer `scripts/train_smt_sd3.py`,
calibration `scripts/rate_calibrate.py`, job list `scripts/rate_jobs.py` → `logs/rate/jobs.json`, queue
`scripts/rate_queue.py`. Runs in `logdir/smt_sd3/<run>/`, wandb group `rate_anneal`.

## 1. What the memory is trained on (no privileged information)

Every run trains only on: SD3-VAE latents of the frames, the 3-bit lift actions, and the per-frame reward
`reward` (1 iff the ball is visible in that frame). The reward is a function of the frame itself, so it carries no
hidden-state information that the frames do not; it is the signal R0 was already trained with.

- **Never used in training, calibration, schedules or any selection rule:** the ball's slot, start cup, swap
  sequence, phase, lift labels and every other state label in the stores.
- **Used only to score finished checkpoints:** the factor probes (§6) and eval v2's true cups.
- **Every choice below is label-free:** σ₀, the λ grids, the operating point λ\*, and the hold / cooling points.
  Each comes from the losses D and $D_{\mathrm{rev}}$ (defined in §2), the rate, or the heat capacity.

## 2. Fixed settings (every run)

- **Data.** `data/cache/shellgame_train04s_sd3_64px.zarr`, all 7,200 episodes train.
- **Optimiser.** Batch 128 anchors (uniform over (episode, t)). AdamW, lr 3e-4, betas (0.9, 0.95), weight decay 1e-2
  on matrices, 500-step warm-up, clip 1, bf16.
- **Architecture.** R0's: teacher 8 layers, future head 4, posterior 8, d = 512, reward head with coef 1.
- **Budget.** 50,000 optimiser steps in total. Continuations run 30,000 steps from R0's 20,000; from-scratch runs
  run 50,000.
- **Validation.** The same 2,048 anchors in every run: evenly spread over monitor episodes 6700:7200 (training
  episodes), shuffled once with seed 0 so each 128-anchor micro-batch mixes episodes.
  - **Every 1,500 steps** for continuations, **every 2,000** from scratch, and **at step 0** for continuations.
  - $D$ = latent MSE per standardised number + reward BCE.
  - $D_{\mathrm{rev}}$ = reward BCE on *reveal frames*: the frame after a lift action starts, while the cup is still
    down, so only memory can answer. These frames are found from the actions alone.
  - Rates are computed per 128-anchor micro-batch, then averaged.

## 3. Calibration (`logdir/smt_sd3/rate_calib.json`, from R0 only)

| Constant | Value | Rule |
|---|---|---|
| R0: $D$ / $D_{\mathrm{rev}}$ / $\hat I_{1/2}$ | 0.01690 / 0.3501 / 3.875 nats | validation set of §2 |
| σ₀ (Gaussian runs' starting noise per dimension) | **0.5** (log σ² = −1.386) | largest σ on the grid $2^{-k/2}$ for which reading R0's memory through $r+\sigma\varepsilon$ raises neither $D$ nor $D_{\mathrm{rev}}$ by more than 1 % (4 noise draws). At σ₀: $D$ +0.3 %, $D_{\mathrm{rev}}$ +0.2 %. |
| λ₀ for the deterministic rate | 4.361e-5 | $0.01\,D / \hat I_{1/2}$: the rate term starts at 1 % of $D$ |
| λ₀ for the Monte Carlo rate | 1.568e-7 | $0.01\,D(\sigma_0) / \hat I_{\mathrm{mc}}(\sigma_0)$, with $\hat I_{\mathrm{mc}}(\sigma_0)$ = 1,081 nats |
| β₀ for KL to $\mathcal N(0,I)$ | 4.052e-7 | $0.01\,D(\sigma_0)/\mathrm{KL}(\sigma_0)$, with KL = 418 nats |

**Observation from the calibration.** R0's decoder tolerates isotropic noise as large as the memory itself. At σ = 1
per dimension, $D$ rises only 3.2 %. Yet swapping in another anchor's memory raises the latent MSE by ~120 %. So the
decoder reads $z$ through a few directions that carry most of the variance that matters, and most of the 512
dimensions are free to be noised away.

## 4. Runs

All weights on a grid are $w_0\cdot 2^k$ ($w_0$ from §3).

**Continuation protocol (M-runs), steps counted from R0:**
- 0–5k: uniformity 0.1 → 0, linear. Decoder lr multiplier 1 → 0, cosine; the decoder is frozen from 5k (frame/action
  embedding, trunk, latent and reward read-outs).
- 5k–6k: stage −1, with no uniformity and no rate.
- 6k–30k: 16 stages of 1,500 steps, with rate weight λ₀·2^k for k = 0…15.
- Throughout, an adapter $\tilde z = z+\tanh(\gamma)A(z)$ sits in front of the decoder, with γ starting at 0. Its
  layers are spectrally normalised for the deterministic memory.
- Gaussian memory only: the noise head and the per-dimension gain train only while the rate weight is > 0. The
  posterior maps the belief (μ_t, log σ_t²) and $(x_{t+1}, a_t)$ to (r_{t+1}, log σ²_{t+1}), trained with MSE on
  both (not the KL the plan mentioned: at small σ a KL in nats would swamp every other loss).
- Stage-end checkpoints: full fp32 for the seed-0 anneals; bf16 teacher plus memory heads for the others.

| Run | Memory | What | Steps |
|---|---|---|---|
| `ra_m1_det_s0` | det | **M1**: anneal from R0, rate $\hat I_{1/2}$ | 30k from R0 |
| `ra_m1_gmc_s0` | Gaussian | **M1-G**: anneal from R0, Monte Carlo rate | 30k from R0 |
| `ra_m1ctl_det_s0`, `ra_m1ctl_gmc_s0` | det / Gaussian | **controls**: same protocol, λ = 0 throughout (uniformity off, decoder frozen, adapter, same steps) | 30k |
| `ra_r0cont_s0` | det | **equal-steps reference**: R0's own objective for 30k more steps | 30k |
| `ra_m1_gkl_s0` | Gaussian | M1-G-KL: anneal with the KL upper bound | 30k |
| `ra_m1fast_det_s0` | det | M1-fast (quench): 375-step stages, then the top λ held | 30k |
| `ra_b0_det_s0`, `ra_b0_gmc_s0` | det / Gaussian | **B0**: from scratch, no uniformity, no rate | 50k |
| `ra_b1_{det,gmc,gkl}_k{00,07,15}_s0` | det / Gaussian / Gaussian | **B1, B1-G′, B1-G**: from scratch, fixed weight $w_0 2^k$ | 50k |
| `ra_b2_gkl_s0` | Gaussian | **B2-G** (textbook KL annealing): `ra_b0_gmc_s0` at 20k (never any uniformity), then the M-protocol with KL | 30k from it |
| `sg04s_smt_reward_unif0p1_s{1,2}` | det | R0 replicates: R0's exact recipe, seeds 1 and 2 | 20k |
| `ra_m1{,ctl}_{det,gmc}_s{1,2}` | | replication of the headline runs on each R0 replicate | 30k |

**Early stop for from-scratch runs only:** after 3 consecutive validations at step ≥ 20k with z spread < 1e-4 and
memory gain < 1e-5, the run stops and its `final.pt` is marked `collapsed`. No previous collapsed run here ever
recovered.

## 5. Pre-registered rules and predictions

**Operating point λ\*** (label-free). λ\* is the λ of the last stage before the first stage whose end-of-stage
validation has either
- $D$ > 1.05 × its stage −1 value, or
- $D_{\mathrm{rev}}$ > 1.10 × its stage −1 value.

The matching control's drift over the same steps is reported alongside. (For comparison, the $b$ ramp in CARRIED_B
flagged at a +11 % reveal BCE.)

**Holds and cooling** (after the seed-0 anneals finish, all label-free):
- **Holds:** 5,000 steps at fixed λ, from the full stage checkpoints. One at λ\*, and one on each side of the two
  largest heat-capacity jumps $C_k = (D_k - D_{k-1})/\ln 2$.
- **Cooling:** start from the checkpoint two stages above λ\*, halve λ every 1,500 steps for 8 stages, then 3,000 steps
  at λ = 0.

**Primary outcome: generalisation of the memory.** A reward MLP $f(z_t, o_t, a_t) \to r_{t+1}$ is trained on
training episodes 0–6199 on the frozen memory: $z$ for det, μ for Gaussian. It is scored by exact find on eval v2
(new episodes, 0–8 swaps; 4 swaps split into orders seen / unseen in training), with 95 % bootstrap CIs over
episodes and McNemar's test paired by episode. The comparison is between:
- the λ\* checkpoint of M1 / M1-G;
- the same-step checkpoint of its control;
- `ra_r0cont_s0` at 50k.

**Predictions (written before results):**
1. **Every from-scratch run collapses.** That is B0, B1 at all three weights, and B2-G, which collapses before its
   annealing even starts. In each, z spread falls to ~0 and memory gain to ~0, and reveal accuracy sits at the base
   rate.
2. **M1 and M1-G do not collapse below λ\*.** Their rate falls while $D$ stays within tolerance.
3. **Distinctions drop out at discrete λ values.** Each shows as a jump in $C_k$ and, for M1-G, as a drop in active
   dimensions. The current cup is the last fact to go.
4. **The λ\* memory generalises better than its control and than R0-cont** on eval v2 unseen orders and 5–8 swaps.
   This is the claim the experiment tests. If it fails, minimality on $z$ alone does not give what it gave on $b$.
5. **M1-fast ends above the slow run's rate–distortion hull**: higher $D$ at the same rate.

Anything not listed here is exploratory and will be labelled as such.

## 6. Run map: independent variables, dependent variables, valid comparisons (added 2026-12-02)

**Independent variables (what differs between runs):**

| IV | Levels |
|---|---|
| memory | det (deterministic $z$) / Gaussian ($z\sim\mathcal N(\mu,\sigma^2)$) |
| rate estimator | none / det kernel / Monte Carlo (MC) / KL to N(0, I) (upper bound) |
| weight schedule | 0 / fixed from step 0 / stairs ×2 per stage (1,500 or 375 steps per stage) |
| starting point | R0 (sufficient; trained with uniformity) / scratch / B0-G at 20k (never uniformity, σ₀ noise) |
| uniformity after start | kept 0.1 (R0-cont) / ramped off 0–5k (anneals, controls) / none ever (scratch, B2-G) |
| decoder | trainable throughout (R0-cont, scratch) / frozen from 5k (anneals, controls, B2-G) |
| seed | R0 seed 0, 1, 2 (with the continuation seed) |

**Dependent variables (all on the same 2,048 shuffled validation anchors):** D, $D_{\mathrm{rev}}$, memory gain,
rate measured with the *common* Monte Carlo estimator (Gaussian runs only), active dimensions, z spread; later the
eval-v2 reward-MLP generalisation (primary) and the factor probes (descriptive only).

**Single-IV comparisons (clean):**

| Family | Runs | IV | Note |
|---|---|---|---|
| F1 main | M1-G vs its control, per seed | rate weight (stairs vs 0) | replicated on seeds 0, 1, 2 |
| F2 | M1 det vs its control, per seed | rate weight | det rate is not information (scale cheat); use memory gain only |
| F3 | M1-G (MC) vs M1-G-KL | estimator | compare on the common MC-rate axis, never by λ or stage index (grids calibrated separately) |
| F4 | M1 det vs M1-fast det | heating speed | det only |
| F5 | B1-G′ k00/k07/k15 vs B0-G; B1-G k00/k07/k15 vs B0-G | fixed weight; estimator | from scratch, decoder trainable |
| F6 | holds / cooling vs M1-G stage checkpoints | time at fixed λ; direction of λ | hysteresis |

**Package comparisons (several IVs at once, read as "recipe vs recipe", not as one cause):**
- classical (F5, from scratch) vs anneal (F1): differ in start, uniformity history, decoder freezing and schedule;
- B2-G vs M1-G-KL: differ in uniformity *and* noise during the first 20k (B0-G had σ₀ noise, R0 none);
- anything vs R0-cont: R0-cont's decoder keeps training, so its D is lower for that reason alone.

**Not comparable:** λ or stage index across estimators; det rate vs Gaussian rate; R0 replicates' own
`validation.jsonl` vs `ra_*` runs (unshuffled vs shuffled validation; use the continuations' step-0 lines).

**Paused 2026-12-02** (moved to `logs/rate/jobs_held.json`, can be re-queued): det runs that only add more of the
scale-cheat measurement: `ra_b1_det_k15_s0`, `ra_m1{,ctl}_det_s2`, the det holds and cooling.

**Estimator validity (2026-12-02, [RATE_ESTIMATOR_CHECKS.md](RATE_ESTIMATOR_CHECKS.md), synthetic data with known I,
B = 128, d = 512).** The Monte Carlo rate is accurate up to about 1 nat (bias ≤ 0.03) and still close at 2 nats
(predicted bias (e^{2I}−1)/(2(B−1)) ≈ 0.2), but above ~½ log B ≈ 2.4 nats it only *overstates*, by orders of
magnitude when histories are all distinct and the noise is small. So on every rate axis: values below ~2.4 nats can
be read as nats; values above are an ordering ("more information"), not amounts. The anneals' path from ~1,000 to
~20 nats is therefore not literally "99.8 % of the information removed"; the knee near 2 nats is in the trustworthy
range. The deterministic kernel rate reads ≈ 1/σ² for all-distinct codes (≈ 2× the true I(h; u+ε) at σ = 0.5).

**Changes on 2026-12-02 (user decisions, after the seed-0 results):**
- Deterministic runs paused (the det rate measures scale, not information); only Gaussian runs continue.
- `ra_b1_gkl_k00_s0` stopped by hand at step ~20k, already collapsed (Monte Carlo rate 0, memory gain 0, z spread 0
  since step ≤ 14k), to free the GPU; the pre-registered rule would have stopped it at 24k.
- **Exploratory extension (user: "keep running the annealing for Monte Carlo"):** `ra_m1_gmc_s0_ext` continues from
  `ra_m1_gmc_s0/stage_14.pt` (2.1 nats) and `ra_m1_gmc_s1_ext` from `ra_m1_gmc_s1/final.pt`, with a finer, slower
  ramp: λ × √2 per stage, 2,500 steps per stage, 10 stages (25k steps), decoder frozen, no uniformity. Question: can
  the memory reach the 8-d b's ~0.8 nats without losing prediction, given more time at each temperature?
- Seed 1 shows the λ\* rule is noise-sensitive: its D is ~0.008, so ±5 % is ±0.0004, within validation noise; it
  flagged stage 1 (a spike, back to +0.7 % one stage later), making λ\* = stage 0 although the rate plateaued at
  ~2.2–2.3 nats over stages 13–15 with D within +2–4 %. The b pipeline used a noise-aware threshold
  (mean + max(3 spread, tol·mean)); report seed 1 with both readings.
- **Exploratory: agent in the loop (user, 2026-12-02).** `ra_agent_gmc_s0`: same start and fixed warm phase as
  `ra_m1_gmc_s0` (0–6k), then a Claude agent sets λ through `logs/rate/agent/ra_agent_gmc_s0/control.json`
  (trainer flag `--lam-mode file`, re-read every 50 steps), deciding after every validation (every 1,000 steps), at
  most ×4 / ÷4 per decision, from logged metrics only (no labels). Objective fixed in advance: lowest Monte Carlo rate
  at step 30,000 with D ≤ 1.05 × and reveal BCE ≤ 1.10 × their step-6,000 values. The agent may read the earlier
  label-free logs (ra_m1_gmc_s0, its extension), so it is better informed than the fixed schedule — compare as
  "controller with prior knowledge vs blind schedule". Every decision and its reason: `decisions.jsonl` beside the
  control file. Same 30k-step budget as ra_m1_gmc_s0.
- **DMT on the KL-anneal stage-13 memory (user go, 2026-12-03; exploratory).** Target b\*: the top 8 principal
  components of μ at `ra_m1_gkl_s0/stage_13.pt` (0.64 nats) in signal-to-noise units (μ_u / rms σ_u), z-scored; 8 PCs
  explain 97 % of that variance (`scripts/rate_bstar_from_ckpt.py`, label-free; cache key `smt_z/ra_gkl13_bstar8`).
  DMT = `scripts/ball_post_updater_sg.py train --target-key smt_z/ra_gkl13_bstar8 --steps 6000` (the carried-b recipe:
  the updater unrolls whole episodes on its own outputs), run `bpost_gkl13_s0`; carried code cached as
  `smt_z/bpost_gkl13_s0`. Scored with `scripts/reward_mlp_probe.py` (MLP seed 0) next to the same probe on the 8-d b
  that worked (`bpost_infomix_b8_s0`); both "runs" are folders `logdir/smt_sd3/<name>/` holding only a link to R0's
  `final.pt` (for frame normalisation) and the probe outputs.
- **2026-12-03, posterior DMT on frozen encoders (user: "train a new posterior from scratch, the encoders are
  frozen").** `scripts/rate_posterior_dmt.py`: teacher + memory heads frozen, the model's own posterior re-initialised,
  DMT on its own rollouts, 3,000 steps × 64 episodes (eps 0–6699), on KL stage 13, control stage 14, MC stage 14.
  Try 1 (`*_postdmt_s0`): loss = per-dimension Gaussian KL only → compressed memories carried nothing (0.00–0.04).
  Try 2 (`*_postdmtw_s0`, decided after seeing try 1): + MSE on the top-16 principal directions of the teacher's μ/σ
  (z-scored, from training frames; no label), `--white-k 16`. Read-out: `rate_reward_probe.py --read carried` and
  `carried_noisy`, 3 MLP seeds. Results in RATE_ANNEALING_RESULTS.md §4.

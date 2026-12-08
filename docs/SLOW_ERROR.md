# Slow-feature error: a prediction error that measures the hidden state (OGBar)

**Status (2026-11-28): stages 0–2 run (`scripts/slow_error.py`, `scripts/slow_error_chain.sh`, 3060 Ti); results in §7. Stage 3 / 4 not run.** It builds on the user's paper *Slow-Feature Goal Scoring for
Planning and Steering Manipulation Policies with World Models* (Bui, Pippos, Dayoub; "LCoWM"). Related: the error
classifier and tests in [TRIPLETLOSS_TESTS.md](TRIPLETLOSS_TESTS.md) §2, the OGBar data in [OGBAR.md](OGBAR.md) "v4 store",
and the tilt-metric diagnostic in `scripts/diag_tilt_metric_og.py` (results below).

## 0. The question

$P_\text{ctx}$ has no memory, so on a probe lift it predicts the average outcome: roughly a bar with its COM in the
middle. Its error on that lift is the error **because of the hidden state**. Plain MSE on the SD3 latent counts every
error equally, so this part is diluted by everything else: the arm, blur, small offsets. We want an error $E(\hat x,
x)$ that tracks the tilt error, and in general errors caused by hidden state, much better than MSE, **without labels**.

## 1. Symbols

| Symbol | Meaning |
|---|---|
| $x_t$ | SD3-VAE latent of frame $t$ (16 × 8 × 8 = 1,024 numbers), standardised per channel |
| $\hat x_t$ | $P_\text{ctx}$'s prediction of $x_t$ (`ogv4_sd3fm_h8f16_s0`, mean over draws), open loop from the window |
| $P_\text{slow}$ | the paper's linear slow projection: whiten, keep the $k_\text{slow}$ directions that change least between consecutive frames, map back (paper eq. 9) |
| $\varphi$ | a learned nonlinear map (small MLP / CNN), latent → features |
| $E_\text{MSE}$ | $\lVert \hat x - x\rVert^2$, the current error |
| $E_\text{slow}$ | $\lVert P_\text{slow}(\hat x) - P_\text{slow}(x)\rVert^2$ |
| $E_\varphi$ | $\lVert \varphi(\hat x) - \varphi(x)\rVert^2$ |
| tilt error | $\lvert a(\hat x) - a(x)\rvert$, $a$ = the pixel tilt reader (`src/ogbar/tilt.py`). Privileged, evaluation only |

## 2. What we already know

**A good nonlinear error exists; a linear one is only partly there.** `scripts/diag_tilt_metric_og.py` (2026-11-28,
`figures/ogbar_b/diag_tilt_metric.json`):
- Data: 4,043 pairs of held-bar frames from different training episodes, matched so the bar sits at the same image
  place and yaw, so the pair differs mainly by tilt (mean tilt difference 29°).
- Measure: how well each distance ranks the pairs by tilt difference (Spearman ρ). "Fine" is the same on the subset
  of small tilt differences.

| Distance on the pair | ρ | ρ, fine |
|---|---|---|
| isotropic $\lVert x_i - x_j\rVert^2$ (today's MSE) | 0.65 | 0.34 |
| weighted, linear rank-2 map **fitted on tilt labels** | 0.93 | 0.49 |
| nonlinear, a CNN **fitted on tilt labels** | **0.996** | **0.96** |

So a nonlinear $\varphi$ can turn latent distance into an almost perfect tilt metric, and a linear map cannot get the
fine differences. Both were fitted on privileged tilt. The open question is whether a **label-free** $\varphi$ gets
close. The CNN is the ceiling and isotropic MSE the floor for everything below.

**From the paper:**
- On latents trained end to end from play (LeWM, Point-WM), the slowest SFA directions keep the scene (cube, drawer)
  and drop the robot (end-effector r 0.95 → 0.47 at $k_\text{slow}$ = 42).
- Distance in that slow subspace is a better planning score than raw latent distance.
- On **frozen pretrained DINO** the slow projection did **not** separate robot from scene and made steering worse.
- Per-episode constants (the "Fixed Uniform Noise" colour) are the slowest possible features and take over the slow
  subspace.

## 3. How the paper maps onto OGBar, and the caveat

**Why it could work.** In OGBar the arm moves fast and the bar mostly rests. Its pose on the floor is slow, and while
held its tilt is constant for the 2 s hold. So the slow subspace should keep the bar (pose and tilt) and drop the arm.
In that space, $P_\text{ctx}$'s arm errors shrink and its tilt errors stay. That's the paper's "scene-centric over
robot-centric" effect, used here to weight errors instead of to score goals.

**Caveat 1: SD3 is pretrained, like DINO.** The SD3 latent is a spatial, nearly linear compression of the image,
trained on internet images, not on OGBar play. Linear SFA on it is close to linear SFA on pixels, which is classically
weak. The DINO result is a warning that the slow directions may not line up with "bar vs arm". So the plan tests the
linear projection first because it's free, and expects to need a nonlinear map trained on OGBar's own dynamics. That
map then plays the role the end-to-end encoder plays in the paper.

**Caveat 2: frame rate.** The paper's world models step at frameskip 5; the SD3 world models step every frame (20 Hz).
Which directions count as slow depends on the gap, so test Δt = 1 and 5.

**Caveat 3: what "slow" will contain.**
- The bar's resting pose and the scene layout are nearly constant per episode, so they are the slowest directions,
  like the paper's per-episode colour. That's harmless for an error: $P_\text{ctx}$ predicts the layout almost
  perfectly, so the slow error there is about 0.
- The tilt is slow only during holds. During the lift and the lowering it changes fast, so some of it may be dropped.
- $c$ itself is invisible in any single frame, so no frame-level feature encodes $c$. Only its effect does (the tilt).
  For an error measure that's enough.

**Fits the 2026-11-28 rule (no reveal windows).** Stages 1–2 are fitted on all play frames with no lift segments, and
the error applies everywhere. The lift segments are used only to **score** it (and in stage 3 to choose pairs).

## 4. Plan

### Stage 0: the error bench (no training)

The fixed set every error variant is scored on.
- **Lift chunks:** held-out episodes 4,500–4,999, every probe with a full hold (≈ 660). The context ends one frame
  before the lift onset (the action-only `lift_onset` in the cache, or the recall eval's events), and $P_\text{ctx}$
  imagines lift + hold with the real actions, 4 draws. This is `scripts/ogbar_recall_eval.py`'s setup; also save
  $\hat x$.
- **Non-lift chunks:** the same number of random 16-frame chunks with no probe, same protocol.
- **Per chunk:** the real and predicted latents, the tilt error per frame (privileged), and probe labels:
  predictable (end grasp) vs open (middle grasp) as in [surprise_detectors.md](surprise_detectors.md) §6.

**Scores for an error $E$:**
1. **Tracks tilt:** Spearman ρ between $E$ and the tilt error over the held frames of lift chunks.
2. **Hidden-state share:** mean $E$ on lift chunks ÷ mean $E$ on non-lift chunks. Higher means less of the error
   budget goes to things memory can't fix.
3. **Open ÷ predictable:** mean $E$ on open-outcome lifts ÷ predictable ones (DINO-WM detector 1.10×, realised-label
   ceiling 2.07×).
4. **The pair test** of §2, on the same matched pairs, so the label-free maps sit in the same table as the
   supervised ceiling.

References in every table: $E_\text{MSE}$ (floor), the CNN tilt metric (ceiling), the linear tilt metric.

### Stage 1: linear SFA, exactly the paper's $P_\text{slow}$ (no training, minutes)

- **Fit** on all frames of training episodes 0–4,499, as in the paper:
  1. centre;
  2. PCA-whiten (keep eigenvalues > 1e-4);
  3. difference consecutive frames within episodes (Δt = 1 and 5);
  4. eigendecompose;
  5. keep the $k_\text{slow}$ slowest directions.
- **Sweep** $k_\text{slow}$ ∈ {8, 16, 32, 42, 64, 128, 256}.
- **Paper-style diagnostic:** linear decodability (r) against $k_\text{slow}$ of the bar position, yaw, tilt, and
  the end-effector position and gripper (privileged, read-out only). This is the OGBar version of the paper's
  Figure 3. If the end-effector drops while tilt stays, the paper's effect transfers to SD3.
- **Score** $E_\text{slow}$ on the stage-0 bench.
- **Expected:** partial. Probably better than MSE at hiding arm error, but limited by the linear readability of tilt
  (rank-2 supervised ρ 0.93 / 0.49 fine is roughly the best a linear map can do).

### Stage 2: nonlinear SFA on OGBar's own dynamics (small training)

The paper's conclusion says the slow map "need not be a single linear projection". This stage takes that up and also
answers caveat 1: $\varphi$ is trained on OGBar play, like an end-to-end encoder, on top of the frozen SD3 latent.

- **$\varphi$:** a small CNN on the 16 × 8 × 8 latent (like the tilt CNN, which reached 0.996 when supervised), output
  $d$ = 32–64.
- **2a, deep SFA:** minimise $\lVert\varphi(x_{t+\Delta t}) - \varphi(x_t)\rVert^2$ under unit variance and
  decorrelation of the outputs over the batch (VICReg's variance and covariance terms are SFA's constraints). Then
  either use $\varphi$ directly or run linear SFA on $\varphi$'s outputs and keep the slowest.
- **2b, action-aware (PFA-like):** the paper's limitation section says slowness alone fails when the actor causes
  fast scene changes, which a lift is. So also make $\varphi$'s change predictable from the action:
  $\varphi(x_{t+1}) \approx g(\varphi(x_t), a_t)$, with the same anti-collapse terms. That separates changes the arm
  causes from changes it doesn't, and tilt is what the lift action doesn't fully decide.
- **Data:** the same frames as stage 1. No labels and no lift segments.
- **Score:** $E_\varphi$ on the stage-0 bench, plus the decodability curves.

### Stage 3: targeted at hidden state (only if stages 1–2 fall short)

The episode-pair objective from 2026-11-28:
- **Training signal:** slowness **across lifts** of one episode, applied to $P_\text{ctx}$'s error seen through
  $\varphi$, $r = \varphi(x) - \varphi(\hat x)$, conditioned on the window.
- **Guards against cheating by layout:** subtract a baseline that never sees $r$, and draw hard negatives from
  episodes with similar windows.
- **Why:** it singles out error that is constant within an episode and differs between episodes, which only hidden
  state does.
- **Cost:** it needs lift segments as training pairs, so it is the least general stage.

### Stage 4: use it (needs a go)

1. **WM loss:** flow loss + β · $E_\varphi$ on the x-prediction ($\varphi$ frozen, differentiable). Compare against
   $P_\text{ctx}$ / P_z→future at equal steps on the tilt recall (§9 of [ABLATIONS.md](ABLATIONS.md)).
2. **Memory objective:** the P_z→future target head predicts in $\varphi$-space, so $z$ spends capacity on tilt-relevant
   information.
3. **Detector:** $E_\varphi$ for $P_\text{ctx}$ vs P_z→future as the label of the error classifier $g$
   ([TRIPLETLOSS_TESTS.md](TRIPLETLOSS_TESTS.md) §2.6), replacing latent MSE.

## 5. Order and cost

| Step | What | Cost |
|---|---|---|
| 0 | bench: $P_\text{ctx}$ on ≈ 660 held-out lifts + 660 non-lift chunks, 4 draws | ≈ 1 h on one GPU (recall-eval scale) |
| 1 | linear SFA, Δt 1 and 5, $k$ sweep, decodability curves, bench scores | minutes, CPU / GPU |
| 2 | deep SFA (2a), action-aware (2b), ~20k steps each | ≈ 1 h each on the 3060 Ti |
| 3 | episode-pair objective | ≈ 1–2 h, only if needed |
| 4 | WM / memory runs | needs a go |

## 6. Decisions for you

1. **Bench scope:** OGBar v4 first (the tilt reader gives a clean ceiling)? Drawercube v3red would be the second env
   (the drawer reveal; the slot reader as ceiling).
2. **Δt:** both 1 and 5, or only 5 to match the paper and the SMT's k5 cache?
3. **Stage 2 variant first:** plain deep SFA (2a, the paper's idea made nonlinear) or the action-aware one (2b, the fix
   the paper's limitations section points to)?
4. **Use case after the bench:** WM loss, memory objective or detector label? This decides what stage 4 builds.

## 7. Results (2026-11-28, stages 0–2)

Bench: held-out episodes 4,500–4,999, 1,138 lift events (probe with hold ≥ 40 frames) and 1,138 free chunks;
$P_\text{ctx}$ = `ogv4_sd3fm_h8f16_s0`, 4 draws, mean prediction. Outputs in `outputs/slow_error/` (`scores.json`,
`decodability_*.json`, `bench.npz`, `sfa_linear.npz`, `deep_sfa_dt5.pt`, `jepa_dt5.pt`).

Columns:
- **ρ tilt**: Spearman ρ between $E(\hat x, x)$ and the reader tilt error $|a(\hat x) - a(x)|$, per lift event, both averaged over the last 10 hold frames.
- **lift ÷ free**: mean $E$ on lift events ÷ mean $E$ on free chunks.
- **open ÷ pred.**: mean $E$ on lifts gripped within 6 cm of the bar's geometric middle (outcome depends on $c$) ÷ lifts gripped ≥ 6 cm from it (swing predictable). *Corrected 2026-11-30; earlier text said "from the COM".*
- **pair ρ / fine / AUC fine**: the §2 pair test redone on 4,338 pose-matched held-frame pairs from **held-out** episodes, so the MSE row (0.58 / 0.27) is lower than §2's training-pair numbers (0.65 / 0.34). The supervised CNN / linear ceilings were not refitted on these pairs.

| $E$ | ρ tilt | lift ÷ free | open ÷ pred. | pair ρ | pair ρ fine | AUC fine |
|---|---|---|---|---|---|---|
| MSE (floor) | 0.56 | 6.3 | 1.09 | 0.58 | **0.27** | **0.63** |
| linear $P_\text{slow}$ Δt 1, k 16 | 0.68 | **19.0** | **1.32** | 0.59 | 0.17 | 0.58 |
| linear $P_\text{slow}$ Δt 1, k 42 | **0.73** | 15.9 | 1.30 | **0.69** | 0.19 | 0.59 |
| linear $P_\text{slow}$ Δt 1, k 128 | 0.69 | 11.4 | 1.20 | 0.66 | 0.21 | 0.60 |
| linear $P_\text{slow}$ Δt 5, k 42 | 0.70 | 11.6 | 1.26 | 0.63 | 0.16 | 0.57 |
| deep SFA Δt 5 (d 32) | 0.29 | 16.5 | 1.26 | 0.28 | 0.04 | 0.51 |
| JEPA Δt 5 (d 32) | 0.53 | 18.1 | 1.25 | 0.37 | 0.09 | 0.53 |
| JEPA + $P_\text{slow}$ k 8 | 0.52 | 6.7 | 1.34 | 0.36 | 0.13 | 0.56 |

Decodability (ridge r on held-out frames, from the k slowest linear-SFA coordinates, Δt 1):

| k | end-effector xyz | gripper | bar xyz | bar tilt while held |
|---|---|---|---|---|
| 8 | 0.60 | 0.60 | 0.91 | 0.54 |
| 16 | 0.79 | 0.65 | 0.94 | 0.61 |
| 42 | 0.91 | 0.69 | 0.95 | 0.72 |
| all 917 | 0.97 | 0.82 | 0.97 | 0.84 |

Reading:
1. **The paper's effect transfers partly to SD3.** At small k the slow subspace keeps the bar's position (0.91) and
   drops the arm (0.60). But tilt drops with the arm (0.54), and by k 42 the arm is back (0.91).
2. **Linear $P_\text{slow}$ is the best label-free error so far on the coarse scores:** ρ tilt 0.56 → 0.73,
   lift ÷ free 6 → 16–19, open ÷ pred. 1.09 → 1.30, pair ρ 0.58 → 0.69 (k 42). Most of the lift ÷ free gain is arm
   error removed from free chunks.
3. **It is worse on fine tilt differences** (pair ρ fine 0.27 → 0.19). The slow directions keep "is the bar tilted a
   lot" and lose small tilt differences. It works as a detector, not yet as a tilt metric.
4. **The nonlinear maps (stage 2) lost to linear SFA.** Deep SFA (ρ tilt 0.29) and JEPA (0.53) have a high lift ÷ free
   but track tilt worse than MSE. They learned slow, layout-like features that light up on any lift, not on how much
   it tilted.
5. Δt 1 beats Δt 5 for linear SFA on every score.

By §4's rule, stages 1–2 fall short on fine tilt, which makes stage 3 the next candidate. It needs a go.

## 8. Improvement loop (running log, from 2026-11-28 evening)

Harness: `scripts/slow_error_loop.py`. Every row of `outputs/slow_error/loop_scores.jsonl` is one error variant.
- **Selection** uses DEV only: bench episodes 4,500–4,749, i.e. 574 lifts and 2,086 pairs. TEST (4,750–4,999) is
  reported once at the end.
- **Fitting** uses training episodes only, with no labels and no lift windows.
- **Metrics** are as in §7. They are noisy: MSE pair ρ fine is 0.23 on dev and 0.33 on test, so a difference under
  about 0.05 on that column means nothing.

**Supervised references on this bench (privileged tilt, not label-free):**

| reference (dev) | ρ tilt | lift ÷ free | open ÷ pred. | pair ρ | pair ρ fine |
|---|---|---|---|---|---|
| MSE | 0.56 | 6.4 | 1.05 | 0.57 | 0.23 |
| supervised linear tilt read-out, $\lVert L(\hat x - x)\rVert^2$ | 0.77 | 8.1 | 1.56 | 0.93 | 0.58 |
| supervised CNN tilt read-out, $\lVert g(\hat x) - g(x)\rVert^2$ | 0.98 | 58 | 1.71 | 1.00 | 0.99 |

The best label-free linear error (ρ tilt 0.72–0.74) is already near the linear ceiling (0.77) on ρ tilt. The headroom
is nonlinear, and it is mostly on fine tilt.

| round | idea | best dev variant | ρ tilt | lift ÷ free | pair ρ fine | verdict |
|---|---|---|---|---|---|---|
| 1 | PCA-truncated SFA (top p before whitening) | pca256 k32 | 0.66 | 16 | 0.12 | worse than full |
| 1 | within-episode whitening (per-episode constants can't be slow) | dt1 k8, slow coordinates | 0.69 | **30** | 0.17 | best detector (open ÷ pred. 1.37) |
| 1 | within-episode whitening, k 32 | dt1 k32 | 0.72 | 19 | 0.15 | = paper P_slow |
| 1 | temporal Mahalanobis $d^\top (C_{\Delta t}+rI)^{-1} d$ | dt1 r1 | 0.53 | 6 | 0.19 | no |
| 1 | soft SFA weights $\theta^{-q}$ | q2 | 0.68 | 14 | 0.15 | no |
| 2 | quadratic SFA on top-40 PCA | within dt1 k8 | 0.60 | **37** | 0.21 | pair ρ 0.73, but ρ tilt low |
| 2 | convolutional SFA, 2×2 patch, linear | within dt1 k4 | **0.74** | 16 | 0.16 | best ρ tilt |
| 2 | convolutional SFA, 1×1 / 2×2 quadratic | 2×2 within dt1 k8 | 0.70 | 13 | 0.20 | no |
| 3 | residual directions: P_ctx error variance ÷ motion (random-chunk rollouts) | ÷ diff dt1 k64 | 0.53 | 7 | 0.16 | no: P_ctx's largest errors are its own artifacts (blur), not hidden state |
| 4 | deep SFA with within-episode centring (CNN) | d32 dt1 | 0.43 | 16 | 0.21 | no |
| 5 | regress out proprio (random Fourier features), then top unexplained variance | top16 | 0.26 | 4 | 0.17 | no |
| 5b | SFA on the proprio residual $x - B\phi(p)$ | total-whitened dt1 k16 | 0.73 | 18 | 0.15 | best pair ρ (0.78); fine still low |
| 6 | **proprio-matched contrastive** (InfoNCE: positive = same episode within ±5 frames, hard negatives = other episodes at the nearest proprio, so only the scene can separate them) | τ 0.5, 32 hard negatives, d 64 | 0.63 | 7 | **0.37** | first to beat MSE on fine tilt (AUC 0.73 vs 0.61); does not order large tilt differences (pair ρ 0.38) |
| 6 | same, temperature sweep | τ 0.1 → 0.2 → 0.3 → 0.5 gives fine 0.30 → 0.32 → 0.35 → 0.37 | | | | higher τ is better so far |
| 6 | SFA on the contrastive features | | 0.59 | 5 | 0.28 | no |
| 7 | decoded-pixel MSE through the frozen SD3 decoder, Gaussian blur σ | σ 1 / σ 4 | 0.42 / 0.61 | 14 / 28 | 0.32 / 0.24 | small blur good on fine, large blur good on detection; low ρ tilt |
| 7 | within-episode SFA in pixel space (pool 4) | dt1 k32 | 0.64 | 26 | 0.16 | same as in latent space: better detection, worse fine |
| 8 | **within-episode SFA k32 + w × contrastive** (each divided by its mean on training frame pairs 5 apart) | w 1, τ 0.5 | **0.75** | 10.5 | 0.28 | **first to beat MSE on all six dev metrics**; w 2 gives ρ tilt 0.74, fine 0.30 |

What the contrastive term estimates: InfoNCE with negatives drawn at (approximately) the same proprio approximates a lower bound on $I(\varphi(x_t);
\varphi(x_{t+\Delta}) \mid \text{proprio})$, the information that nearby frames share and the robot's own state does
not explain, i.e. the scene. While the bar is held, that includes its tilt.
| 9 | contrastive, tighter positives / more negatives | ±2 frames, 32 negatives | 0.61 | 6 | **0.385** (dev) | best on dev fine; ±1 frame 0.33, 64 negatives 0.34, τ 1.0 0.33 |
| 9 | proprio-residual SFA k16 + 2 × contrastive (±2) | | 0.75 | 8.9 | 0.30 | dev pick: pair ρ 0.755 |

### 8.1 Test half (episodes 4,750–4,999, scored once)

Same metrics as §7. Values are dev / test.

| error | ρ tilt | lift ÷ free | open ÷ pred. | pair ρ | pair ρ fine | AUC fine |
|---|---|---|---|---|---|---|
| MSE | 0.56 / 0.57 | 6.4 / 6.1 | 1.05 / 1.14 | 0.57 / 0.59 | 0.23 / **0.33** | 0.61 / 0.66 |
| slow: within-episode SFA k32 | 0.72 / 0.68 | 19 / 16 | 1.38 / **1.56** | 0.68 / 0.70 | 0.15 / 0.26 | 0.56 / 0.62 |
| slow: SFA on proprio residual k16 | 0.73 / 0.70 | 18 / 14 | 1.29 / 1.49 | 0.74 / **0.74** | 0.15 / 0.22 | 0.57 / 0.60 |
| contrastive (±2, τ 0.5, 32 neg.) | 0.61 / 0.56 | 6.1 / 5.6 | 1.07 / 1.08 | 0.41 / 0.31 | **0.39** / 0.19 | **0.75** / 0.60 |
| within-SFA k32 + 2 × contrastive | 0.76 / 0.72 | 8.6 / 7.6 | 1.20 / 1.27 | 0.70 / 0.70 | 0.30 / 0.25 | 0.68 / 0.63 |
| proprio-resid SFA k16 + 2 × contrastive (dev pick) | 0.75 / **0.72** | 8.9 / 7.7 | 1.18 / 1.26 | 0.76 / 0.73 | 0.30 / 0.22 | 0.68 / 0.62 |
| decoded-pixel MSE, 1 px blur (no training) | 0.42 / 0.43 | 14 / – | 1.05 / – | 0.63 / – | 0.32 / **0.48** | 0.68 / **0.76** |
| *supervised linear read-out (labels)* | *0.77 / 0.72* | *8.1 / 6.5* | *1.56 / 1.57* | *0.93 / 0.95* | *0.58 / 0.60* | *0.83 / 0.82* |
| *supervised CNN read-out (labels)* | *0.98 / 0.98* | *58 / 56* | *1.71 / 1.80* | *1.00 / 1.00* | *0.99 / 0.99* | *1.00 / 1.00* |

(The decoded-pixel row was scored on a row subset: every held frame plus 10 % of the rest, 2 draws. Its test lift ÷ free
and open ÷ pred. are not shown.)

**What holds and what doesn't:**
1. **The contrastive fine-tilt gain was a dev artefact.** All 8 contrastive checkpoints beat MSE on dev fine
   (0.30–0.39 vs 0.23), and all 8 lose to it on test (0.13–0.27 vs 0.33).
   - Across the 338 variants, dev and test agree well on ρ tilt and pair ρ (Pearson 0.98) but only moderately on
     pair ρ fine (0.69). There are 832 / 715 fine pairs from 165 / 155 episodes.
   - Choosing on dev fine therefore overfit.
2. **What does hold on test:**
   - The slow subspaces track tilt error better than MSE: ρ tilt 0.57 → 0.68–0.70, pair ρ 0.59 → 0.70–0.74,
     lift ÷ free 6 → 14–16, open ÷ pred. 1.14 → 1.49–1.56.
   - Adding the contrastive term lifts ρ tilt to 0.72 on test. **Correction (2026-11-30):** the unmodified paper
     $P_\text{slow}$ (Δt 1, k 42) is already 0.72 on test, so the contrastive term adds nothing robust on ρ tilt.
3. **The only fine-tilt gain on both halves is the decoded-pixel MSE** (1 px blur): fine 0.32 / 0.48 vs 0.23 / 0.33,
   AUC 0.68 / 0.76 vs 0.61 / 0.66. Its ρ tilt is low (0.43), so §8.2 combines it with the slow subspace.
4. Nothing label-free comes near the supervised CNN (0.98 on every column).

### 8.2 Slow subspace + decoded-pixel error (2026-11-29)

$E = E_\text{slow}/\bar E_\text{slow} + w \cdot E_\text{pix}/\bar E_\text{pix}$:
- $E_\text{slow}$ = SFA on the proprio residual, k 16. $E_\text{pix}$ = decoded-pixel MSE with a 1 px blur.
- Each term is divided by its mean on training frame pairs 5 frames apart.
- Scored on the row subset (all held frames plus 10 % of the rest), 2 draws. So its ρ tilt is not directly comparable
  to the 4-draw rows above.

| w | ρ tilt (dev / test) | pair ρ | pair ρ fine | AUC fine |
|---|---|---|---|---|
| 0.5 | 0.69 / 0.64 | 0.75 / 0.74 | 0.18 / 0.27 | 0.59 / 0.63 |
| 1 | 0.68 / 0.64 | 0.75 / 0.74 | 0.20 / 0.30 | 0.60 / 0.65 |
| 2 | 0.67 / 0.62 | 0.75 / 0.74 | 0.22 / 0.33 | 0.62 / 0.67 |
| 4 | 0.64 / 0.60 | 0.74 / 0.74 | 0.25 / 0.36 | 0.63 / 0.69 |

The two parts trade off rather than add. Fine tilt only gets back to the MSE level (0.33 test) at w 2, by which point
ρ tilt has fallen.

### 8.3 Where the loop stands (corrected 2026-11-30)

The review write-up is [SLOW_ERROR_WRITEUP.md](SLOW_ERROR_WRITEUP.md). In short:
- **On test ρ tilt, the paper's own $P_\text{slow}$ (Δt 1, k 42) = 0.72** already equals every later variant and the
  supervised linear read-out.
- **Later variants help other scores:** within-episode whitening raises open ÷ pred. (test 1.35 → 1.56);
  proprio-conditioned SFA raises pair ρ (0.70 → 0.74).
- **Fine tilt:** only decoded-pixel MSE (σ 1) beats MSE on both halves, and it loses on ρ tilt.
- **Remaining gap:** nonlinear (supervised CNN 0.98), not closed by any label-free map tried.

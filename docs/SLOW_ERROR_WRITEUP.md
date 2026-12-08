# A label-free error for hidden-state prediction error on frozen SD3 latents (OGBar)

*Write-up for review, 2026-11-30. Working notes and the full run log: [SLOW_ERROR.md](SLOW_ERROR.md).
Code: `scripts/slow_error.py` (bench, stages 1–2) and `scripts/slow_error_loop.py` (every variant below).
Every score: `outputs/slow_error/loop_scores.jsonl` (342 variants) and `outputs/slow_error/scores.json`.*

## Abstract

A memoryless world model $P_\text{ctx}$ cannot know a bar's hidden centre of mass $c$. When it imagines a probe lift,
the error it makes includes a part caused by $c$: the bar's tilt. Plain latent MSE weights that part the same as
everything else (the arm, blur, small offsets).

We look for a **label-free** map $E(\hat x, x)$ on frozen SD3-VAE latents [12] that ranks hidden-state error better.
"Label-free" means fitted on play frames with no tilt labels and no lift windows. Starting from linear slow feature
analysis (SFA) [1] as used for goal scoring in [13], we test 342 variants on a fixed bench of 1,138 held-out lifts.
The variants cover: linear, quadratic and convolutional SFA; within-episode whitening; residual and predictability
criteria; deep SFA; an action-conditioned JEPA; a proprio-conditioned SFA; a proprio-matched contrastive objective;
and decoded-pixel errors. The bench is split by episode into a selection half (dev) and a held-out half (test).

**Results on test:**
- The paper's linear slow projection raises the rank correlation with the tilt error from 0.57 (MSE) to **0.72**. That
  equals a linear read-out *trained on the tilt labels* (0.72).
- No later variant raises it further on test.
- Within-episode whitening and a proprio-conditioned variant improve the other scores: open ÷ predictable 1.13 → 1.56,
  pair ρ 0.59 → 0.74.
- No label-free error beat MSE at ranking **small** tilt differences on both halves without losing the coarse
  ranking.
- A supervised nonlinear read-out reaches 0.98, so the remaining gap is nonlinear. The label-free nonlinear maps we
  tried did not close it on test.

## 1. Setting

| Symbol | Meaning |
|---|---|
| $x_t \in \mathbb{R}^{1024}$ | SD3-VAE latent of frame $t$ (16 channels × 8 × 8, from 64 px frames), z-scored per channel with training-episode statistics |
| $D(\cdot)$ | the frozen SD3-VAE decoder, latent → 64 px RGB |
| $P_\text{ctx}$ | memoryless SD3 flow-matching world model `ogv4_sd3fm_h8f16_s0`: 8 real context frames, x-prediction, diffusion-forcing schedule [15], flow matching [17] |
| $\hat x^{s}_t$ | $P_\text{ctx}$'s open-loop prediction of $x_t$, draw $s = 1..S$ ($S = 4$), given the real actions |
| $p_t \in \mathbb{R}^5$ | robot proprioception: effector x, y, z, yaw, gripper opening (store key `proprio`) |
| $a(\cdot)$ | pixel tilt reader (CNN on 64 px images, `src/ogbar/tilt.py`): image angle of the bar, degrees. Scoring only |
| $\angle(u)$ | line-angle difference mod 180°, in $[-90°, 90°)$ |
| $e$ | episode index; $\bar x_e$ its mean latent |

Data: OGBar v4 play store, 5,000 episodes of 1,000 frames at 20 Hz.
- Training episodes are 0–4,499. All fitting uses only these.
- Held-out episodes are 4,500–4,999. All scoring uses only these: **dev** = 4,500–4,749, **test** = 4,750–4,999.

## 2. Bench (fixed, `slow_error.py bench`)

**Lift events.** Every probe in a held-out episode with a hold of ≥ 40 frames and a defined tilt: 1,138 events
(dev 574 / test 564).
- The context is the 8 real frames ending at $t_\ell - 1$, where $t_\ell$ is the lift onset.
- $P_\text{ctx}$ imagines lift and hold up to the hold end, with the logged actions and 4 draws.
- **Free chunks:** one 32-frame chunk per probe with no lift, hold or lower in it, same protocol (1,138).

**Tilt error** of a predicted frame:

$$\varepsilon_t = \frac1S\sum_{s}\big|\angle\big(a(D(\hat x^s_t)) - a(D(x_t))\big)\big|,$$

i.e. reader against reader, both on decoded frames, so the VAE's own reconstruction error cancels. Its mean over held
frames is 25°.

**Scores of an error $E$.** Let $\bar E_t = \frac1S \sum_s E(\hat x^s_t, x_t)$. Each score is computed within one
split.

| Score | Definition | What it asks |
|---|---|---|
| ρ tilt | Spearman ρ over lift events between the mean of $\bar E_t$ and the mean of $\varepsilon_t$, both over the last 10 hold frames | does $E$ rank lifts by how wrong the imagined tilt is? |
| lift ÷ free | mean $\bar E_t$ over all frames of lift events ÷ mean over free-chunk frames | how much of $E$'s budget sits where memory matters |
| open ÷ pred. | mean $\bar E_t$ over hold frames of lifts gripped within 6 cm of the bar's geometric middle ÷ lifts gripped ≥ 6 cm from it | middle grips have outcomes that depend on $c$; end grips swing predictably. A DINO-WM detector reached 1.10 here, the realised-outcome label 2.07 ([surprise_detectors.md](surprise_detectors.md) §6) |
| pair ρ | Spearman ρ between $E(x_i, x_j)$ and $\lvert\angle(\text{tilt}_i - \text{tilt}_j)\rvert$ over pairs of **real** held frames from different episodes of the same split, with the bar's image midpoint within 3 px and yaw within 5°. Dev 2,086 / test 2,238 pairs | is $E$ a tilt metric when bar pose is matched? |
| pair ρ fine | the same on pairs differing by ≤ 15° (dev 832 / test 715 pairs, from 165 / 155 episodes) | small tilt differences |
| AUC fine | AUROC separating pairs ≤ 2° apart from pairs 5–15° apart | |

**Reliability of the scores.** Across the 342 variants, the dev and test values correlate:

| score | Pearson r (dev vs test) |
|---|---|
| ρ tilt | 0.98 |
| pair ρ | 0.98 |
| pair ρ fine | 0.69 |

So "fine" is noisy at this sample size. For MSE alone it is 0.23 on dev and 0.33 on test.

## 3. Methods

### 3.1 Linear SFA, the paper's $P_\text{slow}$ [1, 13]

Second moments over 1,500 training episodes (all frames):

$$C = \operatorname{Cov}(x), \quad C_w = \frac1N\sum_e\sum_t (x_t-\bar x_e)(x_t-\bar x_e)^\top, \quad \dot C_{\Delta} = \mathbb{E}\big[(x_{t+\Delta}-x_t)(x_{t+\Delta}-x_t)^\top\big],$$

with differences taken within episodes only.

- **Whiten:** with $C_\star \in \{C, C_w\}$, eigendecompose $C_\star = V\Lambda V^\top$, keep $\lambda_i > 10^{-4}\lambda_\max$
  ($m$ = 917 of 1,024 for $C$), and set $W = V_m\Lambda_m^{-1/2}$.
- **Slow directions:** $W^\top \dot C_\Delta W = R\,\Theta\,R^\top$ with $\theta_1 \le \theta_2 \le \dots$. Equivalently, the
  directions $u$ minimise $u^\top \dot C_\Delta u \,/\, u^\top C_\star u$: change per step relative to spread.
- **Two errors on the difference $d = \hat x - x$:**

$$E_\text{back} = \big\lVert d^\top W R_k R_k^\top W^{+}\big\rVert^2 \;\;(\text{[13] eq. 9: project, map back}),\qquad E_\text{coord} = \big\lVert d^\top W R_k\big\rVert^2 .$$

**Within-episode whitening** ($C_\star = C_w$) is our change. Per-episode constants (where the bar rests, the
layout) have no within-episode variance, so they cannot be "slow". In [13] such constants (a per-episode colour)
filled the slow subspace.

**Diagnostic** ([13] Fig. 3 for OGBar). A ridge read-out from the $k$ slowest coordinates (C-whitened, Δt 1) on
held-out frames:

| $k$ | effector xyz | gripper | bar xyz | bar tilt while held |
|---|---|---|---|---|
| 8 | 0.60 | 0.60 | 0.91 | 0.54 |
| 16 | 0.79 | 0.65 | 0.94 | 0.61 |
| 42 | 0.91 | 0.69 | 0.95 | 0.72 |
| 917 (all) | 0.97 | 0.82 | 0.97 | 0.84 |

The paper's effect partly transfers to the pretrained SD3 latent. At small $k$ the slow subspace keeps the bar and
drops the arm. But tilt drops with the arm, and by $k$ 42 the arm is back. This contrasts with [13]'s negative result
on frozen DINO.

### 3.2 Variants of the linear family

- **PCA truncation** before whitening, $p \in \{32, \dots, 256\}$.
- **Temporal Mahalanobis** $E = d^\top(\dot C_\Delta + r\bar\lambda I)^{-1}d$: no $k$.
- **Soft slowness weights** $E = \lVert d^\top W R\,\Theta^{-q/2}\rVert^2$.
- **Quadratic SFA** [2]: SFA on $[y, \operatorname{vec}_{i\le j}(y_iy_j)]$, $y$ the top-40 whitened principal
  components (860 features).
- **Convolutional SFA:** one SFA shared over the latent's spatial locations, on the 16-d (1×1) or 64-d (2×2) channel
  patch, linear or quadratic. $E$ sums over locations.

### 3.3 Predictability criteria

- **(a) $P_\text{ctx}$-residual directions.** $\Sigma_r = \mathbb{E}[rr^\top]$, $r = \hat x - x$, over $P_\text{ctx}$
  rollouts on 1,800 random 48-frame chunks of training episodes (2 draws, no lift selection). The generalised
  eigenvectors $\Sigma_r u = \lambda B u$, $B \in \{\dot C_1, \dot C_5, C_w, C\}$, give "large error relative to
  motion". $E = \lVert d^\top U_k\rVert^2$.
- **(b) Deep SFA** [4]: CNN $f$, $\min \mathbb{E}\lVert \tilde f(x_{t+\Delta}) - \tilde f(x_t)\rVert^2$, with $\tilde f$
  z-scored over the batch plus a decorrelation penalty (VICReg's variance and covariance terms [5] are SFA's
  constraints). Also a within-episode version: batches of 32 episodes × 32 frames, features centred per episode.
- **(c) Action-conditioned JEPA** [14] (PFA-like [3]): $\min \lVert g(f(x_t), a_{t:t+5}) - f(x_{t+5})\rVert^2$ +
  VICReg terms, then linear SFA on $f$.

### 3.4 Proprio-conditioned SFA

The arm's appearance is a function of the robot's own state; the bar's tilt *given* that state is not.
- **Features of proprio:** $\phi(p) = [\tilde p,\ 3\sqrt{2/256}\cos(\Omega\tilde p + b)]$, with $\tilde p$ the z-scored
  proprio, $\Omega \sim \mathcal N(0, 0.5^{-2})$ and $b \sim U(0, 2\pi)$. That is 256 random Fourier features [11].
- **Regress out proprio (within-episode):**

$$B = \big(\Sigma^{w}_{\phi\phi} + 10^{-3}I\big)^{-1}\Sigma^{w}_{\phi x}, \qquad \rho_t = x_t - B^\top \phi(p_t).$$

  Proprio explains 28 % of the within-episode latent variance.
- **SFA:** linear SFA on $\rho$ (all second moments follow from the joint moments of $[x, \phi]$), whitened with
  $\operatorname{Cov}(\rho)$, Δt 1, $k$ 16.
- Because $\hat x_t$ and $x_t$ share $p_t$, $\hat\rho - \rho = d$, so $E = \lVert d^\top W_\rho R_{\rho,k}\rVert^2$
  needs no proprio at test time.

### 3.5 Proprio-matched contrastive

**Network.** CNN $f: \mathbb{R}^{16\times8\times8}\to\mathbb{R}^{64}$; write $n(x) = f(x)/\lVert f(x)\rVert$.

**Samples per anchor $x_t$:**
- the positive $x_{t+\delta}$, $\delta \sim U\{\pm1, \pm2\}$, from the same episode;
- **hard negatives** $\mathcal H(t)$: the 32 nearest frames in z-scored proprio space from *other* episodes, from a
  pool of every 4th frame of 1,500 training episodes (median distance 0.1 sd);
- in-batch negatives: the other anchors' positives.

**Loss** (InfoNCE [6], hard negatives [9]), temperature $\tau$:

$$\mathcal L = -\log\frac{e^{n_t\cdot n_{t+\delta}/\tau}}{e^{n_t\cdot n_{t+\delta}/\tau}+\sum_{j\in\mathcal H(t)}e^{n_t\cdot n_j/\tau}+\sum_{b\ne t}e^{n_t\cdot n_{b+}/\tau}},\qquad E_\text{con} = \lVert n(\hat x) - n(x)\rVert^2 .$$

With the arm matched, the hard negatives can only be told apart by the scene: bar pose and, while held, its tilt,
since $c$ differs between episodes. Negatives drawn at (nearly) the anchor's proprio make the objective approximately
a bound on $I(x_t; x_{t+\delta}\mid p_t)$ [7, 10] rather than on the unconditional mutual information. The in-batch
negatives are unconditional, so the estimator is a mixture.

Related: time-contrastive networks [8] (temporal positives, same-sequence negatives) and time-contrastive learning
[16]. Settings: batch 256, AdamW 3e-4, 20k steps. Swept: τ ∈ {0.1, 0.2, 0.3, 0.5, 1.0}, |𝓗| ∈ {8, 16, 32, 64},
δ ≤ {1, 2, 5}.

### 3.6 Decoded-pixel errors

$E_{\text{pix},\sigma} = \lVert G_\sigma * D(\hat x) - G_\sigma * D(x)\rVert^2$ with $G_\sigma$ a Gaussian blur of σ px.
Also linear within-episode SFA in pixel space: 64 px RGB area-pooled ×4 or ×2, fitted on the store's real frames.
These were scored on a row subset: all hold frames plus 10 % of the rest, 2 draws.

### 3.7 Combinations

$$E = \frac{E_\text{slow}}{\bar E_\text{slow}} + w\,\frac{E_2}{\bar E_2},$$

where $\bar E$ is the mean of each term over 4,096 training frame pairs $(x_t, x_{t+5})$, a label-free scale.

### 3.8 Supervised references (use tilt labels; not candidates)

Targets $(\cos 2a, \sin 2a)$ of the image tilt, on 45,723 held frames of training episodes 0–999:
- **linear:** ridge read-out $L$, $E = \lVert L^\top d\rVert^2$;
- **CNN:** same CNN as §3.5, $E = \lVert g(\hat x) - g(x)\rVert^2$.

## 4. Results

### 4.1 Main table (dev / test)

| $E$ | ρ tilt | lift ÷ free | open ÷ pred. | pair ρ | pair ρ fine | AUC fine |
|---|---|---|---|---|---|---|
| MSE $\lVert d\rVert^2$ | 0.56 / 0.57 | 6.4 / 6.1 | 1.05 / 1.13 | 0.57 / 0.59 | 0.23 / 0.33 | 0.61 / 0.66 |
| **[13] $P_\text{slow}$, $C$-whitened, Δt 1, k 42, back** | 0.72 / **0.72** | 17.6 / 14.3 | 1.24 / 1.35 | 0.67 / 0.70 | 0.14 / 0.27 | 0.55 / 0.63 |
| within-episode SFA, Δt 1, k 8, coord | 0.69 / 0.66 | **29.6 / 20.8** | 1.37 / 1.45 | 0.62 / 0.66 | 0.17 / 0.28 | 0.58 / 0.64 |
| within-episode SFA, Δt 1, k 32, coord | 0.72 / 0.68 | 19.4 / 15.6 | **1.38 / 1.56** | 0.68 / 0.70 | 0.15 / 0.26 | 0.56 / 0.62 |
| conv. SFA, 2×2 patch, linear, within, k 4 | **0.74** / **0.72** | 15.6 / 13.1 | 1.19 / 1.32 | 0.62 / 0.63 | 0.16 / 0.24 | 0.57 / 0.61 |
| proprio-conditioned SFA (§3.4), k 16 | 0.73 / 0.69 | 17.9 / 13.9 | 1.29 / 1.49 | **0.74 / 0.74** | 0.15 / 0.22 | 0.57 / 0.60 |
| contrastive (§3.5), τ 0.5, 32 neg., δ ≤ 2 | 0.61 / 0.56 | 6.1 / 5.6 | 1.07 / 1.07 | 0.41 / 0.31 | **0.38** / 0.19 | **0.75** / 0.60 |
| proprio-cond. SFA + 2 × contrastive | 0.75 / **0.72** | 8.9 / 7.7 | 1.18 / 1.26 | **0.75** / 0.73 | 0.30 / 0.22 | 0.68 / 0.61 |
| within-ep. SFA k 32 + 2 × contrastive | **0.76** / **0.72** | 8.6 / 7.6 | 1.20 / 1.27 | 0.70 / 0.70 | 0.30 / 0.25 | 0.68 / 0.63 |
| decoded pixels, σ 1 | 0.42 / 0.43 | 13.9 / 11.8 | 1.05 / 1.18 | 0.63 / 0.65 | 0.32 / **0.48** | 0.68 / **0.76** |
| decoded pixels, σ 4 | 0.61 / 0.59 | 27.5 / 23.2 | 1.10 / 1.38 | 0.71 / 0.73 | 0.24 / 0.36 | 0.62 / 0.68 |
| proprio-cond. SFA + 2 × pixels σ 1 | 0.67 / 0.62 | 20.8 / 15.9 | 1.15 / 1.39 | 0.75 / 0.74 | 0.22 / 0.33 | 0.61 / 0.67 |
| *supervised linear read-out* | *0.77 / 0.72* | *8.1 / 6.5* | *1.56 / 1.57* | *0.93 / 0.95* | *0.58 / 0.60* | *0.83 / 0.82* |
| *supervised CNN read-out* | *0.98 / 0.98* | *58 / 56* | *1.71 / 1.80* | *1.00 / 1.00* | *0.99 / 0.99* | *1.00 / 1.00* |

### 4.2 Variants that did not help (dev / test)

| $E$ | ρ tilt | lift ÷ free | pair ρ | pair ρ fine |
|---|---|---|---|---|
| PCA-256 before whitening, k 32 | 0.66 / 0.68 | 15.8 / 12.7 | 0.62 / 0.64 | 0.12 / 0.23 |
| temporal Mahalanobis, Δt 1, r 1 | 0.53 / 0.49 | 5.9 / 5.5 | 0.53 / 0.54 | 0.19 / 0.28 |
| soft slowness weights, q 2 | 0.68 / 0.63 | 13.5 / 10.9 | 0.53 / 0.52 | 0.15 / 0.28 |
| quadratic SFA [2], within, k 8 | 0.59 / 0.59 | 36.6 / 28.6 | 0.73 / 0.68 | 0.21 / 0.38 |
| conv. SFA 1×1, quadratic, k 8 | 0.59 / 0.57 | 7.8 / 7.2 | 0.55 / 0.54 | 0.20 / 0.27 |
| $P_\text{ctx}$-residual directions ÷ $\dot C_1$, k 64 (§3.3a) | 0.53 / 0.45 | 6.7 / 5.5 | 0.61 / 0.63 | 0.16 / 0.25 |
| $P_\text{ctx}$-residual directions ÷ $C_w$, k 64 | 0.20 / 0.14 | 3.7 / 3.3 | 0.12 / 0.10 | 0.11 / 0.12 |
| deep SFA [4], d 32 (whole bench, no split) | 0.29 | 16.5 | 0.28 | 0.04 |
| within-episode deep SFA, d 32 | 0.43 / 0.41 | 15.8 / 15.2 | 0.63 / 0.61 | 0.21 / 0.32 |
| JEPA [14], d 32 (whole bench) | 0.53 | 18.1 | 0.37 | 0.09 |
| top proprio-unexplained variance, k 16 | 0.26 / 0.21 | 4.1 / 3.8 | 0.21 / 0.13 | 0.17 / 0.19 |
| SFA on contrastive features | 0.59 / 0.54 | 4.9 / 4.7 | 0.37 / 0.35 | 0.28 / 0.15 |
| pixel-space within-episode SFA (pool 4, k 32) | 0.64 / 0.58 | 26.1 / 20.5 | 0.68 / 0.68 | 0.16 / 0.26 |

## 5. Findings

1. **Slowness transfers to pretrained SD3 latents.** The paper's linear $P_\text{slow}$ (Δt 1, $k$ 42) raises ρ tilt
   from 0.57 to 0.72 on test, the same as a linear read-out trained on tilt labels. It also gets 2.3× more of the
   error into lifts (lift ÷ free 6 → 14). Δt 1 beats Δt 5 throughout.
2. **Nothing beat it on test ρ tilt.** The best dev variants reach 0.74–0.76 on dev and 0.72 on test. The additions
   help other scores:
   - within-episode whitening: open ÷ pred. 1.35 → 1.56, the largest label-free value (the realised-outcome label
     reaches 2.07);
   - proprio conditioning: pair ρ 0.70 → 0.74.
3. **$P_\text{ctx}$'s own residual is the wrong guide.** The directions where its error is largest relative to motion
   are its own artifacts (blur), not hidden state: ρ tilt 0.14–0.45 on test.
4. **The proprio-matched contrastive gain on fine tilt was a selection artefact.** All 8 checkpoints beat MSE on dev
   fine (0.30–0.39 vs 0.23) and all 8 lose on test (0.13–0.27 vs 0.33). With the score's dev–test r of 0.69, choosing
   by dev fine overfit.
5. **The only fine-tilt gain on both halves is decoded-pixel MSE (σ 1):** fine 0.48 vs 0.33 and AUC 0.76 vs 0.66 on
   test, with no training. Its ρ tilt is low (0.43). Mixing it with the slow error trades one score for the other.
6. **The remaining gap is nonlinear.** The supervised CNN reaches 0.98 / 0.99 / 1.00. Every label-free nonlinear map
   tried either did not beat the linear projection on ρ tilt or did not hold on test: deep SFA, within-episode deep
   SFA, JEPA, quadratic and convolutional SFA, contrastive.

## 6. Caveats

- **Selection.** Variants were chosen on dev; test was looked at for the shortlist only. Several dev-best rows (dev
  ρ tilt 0.74–0.76) regress to 0.72 on test, the same as the unmodified [13] projection.
- **The tilt reader runs on decoded frames,** for both prediction and real. Blurry predictions can bias $a(\cdot)$;
  the bias is the same for every $E$.
- **Proprio is listed in the store's `privileged_keys`.** It is the robot's own state and carries no information
  about $c$, but it is not an image input.
- **The pixel rows** use a row subset and 2 of the 4 draws (§3.6).
- **One environment.** OGBar only; the drawercube with its slot reader is the obvious second bench.
- **Pairs are real frames.** The pair test scores real frames, not predictions; arm differences there are larger than
  in $P_\text{ctx}$'s residuals.

## 7. Recommendation and next step

**Recommendation.** For stage 4, use a linear slow error: the paper's $P_\text{slow}$ (Δt 1, $k$ 42), or within-episode
SFA ($k$ 8–32) when open-vs-predictable separation matters. These are a closed-form 1,024 × $k$ matrix, frozen and
differentiable. They are suited to *ranking which predicted frames carry hidden-state error* (detector label, loss
weighting), not to measuring tilt finely.

The three uses from [SLOW_ERROR.md](SLOW_ERROR.md) §4 stage 4 all need a go:
- world-model loss term;
- P_z→future target space;
- label for the error classifier $g$.

## References

1. L. Wiskott, T. J. Sejnowski. Slow feature analysis: unsupervised learning of invariances. *Neural Computation* 14(4), 2002.
2. P. Berkes, L. Wiskott. Slow feature analysis yields a rich repertoire of complex cell properties. *Journal of Vision* 5(6), 2005.
3. S. Richthofer, L. Wiskott. Predictable feature analysis. *ICMLA*, 2015 (arXiv:1311.2503).
4. M. Schüler, H. D. Hlynsson, L. Wiskott. Gradient-based training of slow feature analysis by differentiable approximate whitening. *ACML*, 2019.
5. A. Bardes, J. Ponce, Y. LeCun. VICReg: variance-invariance-covariance regularization for self-supervised learning. *ICLR*, 2022.
6. A. van den Oord, Y. Li, O. Vinyals. Representation learning with contrastive predictive coding. arXiv:1807.03748, 2018.
7. B. Poole, S. Ozair, A. van den Oord, A. Alemi, G. Tucker. On variational bounds of mutual information. *ICML*, 2019.
8. P. Sermanet et al. Time-contrastive networks: self-supervised learning from video. *ICRA*, 2018.
9. J. Robinson, C.-Y. Chuang, S. Sra, S. Jegelka. Contrastive learning with hard negative samples. *ICLR*, 2021.
10. M. Wu, M. Mosse, C. Zhuang, D. Yamins, N. Goodman. Conditional negative sampling for contrastive learning of visual representations. *ICLR*, 2021.
11. A. Rahimi, B. Recht. Random features for large-scale kernel machines. *NeurIPS*, 2007.
12. P. Esser et al. Scaling rectified flow transformers for high-resolution image synthesis (Stable Diffusion 3). *ICML*, 2024.
13. Bui, Pippos, Dayoub. Slow-feature goal scoring for planning and steering manipulation policies with world models ("LCoWM"). Manuscript.
14. Y. LeCun. A path towards autonomous machine intelligence (JEPA). OpenReview, 2022.
15. B. Chen et al. Diffusion forcing: next-token prediction meets full-sequence diffusion. *NeurIPS*, 2024.
16. A. Hyvärinen, H. Morioka. Unsupervised feature extraction by time-contrastive learning and nonlinear ICA. *NeurIPS*, 2016.
17. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. Flow matching for generative modeling. *ICLR*, 2023.

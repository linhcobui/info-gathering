# Rate annealing with a Gaussian memory $z$ (plan)

Status: **done** (ran 2026-12-01 → 03; results in [RATE_ANNEALING_RESULTS.md](RATE_ANNEALING_RESULTS.md)). The Gaussian sibling of [RATE_ANNEALING.md](RATE_ANNEALING.md). What actually runs:
[RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md). Differences from this plan: σ₀ = 0.5 from a label-free
calibration (not −8), a per-dimension gain g on μ, noise head frozen while λ = 0, posterior trained with MSE on
(μ, log σ²) rather than a KL, active dimensions counted by per-dimension channel information, 16 stages of 1,500 steps.

Everything not listed here is the same as there: data (`sg04s`), reference run R0, step budget (45k), schedule shape,
measurements, figures and the metallurgy reading. That includes the free energy $F = D - T\,\mathcal H(h\mid z)$,
the heating curve, quench-and-look holds, the common tangent, hysteresis, and fast vs slow ramps.

**The one change.** The memory is a Gaussian, $z_t \sim \mathcal N\big(\mu(h_t),\ \mathrm{diag}\,\sigma^2(h_t)\big)$,
not a deterministic vector. There is no hand-set resolution σ: the model learns its own noise for each dimension, and
the rate is an ordinary mutual information in nats.

---

## 1. Notation (only what is new)

| Symbol | Meaning |
|---|---|
| $\mu_t$ | mean of the memory: the teacher's register output, RMS-normalised as now (`normalize_mem`) |
| $\log\sigma_t^2$ | per-dimension log-variance from a new linear head on the same register output, clamped to $[-8, 4]$ |
| $z_t$ | a sample, $z_t=\mu_t+\sigma_t\odot\varepsilon$, $\varepsilon\sim\mathcal N(0,I)$ (reparameterised); the decoder reads $z_t$ |
| $q(z\mid h)$ | $\mathcal N(\mu(h),\mathrm{diag}\,\sigma^2(h))$, the memory's distribution given a history |
| $R^{\mathrm{KL}}$ | $\frac1B\sum_i \mathrm{KL}\big(q(z\mid h_i)\,\Vert\,\mathcal N(0,I)\big)$, the classical VIB rate |
| $\hat I$ | Monte Carlo estimate of $I(h;z)$ on the batch (Section 2) |

## 2. Rates

**Classical (VIB, Alemi et al. 2017):**
$$R^{\mathrm{KL}} = I(h;z) + \mathrm{KL}\big(\bar q\,\Vert\,\mathcal N(0,I)\big),$$
where $\bar q$ is the average of $q(z\mid h)$ over histories. It is an upper bound: it also charges for the shape of
$\bar q$, so three ball blobs cost extra even when they hold only the ball. On $b$ this bound alone was not enough
(KL only: eval v2 unseen 0.86; with $\min I$: 1.00; [CARRIED_B.md](CARRIED_B.md)).

**Monte Carlo, leave one out (the "mix" estimator that worked on $b$):**
$$\hat I=\frac1B\sum_{i=1}^{B}\Big[\log q(z_i\mid h_i)-\log\frac{1}{B-1}\sum_{j\neq i}q(z_i\mid h_j)\Big],\qquad z_i\sim q(\cdot\mid h_i).$$
- The second term estimates the marginal density at $z_i$ from the batch's other memories. This is the
  leave-one-out upper-bound form of Poole et al. 2019 (Eq. 13; the name "L1Out" is from Cheng et al. 2020). Their bound
  assumes codes sampled from the encoder and independent anchors; they report large bias and variance at small batch. Same derivation as in [minimality_of_expression.tex](minimality_of_expression.tex).
- It has no $\log B$ cap (the self term is left out).
- In 512 dimensions, the log-densities are large, and each anchor's sum is dominated by its nearest neighbour. While
  the noise is small relative to the gaps between codes, $\hat I$ is large and mostly pulls nearest neighbours together
  and widens $\sigma$. That is the intended pressure, but expect high variance early.

**Why the Gaussian removes two problems of the deterministic plan.**
1. **No σ to choose.** The resolution is $\sigma(h)$, learned per dimension.
2. **No rate cheating, so no spectral norm.** The noise is really there in what the decoder reads. By data
   processing, no reader, however sensitive, can get more about $h$ out of $z$ than $I(h;z)$. The adapter is still
   needed (Section 3), but nothing has to limit its sensitivity.

**A new observable: active dimensions** (Burda et al. 2016). Burda et al. call dimension $d$ active if the variance across
inputs of its posterior mean exceeds 10⁻². With our σ₀ = 0.5 we use the noise-relative version: active if
$\tfrac12\log(1+\mathrm{Var}(\mu_d)/\overline{\sigma_d^2}) > 0.01$ nats (an average-KL-to-N(0,1) rule would count every
dimension as active). As λ rises, dimensions should switch off in groups. That gives a
cleaner order parameter for the phase diagram than the probes alone, because the $b$ run showed the probes can miss
what was dropped.

## 3. Model changes (on `SmtSD3`)

- **Variance head.** `Linear(512 → 512)` on the register output → $\log\sigma^2$, with bias initialised to $-8$
  ($\sigma \approx 0.018$ per dimension against an RMS of 1). At the start the memory is effectively R0's deterministic
  $z$, so a run started from R0 sees R0's losses at step 0.
- **Decoder.** It reads the sample $z_t$ through the adapter $\tilde z = z + A(z)$: a zero-initialised residual MLP
  512→512→512, without spectral norm. The decoder is frozen as in M1. The adapter is what lets merged and noisier codes
  stay readable, since $z$ enters only as token 0 and no decoder weights belong to $z$ alone.
- **Posterior.** $f_{\mathrm{post}}(z_t, x_{t+1}, a_t)$ outputs a Gaussian $(\mu', \log\sigma'^2)$ from a sampled
  $z_t$. The loss is
  $$\mathcal L^{\mathrm{dyn}} = \mathrm{KL}\big(q(z_{t+1}\mid h_{t+1})\,\Vert\,\mathcal N(\mu',\sigma'^2)\big),$$
  with both sides live, as now. The carried belief is the pair $(\mu, \sigma)$; the world model is fed a sample.
- **Uniformity.** It acts on the unit-normalised mean $\mu$, as now on $z$, and is ramped down the same way.

## 4. Experiments (45k steps each, batch 128, `sg04s`)

The runs form a grid: rate (upper bound vs Monte Carlo) × how the rate weight is applied.

| | **upper bound** $R^{\mathrm{KL}}$ (KL to $\mathcal N(0,I)$) | **Monte Carlo** $\hat I$ (no KL to the prior) |
|---|---|---|
| fixed weight, from scratch | **B1-G** | **B1-G′** |
| annealed, from scratch (classical KL annealing) | **B2-G** | B2-G′ (optional) |
| annealed, from the sufficient R0 | M1-G-KL | **M1-G** (the method) |

- Reading across a row: does the estimator matter?
- Reading down a column: B1 → B2 asks whether annealing alone rescues the from-scratch run; B2 → M1 asks whether
  starting from a sufficient memory is what makes it work.

### B1-G: upper bound (classical VIB), fixed β, from scratch (should fail)
$$\mathcal L = D + \mathcal L^{\mathrm{dyn}} + \beta\,R^{\mathrm{KL}},\qquad \beta\in\{0,\ 10^{-4},\ 10^{-3},\ 10^{-2}\},\quad \text{no uniformity}.$$

**Prediction: posterior collapse at every β** (the classic VAE failure when the decoder can predict without the latent, as with Bowman et al. 2016's text VAEs, where annealing alone also failed; the term "posterior collapse" is later).
$\mu$ becomes the same for every history, $\sigma \to 1$, $R^{\mathrm{KL}} \to 0$, and memory gain is 0. The decoder
sees the future frames, so it does not need $z$, and the rate term and $\mathcal L^{\mathrm{dyn}}$ both prefer a constant
memory.
- At $\beta=0$ nothing pushes $\sigma$ up, but nothing holds $\mu$ apart either. Expect the same collapse as the
  deterministic runs without uniformity.
- Failure is defined as in [RATE_ANNEALING.md](RATE_ANNEALING.md) §4.1 (no run both sufficient and more minimal than R0).

### B1-G′: Monte Carlo estimate (no KL to the prior), fixed λ, from scratch
The same as B1-G with $\lambda\hat I$ instead of $\beta R^{\mathrm{KL}}$, λ ∈ {1e-4, 1e-3, 1e-2}. This separates "wrong
rate" from "wrong schedule": if this collapses too, the schedule is what matters.

### B2-G: classical KL annealing, from scratch (the textbook fix; should still fail)
The upper bound $R^{\mathrm{KL}}$ as in B1-G, but with its weight annealed: β = 0 for the first 20k steps, then the
same staged schedule as M1-G for 25k. No uniformity at any point.
- This is KL annealing / warm-up (Bowman et al. 2016; Sønderby et al. 2016). In Bowman et al.'s setting (a decoder that
  does not need the latent) annealing alone did not prevent collapse; they also needed word dropout.
- It is aligned with M1-G-KL so that the only difference between them is the first 20k steps: no uniformity (B2-G)
  vs R0's uniformity 0.1 (M1-G-KL).
- **Prediction: it collapses during the β = 0 warm-up**, like every run without uniformity. The textbook cure works
  when the decoder needs the latent from the start (e.g. text VAEs). Ours sees the future frames, so it doesn't.
- **B2-G′ (optional)** is the same with $\hat I$ instead of $R^{\mathrm{KL}}$. It is only worth running if B2-G
  surprises us and does not collapse.

### M1-G: anneal from a sufficient memory
Start from R0 at step 20k. Add the variance head (bias −8) and the adapter at zero, then run 25k steps:

| Steps after R0 | uniformity $\alpha$ | rate weight λ (on $\hat I$) | decoder | adapter, variance head |
|---|---|---|---|---|
| 0–5k | 0.1 → 0, linear | 0 | lr 3e-4 → 0, cosine; frozen after | trainable |
| 5k–25k | 0 | $\lambda_0\cdot 2^{k}$ in stage $k=0..9$, 2k steps each | frozen | trainable |

- **λ₀ is set from the run, not by hand.** At 5k, measure $D$ and $\hat I$, then set $\lambda_0\hat I = 0.01\,D$
  (rate term = 1 % of the distortion, as for $b$). The scale of $\hat I$ in 512 dimensions is unknown until measured.
- Teacher, posterior, variance head and adapter train at a constant lr 3e-4. Keep a checkpoint every 1k steps.

**Known relative.** Raising the KL weight from 0 is KL annealing / warm-up (Bowman et al. 2016; Sønderby et al. 2016;
cyclical annealing, Fu et al. 2019), the standard fix for posterior collapse. Starting from an informative latent is
not new either: Sønderby's warm-up starts as a plain autoencoder (weight 0), and Fu's later cycles start from an
informative latent. What differs here:
- the start is a memory made sufficient by a separate objective (uniformity), which is then switched off;
- the rate is $I$, not KL to the prior;
- we stop where the reward breaks;
- we read the result as a phase diagram.

### Variants
- **M1-G-KL:** the same anneal with $R^{\mathrm{KL}}$ instead of $\hat I$. Does the estimator matter on $z$, as it did on $b$?
- **M1-G-fast, holds, cooling:** as M1 in [RATE_ANNEALING.md](RATE_ANNEALING.md) §4.2. There is no σ axis, since σ is learned.

(Superseded by [RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md) §5: the checkpoint is chosen by the label-free λ\* rule; the factor probes only *describe* it and never select it.) **Success:** as M1. At some λ, reveal accuracy is ≥ 0.78 while time bin and total swaps fall to chance, and the reward
MLP on $\mu$ beats R0 on eval v2 unseen (R0: 4 unseen 0.24, 5–8 ≤ 0.27).

## 5. Extra measurements (on top of RATE_ANNEALING.md §5)

| Measure | Definition |
|---|---|
| $\hat I$ | Section 2, on 16 random batches of 128 monitor anchors, one sample per anchor |
| $R^{\mathrm{KL}}$ and the shape term | $R^{\mathrm{KL}}$ only. (Not $R^{\mathrm{KL}} - \hat I$ as a shape-term estimate: $\hat I$ overstates badly above ~½ log B, so the difference can be hugely negative; [RATE_ESTIMATOR_CHECKS.md](RATE_ESTIMATOR_CHECKS.md).) |
| active dimensions | number of $d$ with batch-mean $\mathrm{KL}_d > 0.01$ nats |
| noise level | median $\sigma_d$ over anchors, active dimensions only |
| probes | factor read-outs and the reward MLP on $\mu$ (the belief's centre), and on a sample, to see how much the noise costs |

## 6. The figure

A mock with synthetic curves (no runs) is at
`figures/rate_annealing/mock_anneal_figure.png`; the script is in the session scratchpad. Four panels:

- **A. Furnace program.** Temperature $T=\lambda-\alpha$ (rate weight minus uniformity weight, symlog) against
  optimiser step, one line per run: M1 / M1-G slow heating, M1-fast quench, M1-cool going back down, B2-G from scratch,
  and B1 / B1-G fixed. It shows how each run was "cooked", the way a heat-treatment chart does.
- **B. Phase diagram.** Each factor's probe accuracy, normalised so 0 = chance and 1 = R0, against $\log\lambda$
  during M1's heating. Each fact melts at its own critical λ. The cooling pass is drawn thin, to show hysteresis.
  A strip underneath names the phase in each interval ("all", "−time", …, "ball only", "lost").
- **C. Heat capacity and active dimensions.** $C=\Delta D/\Delta\log\lambda$ for M1, and active dimensions for M1-G
  (log axis), on the same λ axis as B. Transitions should line up as spikes in $C$ and steps in active dimensions.
- **D. Rate–distortion plane.** $\hat I$ (nats) against $D - D_{\mathrm{R0}}$ for the M1 holds, with their lower
  convex hull. Each corner is a phase, and minus the slope of each segment is that transition's critical λ. M1-fast
  points sit above the hull (stuck). B1 / B1-G / B1-G′ / B2-G sit at the collapsed corner: rate 0, high distortion.

## 7. Cost

About the same as the deterministic plan: B1-G 4 runs + B1-G′ 3 runs ≈ 9 h, B2-G ≈ 1¼ h, M1-G and M1-G-KL ≈ 45 min
each, holds and cooling ≈ 2 h, plus probes. The from-scratch runs can stop as soon as `z_spread` is near 0. Nothing
launches without a go.

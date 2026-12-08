# Rate estimator checks

Status: **done** (2026-12-02). These are tests of the batch estimators of $I(h;z)$ in
[`src/world_model/models/smt_sd3/rate.py`](../src/world_model/models/smt_sd3/rate.py) on synthetic data where the true
information is known. The estimators are meant to be used as training losses ([RATE_ANNEALING.md](RATE_ANNEALING.md),
[RATE_ANNEALING_GAUSSIAN.md](RATE_ANNEALING_GAUSSIAN.md)). `rate.py` was not changed, and **no bug was found in it**.

- Script: [`scripts/check_rate_estimators.py`](../scripts/check_rate_estimators.py). CPU only; 12 min on 16 cores of
  a shared, loaded machine.
- Full tables: [tables.md](../outputs/rate_estimator_checks/tables.md). Raw per-batch values:
  [results.json](../outputs/rate_estimator_checks/results.json).
- Figure: [gaussian_channel.png](../figures/rate_estimator_checks/gaussian_channel.png).

**Every number below is the mean ± standard deviation over 200 independent random batches**, in nats, unless the
table says otherwise. The batch size is B = 128 unless stated, and d = 512 dimensions throughout.

## Symbols

| Symbol | Meaning |
|---|---|
| $h_i$ | the history of batch row $i$ ($i = 1..B$), one memory per history |
| $\mu_i$, $\sigma^2$ | mean and per-dimension variance of the Gaussian memory, $z_i \sim \mathcal N(\mu_i, \sigma^2 I)$; $\text{logvar} = \log\sigma^2$ |
| $u_i$ | $z_i/\lVert z_i\rVert$, the deterministic code on the unit sphere (what `rate_det` reads) |
| `rate_mc` | leave-one-out estimate: $\frac1B\sum_i[\log q(z_i\mid h_i) - \log\frac{1}{B-1}\sum_{j\ne i} q(z_i\mid h_j)]$ |
| `rate_det(σ)` | $\frac1B\sum_i -\log[\frac{1}{B-1}\sum_{j\ne i} e^{-\lVert u_i-u_j\rVert^2/2\sigma^2}]$; it targets $I(h; u+\varepsilon)$, $\varepsilon\sim\mathcal N(0,\sigma^2 I)$ |
| `rate_kl` | $\frac1B\sum_i \mathrm{KL}(\mathcal N(\mu_i,\sigma^2 I)\,\Vert\,\mathcal N(0,I))$, the VIB upper bound |
| `channel_info` | sum over dimensions of $\tfrac12\log(1 + \mathrm{Var}_{\text{batch}}(\mu_{\cdot u})/\mathrm{mean}_{\text{batch}}\,\sigma^2_{\cdot u})$ |
| $k$ | number of informative dimensions (Case 1) |
| $K$ | number of distinct memory means (clusters) in the population (Case 2) |
| $d'$ | separation of two cluster means ÷ noise sd ($\approx\sqrt2/\tau$ for unit-norm means and noise sd $\tau$) |
| singletons | fraction of batch rows that are the only member of their cluster in that batch |

## Case 1: Gaussian channel (continuous histories)

**Setup.** $h \sim \mathcal N(0, I)$ on $k$ of the 512 dimensions and exactly 0 on the others; $z = h + \mathcal N(0,\sigma^2 I)$
on all 512 dimensions. The true value is $I = \tfrac k2\log(1+1/\sigma^2)$. The estimators get
$\mu = h$ and $\text{logvar} = \log\sigma^2$. The noise σ is chosen so that the true I runs from 0.05 to 300 nats, with
logvar ≥ −14 (the model's clamp).

**rate_mc** (estimate and bias = mean estimate − true I):

| k | true I | rate_mc, B = 128 | bias | rate_mc, B = 512 | bias |
|---|---|---|---|---|---|
| 1 | 0.05 / 0.2 / 1 | 0.049 ± 0.026 / 0.200 ± 0.049 / 1.02 ± 0.09 | ≤ 0.02 | | |
| 1 | 3 | 3.86 ± 0.84 | +0.86 | | |
| 1 | 7 (logvar −14) | 3107 ± 3605 | +3100 | | |
| 4 | 3 / 10 / 28 | 3.27 ± 0.18 / 55.2 ± 4.3 / 4.2e5 | +0.27 / +45 / +4.2e5 | | |
| 16 | 1 | 1.03 ± 0.11 | +0.03 | 1.00 ± 0.06 | +0.001 |
| 16 | 3 | 3.25 ± 0.21 | +0.25 | 3.11 ± 0.10 | +0.11 |
| 16 | 10 | 16.0 ± 0.7 | +6.0 | 13.7 ± 0.3 | +3.7 |
| 16 | 30 | 251 ± 8 | +221 | 206 ± 4 | +176 |
| 16 | 100 | 1.62e6 ± 6e4 | +1.6e6 | 1.31e6 ± 2e4 | +1.3e6 |
| 64 | 3 / 10 / 30 / 100 / 300 | 3.22 / 13.3 / 61.3 / 895 / 4.9e5 | +0.22 / +3.3 / +31 / +795 / +4.9e5 | | |

- **Up to about 1 nat it is unbiased** (|bias| ≤ 0.03), for every k. The small bias there matches the second-order
  prediction $(e^{2I}-1)/(2(B-1))$ (0.025 nats at I = 1, B = 128).
- **Above about 0.5 log B (≈ 2.4 nats at B = 128) it over-estimates, and from ~10 nats it blows up.** It was never
  significantly below the truth, so in practice it behaves as an upper bound.
- In the blown-up regime, the sum over $j\neq i$ is dominated by the nearest other history. The value is then about
  (nearest-neighbour distance)² / (2σ²): it grows like $1/\sigma^2$, not like $\log(1/\sigma)$.
- **B = 512 barely helps.** At k = 16 and I = 10 the estimate goes from 16.0 to 13.7; at I = 30, from 251 to 206.
  The reachable range grows only like $\tfrac12\log B$.
- The sd is small relative to the mean everywhere except k = 1 at high I. There, one close pair in the batch decides
  the value (3107 ± 3605).

**channel_info and rate_kl** (same batches):

| k | true I | channel_info sum | rate_kl | rate_kl − true I (closed form) | of which from the 512 − k empty dims |
|---|---|---|---|---|---|
| 1 | 1 | 0.994 ± 0.059 | 259 | 258 (258) | 258 |
| 16 | 0.05 | 0.050 ± 0.002 | 39,286 | 39,286 (39,286) | 38,050 |
| 16 | 1 | 0.998 ± 0.031 | 1,158 | 1,157 (1,157) | 1,115 |
| 16 | 10 | 9.98 ± 0.19 | 88.4 | 78.4 (78.4) | 77.9 |
| 64 | 30 | 29.9 ± 0.31 | 53.6 | 23.6 (23.6) | 18.9 |
| 64 | 300 | 300.0 ± 0.5 | 2,176 | 1,876 (1,876) | 1,876 |

- **channel_info matches the truth** to within 0.3 nats at every I from 0.05 to 300, with a tiny low bias. This holds
  only when the dimensions are independent.
- **Redundant code.** One scalar signal was copied into 16 dimensions, so the true $I = \tfrac12\log(1+16/\sigma^2)$.
  channel_info then over-counts: 1.04× at I = 0.05, 2.7× at I = 1, 8.7× at I = 3 and 12.8× at I = 7. The reason is
  that it sums per-dimension terms and ignores correlations. rate_mc is right on the same data up to 1 nat (1.03 ± 0.08
  at I = 1).
- **rate_kl equals its closed form exactly**, with sd < 0.6 nats. Its excess over the truth is
  $\mathrm{KL}(q(z)\Vert\mathcal N(0,I))$. That excess is dominated by the dimensions that carry nothing but whose noise
  is not at the prior scale: each of them costs $\tfrac12(\sigma^2-1-\log\sigma^2)$. So rate_kl tracks I only when
  every dimension's total variance is close to 1.

## Case 2: discrete histories (h = cluster id)

**Setup.** There are K cluster means $m_c$: random unit vectors in 512 dimensions, almost orthogonal, so
$\lVert m_c-m_{c'}\rVert\approx\sqrt2$. Every history in cluster c has the same mean $\mu_i = m_c$. The batch draws
cluster ids i.i.d. uniform ("iid"), or exactly B/K per cluster ("balanced").
- **"420k distinct"** is our regime: K = 420,000 histories, and every batch row is a different one, so all rows are
  singletons.
- **The truth** is $I(c;\, m_c+\text{noise})$, computed by Monte Carlo with the exact mixture over all K means:
  20,000 samples for K ≤ 32 (standard error ≤ 0.023), and 1,000 samples for 420k (standard error ≤ 0.09).
- **rate_mc** gets $z = m_c + \tau\,\text{noise}$ with $\tau = \sqrt2/d'$. **rate_det** gets the noiseless means
  $m_c$ and is compared with $I(c;\, m_c+\sigma\varepsilon)$.

**rate_mc** (cells: estimate [true I]):

| K, design | singletons | d' = 1 | d' = 4 | d' = 8 | d' = 32 | d' = 1750 (≈ logvar −8 on RMS-1 means) |
|---|---|---|---|---|---|---|
| 1 (all equal) | 0 | | | | 0.000 [0] | |
| 2 iid | 0 | 0.11 [0.12] | 0.64 [0.64] | 0.70 [0.69] | 0.70 [0.69] | 0.70 [0.69] |
| 8 iid | 0 | 0.22 [0.21] | 1.80 [1.77] | 2.11 [2.08] | 2.11 [2.08] | 2.11 [2.08] |
| 32 balanced | 0 | 0.24 [0.25] | 2.85 [2.67] | 3.74 [3.46] | 3.75 [3.47] | 3.75 [3.47] |
| 32 iid | 0.018 | 0.23 [0.25] | 2.77 [2.67] | 3.92 ± 0.18 [3.46] | 11.7 ± 4.8 [3.47] | 24,691 ± 14,352 [3.47] |
| 420k distinct | 1 | 0.25 [0.25] | 4.42 ± 0.25 [4.04] | 21.3 ± 0.5 [12.1] | 434 ± 2 [12.9] | 1.36e6 ± 3e3 [12.9] |
| 32 iid, B = 512 | 0.000 | | 2.69 [2.67] | | 3.50 [3.47] | |
| 420k distinct, B = 512 | 1 | | 4.20 [4.04] | | 421 [12.9] | |

- **When every cluster has ≥ 2 members in the batch, rate_mc ≈ log K**, at any noise level. The small excess is a
  finite-B effect: for balanced K = 32 it is $\log(127/3) = 3.75$ against the true 3.47.
- **One singleton is enough to break it.** In K = 32 iid, only 1.8 % of rows are singletons, yet the mean is
  24,691 ± 14,352 against the truth 3.47. Each singleton contributes ≈ separation²/(2τ²).
- **Our regime (all rows distinct) is accurate only when the noise is large** (d' ≤ 4, true I ≲ 4 nats). At the
  planned starting noise it reads 1.4 million nats for 12.9 true nats. B = 512 does not change this (421 vs 434 at
  d' = 32).

**rate_det** on the noiseless means (cells: estimate [true $I(c; m_c+\sigma\varepsilon)$]):

| K, design | σ = 0.1 | σ = 0.35 | σ = 0.5 | σ = 0.7 |
|---|---|---|---|---|
| 1 (all equal) | | | 0.000 [0] | |
| 2 iid | 0.70 [0.69] | 0.70 [0.64] | 0.68 [0.51] | 0.58 [0.35] |
| 8 iid | 2.11 [2.08] | 2.11 [1.79] | 1.98 [1.26] | 1.44 [0.76] |
| 32 balanced | 3.75 [3.47] | 3.73 [2.69] | 3.18 [1.67] | 1.90 [0.93] |
| 32 iid (1.8 % singletons) | 5.20 ± 0.86 [3.47] | 3.65 [2.69] | 3.06 [1.67] | 1.86 [0.93] |
| 420k distinct | 92.8 [12.9] | 8.10 [3.94] | 3.98 [1.94] | 2.04 [1.02] |
| 420k distinct, B = 512 | 92.0 [12.9] | | 3.98 [1.94] | |

- **Identical codes give exactly 0, and well-separated clusters with ≥ 2 members give ≈ log K** (σ = 0.1 column).
- **Once σ is comparable to the gaps, it over-estimates.** For example, K = 8 at σ = 0.5 reads 1.98 against 1.26. The
  pairwise-KL form (Kolchinsky & Tracey) is an *upper bound* on $I(h;u+\varepsilon)$, not an estimate of it.
- **In our regime (all distinct) it reads ≈ 1/σ² = the geometry cap**, about 2× the true value at σ ≥ 0.35.
  - No code of unit norm can carry more than the Gaussian-channel capacity $\tfrac d2\log(1+1/(d\sigma^2))$: 1.99 nats
    at σ = 0.5, 4.05 at σ = 0.35. The truths 1.94 and 3.94 sit just under it.
  - So the reference run's $\hat I_{1/2}\approx 3.9$ ([RATE_ANNEALING.md](RATE_ANNEALING.md) §2) means at most ~2 nats
    of real information at that resolution.
- With the self term kept (the original K&T form; my code, not in rate.py), the value is capped at log B = 4.85 and
  read 4.85 for the 420k case at σ = 0.1. Leaving the self term out removes the cap, as the docstring says, but what
  replaces it is a nearest-neighbour distance, not $\log K$.

**channel_info and rate_kl on clusters.**
- channel_info is fine at d' ≤ 2. Beyond that, it grows without bound: K = 2 at d' = 1750 reads 1,564 against 0.69. It
  behaves as the Gaussian capacity of the per-dimension spread, which upper-bounds I for any input.
- rate_kl depends only on τ: 1,342 nats at d' = 32 and 3,390 at d' = 1750, for every K, including K = 1, where the
  true I is 0.

## Case 3: Jensen check, rate_det(σ = 0.5) ≥ −uniformity_loss

The comparison is with `uniformity_loss` (smt_prelim/blocks.py, $\log\mathrm{mean}_{i\ne j}e^{-2\lVert u_i-u_j\rVert^2}$)
on the same batch. "Gap" = rate_det(0.5) + uniformity_loss.

| codes | B | rate_det(0.5) | −uniformity_loss | gap | smallest gap | batches with gap < 0 |
|---|---|---|---|---|---|---|
| random (i.i.d. Gaussian, normalised) | 128 | 3.98 ± 0.002 | 3.98 ± 0.002 | 1.2e-4 ± 1.7e-5 | 8.2e-5 | 0 / 200 |
| 8 clusters, spread 0.33 | 128 | 2.31 ± 0.02 | 2.30 ± 0.02 | 0.019 ± 0.009 | 2.6e-3 | 0 / 200 |
| 32 clusters, sizes ∝ 1/rank | 128 | 2.76 ± 0.09 | 2.48 ± 0.13 | 0.285 ± 0.052 | 0.16 | 0 / 200 |
| random | 512 | 3.98 ± 0.0005 | 3.98 ± 0.0005 | 3.1e-5 ± 2.8e-6 | 2.4e-5 | 0 / 200 |
| 32 clusters, sizes ∝ 1/rank | 512 | 2.76 ± 0.04 | 2.49 ± 0.06 | 0.270 ± 0.026 | 0.21 | 0 / 200 |

- **The claim holds in all 1,000 batches.** The gap is negligible for evenly spread codes and reaches ~0.3 nats when
  cluster sizes are very uneven.
- **Caveat:** uniformity_loss subsamples 512 rows, so the inequality is exact only for B ≤ 512.

## Case 4: numerics

**Inputs.** For B = 128 and B = 512, with d = 512 and RMS-1 means $\mu$, four input settings:
- logvar drawn uniformly from [−14, 4] for each entry;
- logvar = −14 everywhere;
- logvar = +4 everywhere;
- all means identical, logvar = −14.

**Values and gradients.**
- All values are finite.
- All gradients (rate_mc with respect to μ, logvar and z, through $z=\mu+e^{\text{logvar}/2}\varepsilon$; rate_kl and
  channel_info with respect to μ and logvar; rate_det at σ = 0.05 and 0.5 with respect to z) are finite and non-zero
  in 100 % of entries.
- The one exception is expected: channel_info's logvar gradient is 0 when all means are identical, because its
  variance term is then 0.

**Autocast.** Running every call inside `torch.autocast("cpu", dtype=torch.bfloat16)` changes no value and no gradient
by a single bit (max difference 0). The context really was active: a matmul inside it returned bf16. The outputs are
float32.

**Precision.** Compared with a float64 re-implementation, the float32 results are within 3.5e-8 relative error,
including rate_mc ≈ 5.4e8 at logvar −14. The largest relative error is 1.2e-5, for rate_mc ≈ 5 at logvar +4
(absolute 6e-5 nats). The call site in [model.py](../src/world_model/models/smt_sd3/model.py) (lines 439–440) forms z
in float32, so inputs are not quantised.

**Collapse.** With 128 identical codes, rate_det = 0 and uniformity = 0, and both gradients are finite (pdist's
square root at distance 0 does not produce NaN).

## Case 5: does one descent step do the right thing?

**Setup.** B = 128. Two kinds of means: i.i.d. RMS-1 codes, and 16 clusters × 8 rows. Then:
- **logvar step:** one descent step on logvar, with the largest change set to 0.01;
- **μ step:** one step on μ, with mean length 0.1 % of the mean nearest-neighbour (NN) distance;
- the noise ε is held fixed for both.

"NN" = each row's nearest other mean before the step. The NN distance and the mean distance to all other rows are
both reported as relative changes (change ÷ distance before the step).

| estimator | means | noise | rate | share of logvar entries pushed up | rate change, logvar step | rate change, μ step | NN distance change (median) | mean distance to others, change | rows whose NN got closer | cos(step, direction to NN) |
|---|---|---|---|---|---|---|---|---|---|---|
| rate_mc | iid | logvar −8 | 1.35e6 | 0.83 | −2,134 | −5,615 | −2.2e-3 | −9.7e-4 | 1.00 | 0.95 |
| rate_mc | iid | logvar 0 | 436 | 0.72 | −1.0 | −2.0 | −1.2e-3 | −9.2e-4 | 1.00 | 0.58 |
| rate_mc | iid | logvar +2 | 51 | 0.62 | −0.55 | −0.39 | −5.7e-4 | −5.5e-4 | 1.00 | 0.29 |
| rate_mc | clusters | logvar −8 | 2.9e5 | 0.76 | −416 | −1,321 | −2.2e-3 | −2.4e-4 | 1.00 | 0.94 |
| rate_mc | clusters | logvar +2 | 14 | 0.59 | −0.43 | −0.16 | −3.4e-4 | −6.8e-5 | 1.00 | 0.18 |
| rate_det | iid | σ 0.1 | 92.5 | | | −8.1e-3 | −5.3e-5 | −7.3e-7 | 1.00 | 0.63 |
| rate_det | iid | σ 0.5 | 3.99 | | | −4.1e-5 | −8.5e-6 | −5.0e-6 | 1.00 | 0.10 |
| rate_det | clusters | σ 0.5 | 3.18 | | | −6.0e-5 | −5.6e-5 | −3.6e-6 | 1.00 | 0.64 |

- **logvar:** the mean gradient is negative in every setting, so a descent step raises σ on average, and the rate
  drops. Per entry it is not uniform: 17–41 % of entries are pushed toward *less* noise.
- **μ:**
  - Every row's NN gets closer, and the rate drops.
  - At small noise, the step points almost straight at the NN (cos 0.95). The NN distance shrinks 2–9× faster than the
    mean distance to all others.
  - At large noise, or for rate_det at σ = 0.5 on spread-out codes (cos 0.10), the pull is spread over many neighbours.
- **Scale:** rate_mc's value, and with it its gradient, changes by ~4 orders of magnitude between logvar −8 and +2.
  With a fixed weight λ, the rate term's pressure therefore collapses as σ grows.

## What each estimator can be trusted for in our regime

Our regime: B = 128, d = 512, ~420k distinct histories, so every batch row is a singleton; noise from tiny to large.

- **rate_mc:**
  - It is a correct number in nats only while the true I ≲ 1–3 nats, or while the batch has several rows per distinct
    memory. Anywhere else it over-states I: by orders of magnitude at small noise (1.4e6 nats for 12.9 true at the
    planned logvar −8 start), and B = 512 does not fix this.
  - As a *loss* it does the right local things: σ goes up, nearest neighbours are pulled together, values and gradients
    are finite in float32.
  - Its value should not be read as "nats kept" until it falls below ~3 nats. For the same reason, rate_kl − rate_mc is
    **not** an estimate of KL(q̄‖N(0,I)) as [RATE_ANNEALING_GAUSSIAN.md](RATE_ANNEALING_GAUSSIAN.md) §5 proposes; here it
    would be hugely negative.
- **rate_det(σ):**
  - It is exact for identical codes (0) and ≈ log K for well-separated clusters that each have ≥ 2 members in the batch.
  - With all-distinct codes it reads ≈ 1/σ² (geometry cap), ~2× the true $I(h;u+\varepsilon)$ at σ ≥ 0.35 and ~7× at
    σ = 0.1.
  - It is an upper bound that becomes tight only after codes have merged into groups that each appear at least twice
    per batch.
  - It upper-bounds −uniformity_loss at σ = 0.5, as claimed.
- **rate_kl:** exact as a formula, but it is I plus a shape term that, here, is thousands of nats, dominated by
  uninformative dimensions whose σ ≠ 1. Use it as a loss only if that charge is intended. It is not an estimate of I.
- **channel_info:**
  - It is exact for independent Gaussian dimensions.
  - It over-counts correlated or redundant dimensions (up to 13× here) and is unbounded for discrete or clustered means
    at small noise.
  - It is useful for counting active dimensions, not as a total I.

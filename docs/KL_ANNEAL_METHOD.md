# KL annealing → carried memory: the method (2026-12-04)

Status: method write-up of what worked on the shell game (one seed). Evidence and every run:
[RATE_ANNEALING_RESULTS.md](RATE_ANNEALING_RESULTS.md); pre-registration and change log:
[RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md).

**Goal.** Make the single 512-d SMT memory $z$ minimal (keep only what predicts the future) by raising a penalty on
its information slowly from a fully trained memory, save the memory at every penalty level, then pick one level and
train a small updater that carries that memory frame by frame. On the shell game the carried memory finds the ball on
unseen swap orders (eval v2 unseen 4–8: 1.00 vs 0.39 for the same recipe without compression).

No state label is used anywhere in training or in choosing the checkpoint; labels only score.

## Symbols

| Symbol | Meaning |
|---|---|
| $h_t$ | history: frames $x_0..x_t$ and actions $a_0..a_{t-1}$ |
| $z_t \sim \mathcal N(\mu_t, \sigma_t^2)$ | Gaussian memory after frame $t$; the teacher (a transformer over the whole history) outputs $\mu_t$ and $\log\sigma_t^2$ per dimension |
| $D$ | distortion: future-head latent MSE (per standardised SD3 number) + reward BCE, decoder reads one sample $z_t$ and the current frame |
| $D_\text{rev}$ | reward BCE only on reveal frames (the frame after a lift starts; only memory can answer) |
| $\mathrm{KL}$ | $\frac1B\sum_i \mathrm{KL}\big(\mathcal N(\mu_i,\sigma_i^2)\,\|\,\mathcal N(0,I)\big)$, nats, summed over the 512 dimensions: an upper bound on $I(h;z)$ |
| $R_\text{mc}$ | leave-one-out Monte Carlo estimate of $I(h;z)$ in nats, per batch of 128 (readable below ~2.4 nats); measured only, never optimised here |
| $\beta_k$ | weight on KL at stage $k$: $\beta_k = \beta_0\,2^k$ |

Training loss during the anneal: $\;D + \beta_k\,\mathrm{KL}$ (plus the posterior's loss, irrelevant here).

## Step 1 — a fully trained memory R0 (20,000 steps)

The ordinary SMT memory (future + reward heads, uniformity 0.1), deterministic, run `sg04s_smt_reward_unif0p1_s0`:

```bash
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
  --run-name sg04s_smt_reward_unif0p1_s0 --monitor-episodes 6700:7200 --target future \
  --coef-unif 0.1 --coef-reward 1.0 --steps 20000 --validate-every 1000 --seed 0 --device cuda:0
```

## Step 2 — label-free calibration (once, on R0)

`scripts/rate_calibrate.py` → `logdir/smt_sd3/rate_calib.json`. On 2,048 shuffled anchors of monitor episodes
6700–7199:

- $\sigma_0$ = the largest noise R0's decoder tolerates (D and $D_\text{rev}$ each rise < 1 % when reading
  $r + \sigma\epsilon$): **$\sigma_0 = 0.5$** ($\log\sigma_0^2 = -1.386$).
- $\beta_0$ = the weight at which the KL term starts at 1 % of $D$: **$\beta_0 = 0.01\,D/\mathrm{KL} = 4.05\times10^{-7}$**.

## Step 3 — the anneal, saving every stage (30,000 steps, ~50 min on the 4090)

From R0, with a Gaussian memory added at $\sigma_0$:

| Steps | What happens |
|---|---|
| 0–5,000 | warm-up: uniformity weight 0.1 → 0, decoder learning rate cosine → 0; decoder frozen from 5,000 on |
| 5,000–6,000 | stage −1: $\beta = 0$, settle |
| 6,000–30,000 | 16 stages × 1,500 steps, $\beta_k = \beta_0 2^k$, $k = 0..15$ |

The memory may move under the frozen decoder through an adapter $\tilde z = z + \tanh(\gamma)A(z)$ ($\gamma$ starts at
0). The noise ($\log\sigma^2$ heads) and the gain train only while $\beta > 0$. Batch 128, lr 3e-4.

```bash
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
  --run-name ra_m1_gkl_s0 --monitor-episodes 6700:7200 --target future --coef-unif 0.1 --coef-reward 1.0 \
  --init-from logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0/final.pt \
  --memory gauss --logvar-init -1.386294 --adapter --rate kl \
  --lam-mode stairs --lam0 4.052133e-07 --lam-factor 2 --stage-start 6000 --stage-steps 1500 --n-stages 16 \
  --unif-ramp 0:5000 --dec-freeze 0:5000 --val-shuffle --validate-every 1500 \
  --save-stages teacher --steps 30000 --seed 0 --device cuda:0
```

`--save-stages teacher` writes `stage_m1.pt`, `stage_00.pt` … `stage_15.pt` at each stage end: teacher + memory heads
only (~52 MB each, ~0.9 GB per run): all the carrying step needs. **Keep all of them** until the choice in step 5 is
made (in the first run most were deleted for disk space, which is why only stage 13 could be carried).

What the seed-0 run did (validation at each stage end; active dims = dimensions with > 0.01 nats):

| stage | $\beta$ | KL (nats) | $R_\text{mc}$ (nats) | $D$ | $D_\text{rev}$ | active dims |
|---|---|---|---|---|---|---|
| −1 | 0 | 418 | (980, over-estimate) | 0.0131 | 0.276 | 512 |
| 5 | 1.3e-5 | 114 | (45) | 0.0130 | 0.273 | 512 |
| 9 | 2.1e-4 | 9.3 | 4.6 | 0.0135 | 0.279 | 348 |
| 11 | 8.3e-4 | 3.8 | 2.1 | 0.0151 | 0.301 | 115 |
| 12 | 1.7e-3 | 2.2 | 1.4 | 0.0179 | 0.348 | 35 |
| **13** | **3.3e-3** | **0.94** | **0.64** | **0.0183** | **0.357** | **4** |
| 14 | 6.6e-3 | 0.25 | 0.21 | 0.0207 | 0.391 | 0 |
| 15 | 1.3e-2 | 0.04 | 0.04 | 0.0223 | 0.413 (memoryless) | 0 |

KL (not the Monte Carlo estimate) is the penalty to use: it lowers the information smoothly stage by stage. Penalising
the Monte Carlo estimate instead stalls at ~1.6–2 nats and then drops to 0 in one stage.

## Step 4 — carry each saved stage (DMT, ~5 min per stage)

For a stage checkpoint, the target is the teacher's deterministic belief centre $\mu_t$ itself (512-d; no $\sigma$, no
principal components, no rescaling). A small updater carries it:

$$b_t = b_{t-1} + \mathrm{MLP}\big(b_{t-1},\ \mathrm{enc}(x_{t-2}), \mathrm{enc}(x_{t-1}), \mathrm{enc}(x_t),\ a_{t-1}\big),
\qquad \text{loss} = \textstyle\sum_t \|b_t - \mu_t\|^2$$

$\mathrm{enc}$ = a small conv net on the SD3 latent, trained jointly; $b_{-1}$ learned. Trained by DMT: whole training
episodes (0–6,699) unrolled on the updater's own outputs, never the teacher's, 6,000 steps × 64 episodes, one-cycle
lr 1e-3. Ablation: 1 frame instead of 3, or $b_t = \mathrm{MLP}(\cdot)$ without the residual, works as well
(0.97–1.00), so neither detail is essential.

```bash
S=13; N=gkl${S}
pixi run python scripts/rate_bstar_from_ckpt.py --raw --ckpt logdir/smt_sd3/ra_m1_gkl_s0/stage_${S}.pt --name ra_${N}_mu512
pixi run python scripts/ball_post_updater_sg.py train --name bpost_${N}_mu512_s0 --target-key smt_z/ra_${N}_mu512 \
  --d 512 --steps 6000 --device cuda:0
pixi run python scripts/ball_post_updater_sg.py cache --name bpost_${N}_mu512_s0 --d 512 --device cuda:0 \
  --cache data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr
```

Each target array is 425,868 × 512 float16 (~0.44 GB) in the train cache; delete the ones not chosen.

## Step 5 — choose the stage (label-free)

**This is the open part.** Stage 13 was chosen after looking at labelled results; the pre-registered rule (last
stage before $D$ rises 5 % or $D_\text{rev}$ 10 %) picks stage 9, whose memory read directly scores only 0.34 unseen
(its carried version was never tested). Two label-free candidates, both computable from the run's own logs and data:

- **A. Last stage with any active dimension** (≥ 1 dimension above 0.01 nats). Picks stage 13 here. Not robust: on
  the KL anneal from a memory without uniformity it picks a stage whose $D_\text{rev}$ is already at the memoryless
  level (0.401 vs 0.41).
- **B. Most compressed stage whose *carried* memory still answers reveals (recommended).** Feed the carried $b_t$ to
  the run's frozen decoder and compute $D_\text{rev}$ on monitor episodes 6700–7199 (rewards come from frames, not
  state labels). Keep the most compressed stage whose carried $D_\text{rev}$ is no more than halfway from the start
  memory's $D_\text{rev}$ (0.276) to the memoryless level (0.41, the collapsed stage 15). This tests exactly what
  is used later (the carried code, through the decoder) and needs no held-out swap orders.

Before trusting either, carry every saved stage of one run (16 × ~5 min), score each on eval v2, and check that the
rule picks the best one; then fix the rule and apply it unchanged to a new seed.

## Step 6 — use it

The chosen updater's carried code `smt_z/bpost_<N>_mu512_s0` is causal (frames $0..t$ only) and is cached for the
train and eval-v2 stores. Score / use:

```bash
mkdir -p logdir/smt_sd3/bpost_${N}_mu512_s0
ln -sf ../sg04s_smt_reward_unif0p1_s0/final.pt logdir/smt_sd3/bpost_${N}_mu512_s0/final.pt   # frame normalisation only
pixi run python scripts/reward_mlp_probe.py --eval-from-cache --run logdir/smt_sd3/bpost_${N}_mu512_s0 --device cuda:0
```

`--eval-from-cache` is required: without it the probe scores eval v2 with the teacher of the linked checkpoint, not
the carried code. For a world model, condition it on the cached key like the 8-d $b$
(`train_sd3fm.py --memory-key smt_z/bpost_<N>_mu512_s0`; not done yet).

## Results so far (seed 0)

Reward MLP on the carried code, ball-cup accuracy on eval v2 (seen = 0–4-swap orders in training, 109 episodes;
unseen = 4–8 swaps in unseen orders, 314); real lifts = the lift stores, 15-NN read-out fitted on $\mu$.

| Carried memory | seen | unseen 4–8 | 5–10 swaps (15-NN) | real lifts seen / unseen |
|---|---|---|---|---|
| **KL stage 13 (0.6 nats)** | **1.00** | **1.00** | **1.00** | **1.00 / 1.00** |
| λ = 0 control, same step, same recipe | 1.00 | 0.39 | 0.33 | 0.98 / 0.67 |
| 8-d $b$ (separate bottleneck, CARRIED_B) | 0.99 | 1.00 | — | — |

Caveats: one training seed; stage chosen after looking; the model's own posterior (8-layer transformer, renormalised
output, trained 3,000 steps with a KL loss) did **not** carry the same memory (0.45 unseen) — use the small updater.

## Cost

R0 ~35 min, anneal ~50 min, each carried stage ~5 min (+ ~1 min target cache), probe ~3 min; all on the 4090.

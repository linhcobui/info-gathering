# Rate annealing: one minimal, deterministic memory $z$ (plan)

Status: **done** (ran 2026-12-01 → 03; results in [RATE_ANNEALING_RESULTS.md](RATE_ANNEALING_RESULTS.md)). Shell game 0–4 swaps (`sg04s`) first. What actually runs, with the label-free
calibration, all constants and the pre-registered rules: [RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md)
(where the two differ, the protocol is what ran: 16 stages of 1,500 steps, λ₀ = 4.36e-5, controls with λ = 0).

**Goal.** One deterministic 512-d memory $z_t$ that keeps everything about the past that matters for the future, and
nothing else. No separate 8-d bottleneck $b$, no lift-back map, no Gaussian latent.
- *Deterministic* means the latent is the belief, so the update that carries it is a deterministic function.
- *Everything that matters* is sufficiency; *nothing else* is minimality.

**Why.** On the 8-d $b$, adding minimality (the $\min I$ ramp) took the world model on eval v2 from 0.86 to 1.00 on
unseen swap orders ([CARRIED_B.md](CARRIED_B.md)). The 512-d $z$ it was distilled from is sufficient but not minimal,
and a reward MLP read from it gets only 0.24 on unseen 4-swap orders. We want that 0.24 → 1.00 jump on $z$ itself.

**Plan in one line.** First the classical information-bottleneck baseline: a fixed trade-off, trained from scratch.
It should fail. Then the metallurgist's method: start from a sufficient $z$, raise the "temperature" slowly, and map the
phase diagram of which facts $z$ keeps.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $h_t$ | the history: frames $x_0..x_t$ and actions $a_0..a_{t-1}$ of the current episode |
| $z_t$ | memory after frame $t$: SMT teacher output over $h_t$, one 512-d token, RMS-normalised (`normalize_mem`) |
| $u_t$ | $z_t/\lVert z_t\rVert$, the same memory on the unit sphere (what uniformity and the rate below see) |
| $D$ | distortion = the future head's loss: latent MSE $\mathcal L^{\mathrm{obs}}$ + reward BCE $\mathcal L^{\mathrm{rew}}$ |
| $\mathcal L^{\mathrm{dyn}}$ | posterior loss: MSE between $f_{\mathrm{post}}(z_t, x_{t+1}, a_t)$ and the teacher's $z_{t+1}$ (live target) |
| $\mathcal L^{\mathrm{unif}}$ | SMT uniformity $\log \mathrm{mean}_{i\neq j}\exp(-2\lVert u_i-u_j\rVert^2)$ over the batch |
| $\hat I_\sigma$ | rate: information $z$ keeps about $h$, measured at resolution $\sigma$ (Section 2) |
| $B$ | anchors per batch = 128 in every `sg04s` run (so `unif_sample` 512 is never reached) |
| $\lambda$, $\alpha$ | weights on $\hat I_\sigma$ and on $\mathcal L^{\mathrm{unif}}$ |
| $s$ | optimiser step |

The model is `world_model.models.smt_sd3.SmtSD3`, trained by `scripts/train_smt_sd3.py`. The reference run is
`sg04s_smt_reward_unif0p1_s0`: P_z→future + reward, uniformity 0.1, 20k steps, batch 128, lr 3e-4.

---

## 2. Information in a deterministic latent

**The problem.** If $z = f(h)$ is a deterministic function to a continuous space, $I(h;z)$ is infinite. Any two
different histories can sit at different points, and a perfect reader could tell them apart. So information is only
finite at a *resolution*: two codes closer than $\sigma$ count as the same state.

**The estimator.** Read $z$ as if it were blurred by noise of size $\sigma$. The noise exists only inside the
estimator; $z$ itself stays deterministic. On a batch of $B$ anchors:

$$\hat I_\sigma=\frac1B\sum_{i=1}^{B}-\log\Big[\frac{1}{B-1}\sum_{j\neq i}\exp\Big(-\frac{\lVert u_i-u_j\rVert^2}{2\sigma^2}\Big)\Big]$$

In words: for each anchor $i$, how crowded is the space around its code at scale $\sigma$? A code with many others
nearby says little; a code alone says a lot.
- **If $j=i$ were included**, this would be Kolchinsky & Tracey's pairwise-KL upper bound on the *batch-level*
  information $I(h; z+\varepsilon)$, $\varepsilon \sim \mathcal N(0,\sigma^2 I)$ (arXiv v4, Eqs. 17–18; the
  published Entropy version has an error in its Section V), because the KL between two such blurred codes is
  $\lVert u_i-u_j\rVert^2/2\sigma^2$. That bound is at most $\log B$ and is not the population information.
- **Leaving out $j=i$** removes the self term. The self term always contributes $e^0=1$, so it caps the estimate at
  $\log B$ and overestimates crowding. Our leave-one-out $\hat I_\sigma$ (no sampled noise) is therefore *not* one of
  Kolchinsky & Tracey's bounds; it is a heuristic rate at resolution σ (and, as the runs showed, a cheatable one). The derivation is the same as for $b$ in [minimality_of_expression.tex](minimality_of_expression.tex).

**What limits its value.**
- *No batch cap.* With $j=i$ left out, $\hat I_\sigma$ is not capped at $\log B$: if every other code is far away,
  the sum goes to 0 and $\hat I_\sigma$ grows without limit. (Only the version that keeps $j=i$ is capped at $\log B$.)
  When codes are far apart, the $\log\sum$ is dominated by each anchor's nearest neighbour, so the gradient mostly
  pulls nearest neighbours together.
- *Geometry cap.* Unit codes are at most distance 2 apart, and nearly orthogonal ones have
  $\lVert u_i-u_j\rVert^2 \approx 2$, so each anchor contributes about $1/\sigma^2$ nats. At $\sigma=\tfrac12$ that is
  4 nats; at $\sigma=0.35$, about 8.

**Link to uniformity.** Uniformity is the same kernel at $\sigma=\tfrac12$ ($2\sigma^2=\tfrac12$, i.e.
$\exp(-2\lVert\cdot\rVert^2)$), with the opposite sign. By Jensen, $\hat I_{1/2}\ \ge\ -\mathcal L^{\mathrm{unif}}$.
- The reference run ends at $\mathcal L^{\mathrm{unif}}=-3.86$, so $\hat I_{1/2} \approx 3.9$–4.0 nats. That is at
  the geometry cap: at this resolution, every code in a batch is distinct.
- **Uniformity at weight 0.1 is a push to *maximise* information about the history.** It is what made $z$ sufficient,
  and also what keeps it from being minimal.
- At $\sigma=\tfrac12$, the two terms combine (up to the Jensen gap) into one knob:
  $$\alpha\,\mathcal L^{\mathrm{unif}}+\lambda\,\hat I_{1/2}\ \approx\ (\lambda-\alpha)\,\hat I_{1/2}\ \equiv\ T\,\hat I_{1/2}.$$
  So the whole schedule is one temperature $T(s)$, moving from $-0.1$ (the reference) to positive values (compression).

**How $z$ reaches the decoder, and the adapter.**
- The future head is a 4-layer causal `x_transformers` Decoder over $[z_t;\,u_0..u_{H-1}]$ ($u_j$ here = frame $t+j$
  with its action). $z_t$ is token 0, attended to as a key and value; there is no AdaLN.
- Because the decoder is causal, the $z$ token only attends to itself. In every layer its state is a fixed function
  of $z$ alone, and the frame tokens read it through $W_K$ (how much to attend) and $W_V$ (what to copy).
- **No weights belong to $z$ alone:** the same norm, attention and FFN weights also process the frame tokens.
  Unfreezing them lets the decoder learn to predict from the future frames instead of from $z$.
- **So:** freeze the decoder and add an adapter $\tilde z = z + A(z)$ in front of it.
  - $A$ is a 2-layer MLP, initialised to output zero, so at the start the decoder sees exactly the reference input.
  - Compression merges codes into places the frozen decoder has never seen; $A$ moves them back to readable places.
    It is the single-$z$ version of the lift-back map $u_\eta$ from the $b$ pipeline.
  - **Spectral normalisation** on $A$'s layers. Otherwise the reader could grow sensitive enough to separate codes
    closer than $\sigma$, so $\hat I_\sigma$ would look small while $z$ still holds the information. With it, the
    read-out cannot become more sensitive than the frozen decoder already was.

**Options considered and set aside.**
- **Gaussian latent with KL to a prior (VIB):** not deterministic. On $b$, the KL-to-prior bound alone was not enough
  (stage 1a in [CARRIED_B.md](CARRIED_B.md)).
- **SIGReg / Epps–Pulley (LeJEPA):** it makes random 1-D projections of $z$ look like $\mathcal N(0,1)$. That
  penalises the *shape* of the marginal, not information, so it is anti-collapse, not minimality. It could later
  replace uniformity.
- **HSIC bottleneck:** a kernel dependence instead of MI. It still needs a kernel width, so it does not avoid choosing
  a resolution.
- **I-MMSE / denoising gap:** measures sufficiency (what $z$ adds to prediction), not minimality.
- **An LLM agent that sets the loss weights** (LossAgent and DLC set loss weights; Interactive Training changes the learning rate, clipping, data and checkpoints): not reproducible and not
  writable as an equation. If we want automatic weights, use a GECO-style controller (Section 4.3).

---

## 3. The metallurgy picture

Since $\mathcal H(h)$ is fixed by the data, $I(h;z)=\mathcal H(h)-\mathcal H(h\mid z)$, and

$$\mathcal L = D + T\,I(h;z) = \underbrace{D}_{\text{energy }E}\;-\;\underbrace{T}_{\text{temperature}}\;\underbrace{\mathcal H(h\mid z)}_{\text{entropy }S}\;+\;\text{const},$$

which is the free energy $F=E-TS$.
- **Entropy $\mathcal H(h\mid z)$:** how many different histories share one code.
- **Cold ($T\le 0$):** energy wins, and $z$ is a fine crystal that keeps every distinction.
- **Hot ($T>0$):** entropy wins, distinctions melt and codes merge.
- **$\sigma$** sets the grain: below $\sigma$, two codes are the same state.
- **Annealing rate:** how fast $T$ moves, i.e. "how much you cook it".

The information-bottleneck literature predicts the curve is not smooth: at critical temperatures a whole distinction
drops at once (Wu, Fischer, Chuang & Tegmark, UAI 2020 / Entropy 2019; Wu & Fischer, ICLR 2020; Rose 1998 for deterministic
annealing; Rezende & Viola 2018, §3.2, already read phase transitions in β-VAEs from the curvature of the distortion,
the same idea as our heat capacity). Note: in Rose's F = D − T·H, H is the entropy of the assignments given the data,
and D + T·I is his rate–distortion form; he has no negative T. In Wu et al., β weights the prediction term, so our
T corresponds to 1/β.

**How metallurgists build a phase diagram, and what each step is for us**

| Metallurgy | What they do | Our version |
|---|---|---|
| Cooling / heating curve | change $T$ slowly; transitions show as plateaus or kinks, and heat capacity $dE/dT$ spikes | one slow $T$ ramp; transitions = spikes in $C(\lambda)=dD/d\log\lambda$ |
| Hold, quench, look | hold at one $T$ until settled, freeze, look under a microscope / X-ray | hold $\lambda$ fixed 5k steps, save, run the factor probes (our microscope) |
| Many samples | grid of temperature × composition | grid of $\lambda$ × $\sigma$ |
| CALPHAD / common tangent | boundary where two phases have equal free energy | lower convex hull of the $(\hat I, D)$ points; corners = phases, $\lambda_c$ = minus the slope between two corners |
| Hysteresis | heating and cooling transitions differ | heat, then cool back; do dropped factors return? |
| TTT diagram (quench vs anneal) | fast quench → martensite (stuck); slow → equilibrium phase | fast vs slow $\lambda$ ramp; the $b$ stage-1b ramp (doubling every 1k) was closer to a quench |

**Prediction.** Facts the future head can see in the frames, or that never change a prediction, melt first: time
bin, total swaps, phase. Start cup and swaps done melt next. The cup the ball is under now melts last, because the
reward on the next lift needs it.

**Caveat from the $b$ run.** That ramp did not collapse: it started from a sufficient code, reward was weighted ×10,
and it stopped one stage before reward broke. But its probes did not show *what* was dropped. Î went from 1.58 to 0.83
nats while the time-bin read-out stayed at 0.58 and the ball read-out barely moved. So the diagram must plot Î and the
MLP probes, not only the 10-NN read-outs, and this prediction is untested.

---

## 4. Experiments

All runs use the `sg04s` cache (`data/cache/shellgame_train04s_sd3_64px.zarr`, all 7,200 episodes for training),
the reference architecture, batch 128, AdamW lr 3e-4, bf16. **Every run is compared at 45k optimiser steps.** Monitor
episodes 6700:7200 are training episodes, as in the reference run.

### 4.0 Reference R0 (exists)

`sg04s_smt_reward_unif0p1_s0` at 20k steps, $T=-0.1$.

| Measure | R0 |
|---|---|
| decoder MSE (per standardised latent number) / copy baseline | 0.0024 / 0.115 |
| reward BCE | 0.0145 |
| reward accuracy at reveals (base rate 0.66) / with another anchor's $z$ | 0.80 / 0.73 |
| $\hat I_{1/2}$ | ≈ 3.9 nats (≥ $-\mathcal L^{\mathrm{unif}}$ = 3.86) |
| 10-NN factor read-out (chance): start cup / lifts done / phase / time bin / swaps done / current cup / total swaps | 0.97 (0.39) / 0.90 (0.34) / 0.83 (0.48) / 0.82 (0.20) / 0.76 (0.41) / 0.71 (0.38) / 0.63 (0.62) |
| reward MLP on frozen $z$, eval v2 exact find: 0–3 / 4 unseen / 5 / 6 / 7 / 8 | 1.00 / 0.24 / 0.17 / 0.17 / 0.27 / 0.14 |

Factor read-out: `scripts/z_factors_knn_sg.py`, 3,412 static frames of 150 episodes, neighbours from other episodes,
cosine. Reward MLP: `scripts/reward_mlp_probe.py`.

### 4.1 Baseline B1: classical bottleneck (should fail)

The textbook rate–distortion Lagrangian at a fixed trade-off, trained from scratch, one run per $\lambda$:

$$\mathcal L = D + \mathcal L^{\mathrm{dyn}} + \lambda\,\hat I_{1/2},\qquad \lambda\in\{0,\ 10^{-4},\ 10^{-3},\ 10^{-2}\},\quad \alpha = 0.$$

The scale is set by $D \approx 0.017$ at R0. Since $\hat I_{1/2}\approx 4$, $\lambda=10^{-3}$ makes the rate term about
a quarter of $D$.

**Prediction: every run collapses.** Even $\lambda=0$ collapses, as uniformity $10^{-3}$ already did
(`sg04s_smt_unif_s0`: $z$ spread $\sim 10^{-7}$, memory gain $\sim 0$). The decoder sees the future frames, so early
in training $z$ is not worth keeping, and the rate term removes it before it becomes useful.

**B1 fails if no $\lambda$ gives a $z$ that is both:**
- *sufficient:* reveal accuracy ≥ 0.78 and memory gain > 0;
- *more minimal than R0:* time-bin and total-swaps read-out at chance (+0.05), current cup kept.

The expected curve is a jump: R0-like at $T=-0.1$, collapsed at every $T\ge 0$, nothing in between. That is the point
of the baseline.

**Optional B1-T**, if a reviewer asks whether uniformity would rescue it: the same sweep with uniformity kept at 0.1,
i.e. $T=\lambda-0.1$ fixed from step 0. This is the "quench" version of the one-stage method.

### 4.2 Method M1: anneal from a sufficient $z$ (heating curve)

Start from R0 at step 20k, then for 25k more steps (45k total):

| Steps after R0 | $\alpha(s)$ (uniformity) | $\lambda(s)$ (rate, $\sigma=\tfrac12$) | decoder | adapter $A$ |
|---|---|---|---|---|
| 0–5k | 0.1 → 0, linear | 0 | lr 3e-4 → 0, cosine; frozen after | trainable, lr 3e-4 |
| 5k–25k | 0 | $10^{-5}\cdot 2^{k}$ in stage $k = 0..9$, 2k steps each (up to $5\cdot10^{-3}$) | frozen | trainable |

Teacher, posterior and adapter train at a constant lr 3e-4 throughout. A checkpoint is kept every 1k steps (`--keep-every 1000`).

**Variants (same code):**
- **M1-fast (quench):** the same $\lambda$ values at 500 steps per stage, then held at the top $\lambda$ until 45k.
  Compared with M1 at equal $\lambda$, this is the TTT row of the table: does a fast ramp leave $z$ stuck?
- **M1-hold (quench and look):** for $\lambda$ values on each side of every spike in $C(\lambda)$, restart from the M1
  checkpoint at that $\lambda$ and hold it fixed for 5k steps. These are the equilibrium points of the diagram.
- **M1-cool (hysteresis):** from M1's last checkpoint, halve $\lambda$ every 2k steps back to $10^{-5}$. If a factor
  that melted does not come back, the result depends on the path, not just on $T$.
- **σ axis (second axis of the diagram):** repeat M1 at $\sigma\in\{0.35,\ 0.7\}$. At 0.35, R0 starts near its
  geometry cap of about 8 nats; at 0.7, near 2.

**M1 succeeds if:**
(Superseded by [RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md) §5: the checkpoint is chosen by the label-free λ\* rule; the factor probes only *describe* it and never select it.) - there is a $\lambda$ where reveal accuracy stays ≥ 0.78 while time bin and total swaps fall to chance;
- the reward MLP on that $z$ beats R0 on eval v2 unseen (R0: 4 unseen 0.24, 5–8 ≤ 0.27).

### 4.3 After the diagram (later, not part of this plan's runs)

- **GECO operating point:** instead of a fixed schedule, set $\lambda \leftarrow \lambda\exp\big(\eta_\lambda(\kappa-\bar D)\big)$,
  with $\kappa$ a distortion budget (e.g. R0's $D$ + 10 %) and $\bar D$ a moving average. $\lambda$ rises while
  distortion is under budget and falls when it is over.
- **Carry and use it:** the posterior $f_{\mathrm{post}}$ already trains throughout ($\mathcal L^{\mathrm{dyn}}$), so the
  minimal $z$ can be carried at inference. Then: the world model conditioned on it, eval v2 0–10 and real lifts,
  against P_z→future + reward frozen (unseen 0.40) and carried $b$ min-I (1.00).

---

## 5. Measurements (every kept checkpoint unless noted)

| Measure | Definition |
|---|---|
| $D$ parts | `fit/decoder` (latent MSE per standardised number, mean over valid future frames, then anchors), `fit/reward` (BCE per frame) on the monitor episodes |
| reveal accuracy | `fit/reward_reveal_acc`: reward accuracy on frames where a cup is lifted; and `_swapz`, the same with another anchor's $z$ (the gap = how much the reward uses $z$) |
| memory gain | decoder MSE with another anchor's $z$ minus with its own (> 0 = the head uses $z$) |
| $\hat I_\sigma$ | Section 2, on unit-normalised $z$, at $\sigma\in\{0.35, 0.5, 0.7\}$, averaged over 16 random batches of 128 monitor anchors (same $B$ as training, so the finite-batch bias matches) |
| effective states | $N_{\mathrm{eff}}=\exp(\hat I_\sigma)$ |
| heat capacity | $C(\lambda)=\Delta D/\Delta\log\lambda$ between consecutive stages (from the stage-end moving average of $D$) |
| factor read-out | `z_factors_knn_sg.py` (7 factors, 10-NN, chance in brackets as in 4.0), plus a linear and a 2-layer MLP probe per factor (nearest-neighbour read-outs undersell: on carried $b$, 15-NN read 0.97 where an MLP read 1.00) |
| generalisation | `reward_mlp_probe.py` eval v2 exact find by swap count; at stage ends and holds only (needs the $z$ cache per checkpoint) |

**Figures:**
1. **Phase diagram:** factor read-out (one line per factor) against $\log\lambda$, with $C(\lambda)$ underneath.
2. **Rate–distortion plane:** $(\hat I_{1/2}, D)$ for the holds, with the lower convex hull.
3. **Hysteresis:** heating vs cooling, same axes as figure 1.

All follow [FIGURES.md](FIGURES.md).

---

## 6. Code changes

1. **`SmtSD3`:**
   - `coef_rate`, `rate_sigma`: $\hat I_\sigma$ on unit-normalised $z_t$ of the batch, $j\neq i$, via `logsumexp`.
     It reaches the teacher only, like uniformity.
   - `z_adapter`: zero-initialised, spectral-normalised residual MLP 512→512→512, applied in `decode()` to $z$ before
     it becomes token 0 (so reward, which shares the trunk, reads the same $\tilde z$).
2. **`train_smt_sd3.py`:**
   - `--init-from <ckpt>`: load weights, fresh optimiser, adapter added at zero.
   - Schedules as step-wise functions: `--unif-ramp`, `--rate-stages λ0,factor,steps,n`, `--rate-down` for cooling,
     `--dec-lr-to-zero <steps>`, `--freeze-decoder-after <steps>`.
   - Log $\hat I_\sigma$ at the three $\sigma$ values every validation.
3. **Probes:** make `z_factors_knn_sg.py` take `--run`/`--ckpt` and add linear / MLP probes. Add a driver that walks
   every `step_<n>.pt` and writes one CSV per run.
4. **Smoke test:**
   - at step 0 of M1 (adapter at zero), the losses must equal R0's;
   - at $\sigma=\tfrac12$, the logged $\hat I$ must be ≥ $-\mathcal L^{\mathrm{unif}}$.

## 7. Cost and order

R0 trained at about 1,290 anchors/s, so 20k steps × 128 is about 35 min on one GPU, and 45k is about 75 min.
- B1 (4 runs) ≈ 5 h.
- M1 + M1-fast ≈ 1 h each (25k steps from R0).
- Holds (≈ 6 × 5k) ≈ 1 h.
- M1-cool ≈ 1 h.
- σ axis ≈ 2 h.
- Probes and eval v2 per stage are extra.

**Order:** code + smoke test → B1 and M1 in parallel → holds and cooling where M1's $C(\lambda)$ spikes → σ axis.
Nothing launches without a go.

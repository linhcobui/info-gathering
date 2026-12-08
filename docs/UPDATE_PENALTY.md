# Penalising the memory update: z_{t+1} = z_t + Δ_t, cost ‖Δ_t‖, rising weight

Idea (user, 2026-11-21). The SMT memory z is sufficient (the decoder predicts future frames and reward from it), but it
holds much more than the belief. Make the memory update an **added vector**, charge for its **size**, and raise the
charge slowly while the learning rate stays constant. Stop raising it when the decoder's reconstruction of observations
and reward starts to get worse. The memory should then change only when it has to, and so hold only what has to be
carried: where the ball is now.

Nothing here is privileged: the method uses frames, actions and reward only. The true ball cup is read only for
evaluation.

Status: quick versions on the 8-d bottleneck b run 2026-11-21 (§6–6.3, closed: no gain at the context end); the run on z is not launched.

---

## 1. Notation (SMT stage 1 as it is now)

See [src/world_model/models/smt_sd3/model.py](../src/world_model/models/smt_sd3/model.py) and the `smt-sd3` skill.

| symbol | meaning |
|---|---|
| x_s | SD3-VAE latent of frame s (16 × 8 × 8), standardised per channel |
| a_s | action taken at frame s (it produces frame s+1); 3 numbers, one per cup lift |
| r_s | reward of frame s (1 when a lift reveals the ball) |
| z_t | the memory after frame t: one 512-d vector, RMS-normalised (root-mean-square of its 512 numbers = 1) |
| T(·) | the teacher: an encoder that reads frames 0..t and outputs z_t (it re-reads the whole prefix for every t) |
| D(·) | the decoder: given z_t and the true frames/actions from t onward (causally), predicts x_{t+1}, x_{t+2}, … and r_{t+1}, r_{t+2}, … |
| f_post | the posterior: predicts z_{t+1} from (z_t, x_{t+1}, a_t) |
| N(v) | RMS-normalisation, N(v) = v / rms(v) |

Current loss, per anchor t, averaged over a batch of anchors:

```
L = L_obs + L_rew + L_post + c_u · L_unif
L_obs  = MSE between D's predicted future latents and the true ones (mean over the anchor's valid future frames)
L_rew  = BCE between D's predicted future rewards and the true ones
L_post = MSE(f_post(z_t, x_{t+1}, a_t), z_{t+1})        (z_{t+1} = the teacher's, live target)
L_unif = log mean exp(-2 |u_i - u_j|^2) over pairs of unit-normalised z of the batch (spreads z out)
```

**Why something is needed:** the run we use, `sg04s_smt_reward_unif0p1_s0`, logs
`teacher_step_change = mean (z_{t+1} − z_t)² / per-dimension variance of z across anchors`. At its last logged step
(20,000) this is **0.42**. Two unrelated z's would score 2. So between two consecutive frames the teacher's z moves about
a fifth of the way to an unrelated memory. That happens at every frame, including the static ones where nothing happens
to the ball.

In other words, z tracks things that change every frame: time, the phase of the episode, and the current image. That
matches what we found in the 8-d b (docs/CARRIED_B.md): it drifts along time, and time can be read from it (0.74).

## 2. The change

### 2.1 The update is an added vector

```
z_{t+1} = N(z_t + Δ_t),        Δ_t = f(z_t, x_{t+1}, a_t)
```

**f must see z_t.** If Δ_t = f(x_{t+1}, a_t) only, then z_t = z_0 + Σ_s f(x_{s+1}, a_s). That sum does not depend on the
order of the steps. The shell game needs that order. Start with the ball under cup 0:
- Sequence A, swap(0,1) then swap(1,2): the ball goes 0 → 1 → 2.
- Sequence B, swap(1,2) then swap(0,1): the ball goes 0 → 0 → 1.

The cups look identical and the ball is hidden, so A and B contribute the same set of (frame, action) steps. They give
the same z but need different answers. A swap moves the ball only if the ball is under one of the two swapped cups, so
the update has to depend on the current memory. With z_t as an input, f can make Δ_t = 0 for a swap that does not
involve the ball's cup, and a jump for one that does.

### 2.2 The cost of an update

```
C = mean over anchors t of  ‖z_{t+1} − z_t‖₂ / √d        (unsquared Euclidean length, d = 512)
L(λ) = L_obs + L_rew + L_post + c_u · L_unif + λ · C
```

**Where it is applied: on the teacher's own path.**
- The trainer already computes z_t and z_{t+1} for every anchor (`teacher_z` with `[t, t+1]`). So C costs nothing extra
  and needs no backpropagation through time.
- The posterior becomes the residual form above, f_post(z_t, x_{t+1}, a_t) = N(z_t + g(z_t, x_{t+1}, a_t)). It then
  learns Δ_t, which is mostly zero.
- The carried memory used later (DMT, stage 2) is this same update, applied step by step.

**Why the unsquared length, not the squared one.** Compare two ways to move z by a total distance c over n frames:
- in one jump (a swap): unsquared cost λc; squared cost λc²;
- spread evenly as a drift (time): unsquared cost n · λ(c/n) = λc; squared cost n · λ(c/n)² = λc²/n.

So the squared cost makes a slow drift n times cheaper than a jump. It would keep the time drift and suppress the swaps,
the opposite of what we want. The unsquared length charges path length, so spreading a change over many frames saves
nothing.

The unsquared Euclidean norm of a whole vector is also the group-lasso penalty. Its optimum has many steps that are
exactly zero, so updates are sparse in time. Use √(‖Δ‖² + ε²) with a small ε (e.g. 1e-4) so the gradient at zero is
defined.

**Readings of the same term:**
- λC is the negative log-probability of a random-walk prior with heavy-tailed steps: by default the memory stays put.
  That is the prior we never had; a learned prior averaged swaps into a smear.
- It is total variation on the memory's trajectory.
- It is the slowness principle of slow feature analysis (Wiskott & Sejnowski 2002), but with an L1-type cost so the
  memory moves in jumps, not slowly.

### 2.3 What the term should keep and remove

Write the memory's content as three kinds of information:

| content | changes during an episode? | needed by D? | under λ · C |
|---|---|---|---|
| ball position (moves at swaps; belief narrows at lifts) | yes, at a few events | yes: reward and reveal frames | **kept**: paid only at those events |
| time, episode phase, current image | yes, every frame | no: D already sees the frames from t on | **removed** once λ × its path length exceeds its value to D |
| fixed per episode (e.g. starting layout) | no | maybe | **free**: C does not touch it |

So C removes nuisances that change and that D can do without. It does not remove fixed ones. If fixed nuisances matter,
add a size cost on the first memory only, for example a KL term on z_0. The total, rate(z_0) + λ Σ‖Δ_t‖, is then a
two-part description length of the memory's whole trajectory.

### 2.4 The length must mean something

C can be gamed if the decoder can read arbitrarily small differences. In that case:
- the teacher keeps the ball code but shrinks its moves to almost nothing;
- the decoder amplifies them back.

We saw the same failure in stage 1.5: b shrank to a scale of 0.03.

Two fixes, both cheap:
1. **Fixed scale.** z is already RMS-normalised, so it cannot shrink as a whole. Keep that.
2. **Fixed noise on what the decoder reads.** D reads z_t + σ·ε, with ε standard normal and σ fixed (e.g. 0.1 of z's
   RMS). Differences much smaller than σ are then unreadable. To carry the ball, z must move it by at least about σ,
   and C pays for that. This is what gives a VAE's KL its meaning.

Without fix 2, the ramp in §3 is likely to find a fake knee: C falls while the losses stay flat because the code got
small, not because it got simpler.

## 3. The schedule for λ: raise it until reconstruction breaks

This is like a learning-rate range test (Smith 2017), but the dial is the update cost and the optimiser's learning rate
is held fixed.

**Setup**
- Learning rate η constant: no decay, and warm-up only before stage 0. Then a change in the losses comes from λ, not
  from η.
- Start from the converged stage-1 checkpoint `sg04s_smt_reward_unif0p1_s0`, with everything else unchanged
  (c_u = 0.1, reward weight 1).
- Stages k = 0, 1, 2, …, with λ_k = λ_0 · r^k, each held for S optimiser steps.
- **Proposed values:**
  - λ_0 such that λ_0 · C ≈ 1 % of L_obs + L_rew, measured at the start (expect λ_0 ≈ 1e-4);
  - r = 2;
  - S = 1,000 steps.
  - Doubling about 15 times covers four and a half orders of magnitude in about 15k steps.

**What is measured at the end of every stage** on the 500 held-out episodes 6,700–7,199 (the monitor set):

| quantity | what it is | why it is watched |
|---|---|---|
| L_obs | mean squared error of D's predicted future latents | the observations |
| L_rew | binary cross-entropy of D's predicted future rewards | the reward |
| L_reveal | L_rew only at frames right after a lift starts (found from the actions) | the ball's whole value is here |
| C | mean ‖z_{t+1} − z_t‖₂/√d | what is being squeezed |
| memory gain | L_obs with another anchor's z, minus L_obs with the right z | how much D uses z at all |

**Why not watch only the total.** The ball is a tiny share of the total loss. In the stage-1 run:
- L_obs is 0.0021, while the copy-the-last-frame baseline is 0.116;
- the ball occupies a few pixels;
- the reveal-frame reward accuracy is 0.80, against 0.99 over all frames.

If z loses the ball, the total moves by an amount close to its noise. L_reveal moves a lot. So the stop rule watches
each part.

**Noise floor.** Run stage 0 for 3 evaluations (3 × S steps). For each watched loss ℓ, take its mean μ_ℓ and spread s_ℓ.

**Stop rule.** Stop at the first stage k where, for any watched loss ℓ ∈ {L_obs, L_rew, L_reveal},
`ℓ(k) > μ_ℓ + max(3 s_ℓ, 0.02 μ_ℓ)` at two evaluations in a row. Then:
- λ* = λ_{k−1}, and the kept model is the checkpoint at the end of stage k−1;
- optionally, keep training at the constant λ* (e.g. 5,000 steps), because each stage of the ramp is short and the
  memory may not have finished compressing.

**Lag.** After λ goes up, the memory takes some steps to compress, and the loss rises after that. If S is too short,
the rise appears one or two stages late, and λ* is too large. Check by keeping the checkpoints of the last 3 stages
before the stop and evaluating them in stage 2. If S = 1,000 turns out too short, use S = 2,000.

**What the ramp computes.** It approximates

```
minimise C   subject to   L_obs ≤ μ_obs(1+ε),  L_rew ≤ μ_rew(1+ε),  L_reveal ≤ μ_reveal(1+ε)
```

that is, the cheapest update rule that predicts as well as the unconstrained memory: the knee of the update-cost versus
distortion curve.

The ramp is the open-loop version. A closed-loop version is GECO (Rezende & Viola 2018), which adjusts λ automatically
to sit on the constraint. Use it if the ramp's stop is too noisy.

## 4. What success looks like

The checks are in order of cost. None needs the WM until check 5.

1. **Update profile.** Plot ‖Δ_t‖ against frame t for held-out episodes, with swap and lift onsets marked (from the
   actions). Hoped for: ‖Δ_t‖ ≈ 0 at static frames, and spikes at swaps and lifts. Today every frame moves (0.42).
2. **Time is gone.** Read the time bin out of z at static frames. Today it reads 0.74 from b. Hoped for: chance.
3. **Three blobs.** Static-frame t-SNE coloured by the true cup ([scripts/tsne_carried_b_sg.py](../scripts/tsne_carried_b_sg.py)
   style), with the 15-NN ball read-out from other episodes.
4. **Carrying.** DMT updater (docs/CARRIED_B.md): carry the update from frame 0, with the teacher's z_t as target. The
   target is now mostly constant, with a few jumps. Our pattern so far:
   - a dense target that is correct generalises (the privileged target scores 1.00 out to 10 swaps);
   - a blurry target does not (0.73).

   A piecewise-constant target that holds only the ball is the "correct" case, if checks 1–3 pass.
5. **World model.** Frozen-memory SD3-FM WM conditioned on the memory, scored by exact find on:
   - eval v2 at 0–10 swaps (seen and unseen orders);
   - the real-lift stores.

   Compare with:
   - the frozen z: 0.40 unseen;
   - the carried b: 0.86 unseen, 0.73 at 5–10 swaps.

   Use paired McNemar tests.

## 5. Risks and open questions

- **Uniformity works against C.** L_unif spreads the z of all anchors in the batch, including different times of the same
  episode, so it rewards a time drift. The ramp will settle where the two balance.
  - If C cannot remove time, compute L_unif across episodes only (anchors at the same t), or drop it once C is on.
  - C itself does not need uniformity to avoid collapse, because the losses guard the knee.
- **Collapse is the expected failure, and the ramp detects it.** If λ is too large, Δ = 0 and z_t = z_0 for every t: no
  memory. L_reveal rises first, and the stop rule triggers.
- **Static nuisances stay** (§2.3). Add the z_0 cost only if checks 2–3 show leftovers that do not change over time.
- **Does D need time?** It sees the frames from t on, so the episode phase is visible. If L_obs rises early in the ramp
  while L_reveal stays flat, D was using the time in z. That is acceptable: λ* stops before it is removed.
- **The 8-d b version.** The same C can replace or add to the KL in the stage-1 bottleneck
  ([scripts/ball_bottleneck_smtdec_sg.py](../scripts/ball_bottleneck_smtdec_sg.py)). Penalise ‖b_{t+1} − b_t‖ through
  the frozen SMT decoder. That run takes minutes, not hours, so it is a quick test of the mechanism.
  - Earlier attempts to remove time from b failed: HSIC on t (0.74 → 0.71) and time-matched uniformity.
  - Those needed time named as the nuisance. C needs nothing named: it charges every change.

## 6. Result: quick version on the 8-d bottleneck b (2026-11-21)

**Run:** [scripts/ball_bottleneck_upd_sg.py](../scripts/ball_bottleneck_upd_sg.py) → `outputs/ball_bottleneck/smtdec_b8_beta0.001_upd/`
(log `logs/ball_bottleneck_upd.log`).
- Starts from the stage-1 bottleneck `smtdec_b8_beta0.001`: b = μ(h(z)), decoded through u into the frozen SMT decoder,
  KL weight 0.001.
- Adds λ·‖b_{t+1} − b_t‖/√8 on b's mean.
- Learning rate 3e-4, constant. λ_0 = 0.0019, doubled every 1,000 steps, on the 4090, 2.5 minutes in all.
- It does not use the decoder-input noise of §2.4. The KL's posterior noise plays that role.

**Ramp** (held-out episodes 6,700–7,199, 3,072 anchors). Thresholds = baseline mean + max(3 spreads, 2 %).

| stage | λ | latent MSE | reward BCE | reveal-frame BCE | mean step C |
|---|---|---|---|---|---|
| baseline (λ = 0, mean of 4) | 0 | 0.00309 | 0.0148 | 0.359 | 0.095–0.10 |
| 0 | 0.0019 | 0.00306 | 0.0147 | 0.358 | 0.083 |
| 1 | 0.0038 | 0.00308 | 0.0147 | 0.357 | 0.073 |
| 2 (kept, λ*) | 0.0075 | 0.00308 | 0.0145 | 0.355 | 0.063 |
| 3 | 0.015 | **0.00316** (over) | 0.0146 | 0.357 | 0.053 |
| 4 | 0.030 | **0.00324** (over) | 0.0146 | 0.357 | 0.040 |
| λ* + 3,000 steps | 0.0075 | 0.00308 | 0.0145 | 0.355 | 0.058 |

The latent MSE broke first; both reward losses never rose.

**Diagnostics** on the 150 monitor episodes. The true cup and the phase are used for evaluation only.

| | stage-1 b* (start) | after the ramp |
|---|---|---|
| ball, 10-NN from other episodes (static frames) | 0.72 | 0.72 |
| ball, 15-NN fitted on 100 episodes, scored on 50 | 0.70 | 0.72 |
| ball, linear | 0.55 | 0.59 |
| reveal accuracy | 0.80 | 0.83 |
| time bin (t // 8), 15-NN (chance 0.20) | 0.57 | 0.59 |
| mean step, all frames | 0.114 | 0.066 |
| mean step, static frames | 0.073 | 0.037 |
| mean step, settle / start lift | 0.10 / 0.062 | 0.010 / 0.013 |
| share of the path in swaps / end lifts / end lowering | 41 / 25 / 13 % | 42 / 28 / 16 % |

Here a step is ‖b_{t+1} − b_t‖/√8, grouped by the phase of the arriving frame.

Figure: [figures/ball_bottleneck/smtdec_b8_beta0.001_upd_profile.png](../figures/ball_bottleneck/smtdec_b8_beta0.001_upd_profile.png).

**Reading.**
- **What worked:** the steps halved. The start (settle, start lift) went almost still. Swaps became fewer, larger jumps.
  The ball read-outs held or rose slightly.
- **What did not:** time was not removed (0.57 → 0.59). The memory still drifts through every end lift and lowering.
- **What stopped the ramp:** the latent MSE, not the reward.

The likely reason is in the data. Timing in the shell game is fixed, and the swaps happen under no-op actions. So when
the cups will next move is predictable only from a clock. The decoder sees past frames, not the next one, so the
memory's clock pays for itself in frame prediction. Under this objective, time is a needed variable, not a nuisance.
That is the §5 risk "does D need time?", answered yes.

**Next (not run):** give the clock to the decoder for free. u reads (b_t, t), with t the frame index, which is not
privileged. Then b no longer has to carry time, and the same ramp can squeeze it out.

### 6.1 Second try: reward-led ramp (user, 2026-11-21)

**Changes from the first try:**
- The training loss weights the reward 10×: MSE + 10 × reward BCE + 0.001 × KL + λ·C.
- The stop rule watches only the reward losses (all-frame reward BCE and reveal-frame reward BCE).
- Run `smtdec_b8_beta0.001_updr`, log `logs/ball_bottleneck_updr.log`.

**Ramp:**
- Reward held up to λ = 0.74 (stage 6), about 100× further than the first try.
- At 1.47 and 2.9 both reward losses broke: reveal-frame BCE went 0.358 → 0.365 → 0.377.
- λ* = 0.74. The latent MSE stayed within 0.0031–0.0034 throughout.

| | stage-1 b* | first try (λ* 0.0075) | reward-led (λ* 0.74) |
|---|---|---|---|
| ball, 10-NN from other episodes | 0.72 | 0.72 | 0.76 |
| ball, 15-NN fitted on 100 episodes, scored on 50 | 0.70 | 0.72 | 0.77 |
| ball, linear | 0.55 | 0.59 | 0.64 |
| reveal accuracy | 0.80 | 0.83 | 0.83 |
| time bin, 15-NN (chance 0.20) | 0.57 | 0.59 | 0.60 |
| mean step ‖Δb‖/√8 | 0.114 | 0.066 | 0.012 |
| spread of b (norm of the per-dimension std) | 1.33 | 1.06 | **0.25** |
| step ÷ spread | 0.22 | 0.15 | **0.11** |
| posterior noise σ, the 2 active dimensions | 0.53 / 0.54 | 0.51 / 0.59 | **0.13 / 0.16** |

**Reading: mostly the scale trick of §2.4.**
- b and its posterior noise shrank together, about 5× and 4×.
- The 10× smaller step is therefore mostly a smaller code. Relative to b's own spread, the step only halved
  (0.22 → 0.11), and time is just as readable (0.60).
- The KL at β = 0.001 is far too weak to hold the scale against λ ≈ 0.7.
- The ball read-outs did rise (linear 0.55 → 0.64), so some real simplification happened.

**Fix for the next try (not run):** make the cost scale-free, so that shrinking buys nothing. Two options:
- divide the step by b's spread over the batch, C_rel = mean ‖Δb‖ / √(mean ‖b − mean b‖²);
- or fix the decoder-input noise σ and normalise b (§2.4) in place of the learned posterior σ.

### 6.2 Third and fourth tries: scale-free cost, and fixed scale + fixed noise (user, 2026-11-21)

Both keep the reward-led setup of §6.1 (reward ×10, stop rule on the reward losses only).
- **Scale-free** (`smtdec_b8_beta0.001_updrel`, option 1): C_rel = mean ‖Δb‖ / spread of b over the batch.
  λ* = 6.95, the first break at 13.9.
- **Fixed** (`smtdec_b8_updfix`, option 2): b = μ RMS-normalised per vector; the decoder reads b + 0.3 · noise; no KL;
  2,000 warm-up steps at λ = 0. λ* = 1.35, the first break at 2.7.

**Static-frame diagnostics** (150 monitor episodes):

| | stage-1 b* | scale-free | fixed |
|---|---|---|---|
| ball, 10-NN from other episodes | 0.72 | **0.87** | 0.83 |
| ball, linear | 0.55 | 0.75 | 0.70 |
| time bin (chance 0.20) | 0.57 | 0.58 | 0.66 |
| step ÷ spread | 0.21 | 0.022 | 0.09 (vs 0.30 at its start) |
| share of the path in swaps / end lifts | 41 / 25 % | **5 / 71 %** | 46 / 34 % |

**The memory test: ball at the eval-v2 context end.** That is the last swap frame, before any lift. 5-fold 15-NN, the
protocol of `scripts/b_probe_eval_v2.py`; chance 0.33.

| | 0–4 swaps | 5–10 swaps |
|---|---|---|
| z (512-d) | 0.29 | 0.29 |
| stage-1 b* | 0.55 | 0.36 |
| first try (all losses watched) | 0.54 | 0.36 |
| reward-led | 0.50 | 0.33 |
| scale-free (λ*, +3k steps) | 0.61 | 0.32 |
| fixed (λ*, +3k steps) | 0.56 | 0.31 |
| for reference: the carried b of `bpost_b8_s0` (DMT) | 0.87 | 0.80 |

**Reading.**
- None of the versions makes b* know the ball better after the swaps.
- The static-frame gains come from frames after reveals: the scale-free memory moved 71 % of its path into the end
  lifts and only 5 % into swaps. The cost made swap tracking, a state-dependent move paid for only at the few reveal
  frames, the first thing to go. Updating on reveals is cheap.
- The reward losses barely notice. The reveal-frame loss of the kept scale-free model is 0.378 against 0.358, a 6 %
  rise, while the memory of the swaps is gone.
- So on this teacher, the step cost removes the wrong thing first.
- Time read-out did not fall in any version.

### 6.3 Last try: steps should be 0 or huge (user, 2026-11-21)

**Setup.** The cost now depends on the shape of the step, not its length. The step is measured relative to b's spread
over the batch: d = ‖Δb‖ / spread, with ε = 0.1. Reward ×10, stop rule on the reward losses, as in §6.1–6.2.
- **count** (`smtdec_b8_updl0`): cost 1 − exp(−(d/ε)²). Zero for no move, about 1 for any move bigger than 2ε, so
  it counts moves rather than measuring their size.
- **peak** (`smtdec_b8_updpeak`): cost (d/ε)·exp(1 − d/ε). Non-monotonic: dearest at d = ε, cheaper for bigger jumps.

| | stage-1 b* | count | peak |
|---|---|---|---|
| λ* (first reward break) | – | 15 (30) | 17,949 (none by 2^23 · λ_0) |
| relative step, quantiles 10/50/90/99 % | 0.06 / 0.15 / 0.46 / 0.96 | **0.001 / 0.003 / 0.015 / 1.46** | 1.53 / 1.66 / 1.78 / 2.01 |
| frames that move (d > ε): swap / end lift / end lower / tail | 90 / 67 / 61 / 51 % | **0 / 4 / 13 / 20 %** | 100 % everywhere |
| time bin read-out (chance 0.20) | 0.57 | 0.59 | 0.70 |
| ball at eval-v2 context end, 0–4 / 5–10 swaps | 0.55 / 0.36 | 0.58 / 0.33 (stages 11–13: 0.48–0.57 / 0.32–0.35) | 0.52 / 0.34 |
| reveal-frame reward BCE, kept model | 0.358 | 0.389 | 0.366 |

Figures: [count](../figures/ball_bottleneck/smtdec_b8_updl0_profile.png),
[peak](../figures/ball_bottleneck/smtdec_b8_updpeak_profile.png).

**peak** took the loophole of §5: every frame became a big hop, which is cheap under that cost, so the cost said nothing.
Time became more readable (0.70).

**count** did exactly what was asked: b is frozen for the whole episode and makes one or two huge jumps, but at the end
(the last lowering and the tail), never at a swap. So b holds what it knows at the start, essentially where the ball
started, and does not track it.

This is possible because the frozen SMT decoder tracks swaps itself in the future frames it is fed. For any anchor
before the swaps, "where the ball starts" plus the decoder's own tracking predicts the reveals. Only anchors in the
middle of or just after the swaps need b to have moved, and they are a small share of the anchors. Losing them costs
the reward about 8 %, which is cheaper than paying for one jump per swap.

**Conclusion of the step-cost line (§6–6.3).**
- The cost does sparsify the memory.
- With a decoder that sees the future frames, though, the cheapest sufficient memory is "the state at the start", not
  "the state now". Swap tracking is pushed into the decoder.
- This echoes the user's remark that the future predictor may need a different architecture.
- The carried b of DMT (0.87 / 0.80 at the context end) remains the only b that tracks swaps.

## References

- L. N. Smith, *Cyclical Learning Rates for Training Neural Networks*, WACV 2017 (the learning-rate range test).
- D. J. Rezende, F. Viola, *Taming VAEs*, 2018 (GECO: constrained reconstruction, automatic multiplier).
- L. Wiskott, T. Sejnowski, *Slow Feature Analysis*, Neural Computation 2002.
- T. Wang, P. Isola, *Understanding Contrastive Representation Learning through Alignment and Uniformity*, ICML 2020.

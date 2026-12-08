# Carrying a Minimal Belief: World-Model Memory That Generalises to Unseen and Longer Event Sequences

*Draft, 2026-11-21. Method write-up in paper form. Experiment logs: [CARRIED_B.md](CARRIED_B.md),
[UPDATE_PENALTY.md](UPDATE_PENALTY.md), [TRIPLETLOSS_TESTS.md](TRIPLETLOSS_TESTS.md).*

## Abstract

World models must remember hidden state: things that matter for the future but are not visible now. A learned memory
that summarises the past can predict well on training data and still fail on new event sequences, because it can
memorise the sequences it has seen instead of learning how each event changes the hidden state.

We study this in a cups-and-ball task. A ball is hidden under one of three identical cups, the cups are swapped, and
the world model must predict what a later lift reveals. Training covers 0–4 swaps and only 8 of the 81 possible 4-swap
orders.

Our memory is built in four stages, none of which uses state labels:
1. A sequence encoder is pretrained to predict future frames and reward.
2. Its memory is compressed into an 8-d stochastic bottleneck read by the frozen future decoder.
3. The bottleneck is pushed to keep as little information about the history as possible. The weight on that pressure
   is raised step by step at a fixed learning rate, until the reward prediction degrades.
4. A small recurrent updater learns to carry the bottleneck from the first frame onwards, trained on its own rollouts
   against the bottleneck at every frame (DAgger Memory Training, DMT).

A flow-matching video world model conditioned on this carried memory finds the ball in **all 551 test episodes with
0–10 swaps** (exact-find 1.00), against 0.31 at 5–10 swaps for the uncompressed memory and 0.73 for the same pipeline
without stage 3. On real held-out lifts it scores 0.90 / 0.94 on seen / unseen orders (0.81 / 0.78 without stage 3).

The memory also keeps calibrated uncertainty. After an empty-cup lift it holds about 50/50 between the two remaining
cups through 0–3 swaps; every baseline memory sits at a uniform 1/3.

Two controls isolate the cause:
- the same fine-tuning without the information term leaves generalisation unchanged (0.71 vs 0.97 at 5–10 swaps in a
  read-out from the memory);
- the information term without carrying leaves the target itself no better than before (0.34 at 5–10 swaps).

Minimal information and carrying are both needed.

---

## 1. Introduction

A video world model predicts future frames from past frames and actions. When the relevant state is hidden, the model
needs memory. Two common choices are a long context of past frames and a learned recurrent or summary state. Both can
fit the training data without representing the hidden state in a way that transfers. A summary of the whole past can
identify which training sequence it is in and replay the outcome, which works on seen sequences and fails on new ones.

In the shell game, the hidden state is a single categorical variable, the ball's current cup. The rule that updates it
is simple: a swap of the ball's cup moves the ball. A memory that encodes only the current cup, and updates it with the
swap rule, generalises to any number and order of swaps. A memory that encodes the history does not.

We build such a memory without labels, from two principles:

1. **Minimal sufficiency.** The memory should predict the future (frames and reward) while keeping as little
   information about the past as possible. Information that the current frames already show costs nothing to drop,
   because the decoder sees those frames. Information about the past that the current hidden state already
   summarises, such as the start cup or the swap order, adds nothing.
2. **Carrying.** The memory should be updated frame by frame by a rule that sees only the previous memory and the
   newest frames. A rule with an 8-d state cannot store the history, so it must apply the event rule.

Neither principle is enough alone (§5.3). A minimal target computed by a model that reads the whole prefix still
recognises seen sequences. A carried state that imitates a history-rich target copies the history-rich target's
mistakes.

**Contributions.**
- A four-stage, label-free pipeline: future-predictive memory → bottleneck through the frozen decoder → minimal
  information via a ramped penalty → carried updater (DMT) → world model.
- A constrained way to set the information penalty: raise its weight geometrically at a constant learning rate and
  stop when the held-out reward loss rises.
- Results on generalisation to unseen orders and 2.5× longer sequences, on real held-out lifts, and on calibrated
  uncertainty, with paired significance tests and controls.
- Negative results: shaping the memory with triplet or alignment losses, end-to-end training of the carried state,
  fine-tuning the bottleneck through the world model, and penalising the size or the number of memory updates.

## 2. Problem setting

### 2.1 Environment and data

**Shell game.** Three identical cups, one ball, a fixed camera, 64 × 64 px frames. Each episode has these phases:
1. settle;
2. a start lift of one or all cups (which may or may not show the ball);
3. n swaps of cup pairs, 6 frames each, under no-op actions;
4. 1–3 single-cup end lifts.

Actions are 3 bits, one per cup position (lift / no-op). The reward r_t is 1 on frames where the ball is visible.
Phase timing is fixed. Episodes have at most 76 frames.

**Training store** (`shellgame_train04s`): 7,200 episodes with 0–4 swaps (157 / 440 / 1,347 / 4,068 / 1,188 by swap
count). It contains all orders up to 3 swaps but only **8 of the 81 four-swap orders**. Episodes 0–6,699 are used for
training; 6,700–7,199 are held out for monitoring and read-outs.

**Frames** are encoded once by the frozen SD3 VAE into latents x_t of shape 16 × 8 × 8.

### 2.2 Evaluation

**Eval v2.** Each episode's context ends on the last swap frame. The world model then imagines 16 rollouts for each of
three branches, each branch being a real single-cup lift.
- **Ball here:** a cup counts as "ball here" if at least 8 of the 16 rollouts show the ball. A detector on the decoded
  frames decides whether a rollout shows it.
- **Exact find:** all three cups are answered correctly.
- **Episodes:** seen 0–4 swap orders (109 episodes), unseen 4-swap orders (58), and 5–10 swaps (64 per count, never
  trained).

**Real lifts.** The context is the real episode up to a real end lift in held-out episodes. There are 452 lifts from
seen orders and 87 from unseen 4-swap orders.

**Inference (uncertainty).**
- **A:** the start lift shows one empty cup, then 0–3 swaps follow. The ideal belief is 0 at the tracked empty cup and
  1/2 at each other cup.
- **B:** as A, plus one real end lift. If that lift is empty, the ideal belief is 1 at the remaining cup.
- **Score:** for each cup, p is the share of rollouts showing the ball there, compared with the ideal (Brier score).

**Read-outs from the memory itself.** These are a diagnostic, using the true cup only for scoring. A 15-nearest-
neighbour classifier is fitted on the memory at static frames of 100 held-out episodes and applied to the memory at
the eval-v2 context end.

## 3. Method

The pipeline has four stages (Figure 1). Stage 0 is pretrained once. Each later stage trains one small part and freezes
everything before it.

```
frames x_0..x_t ──► [SMT teacher] ──► z_t (512-d) ──► h ──► (μ_t, σ_t) ──► b_t (8-d) ──► u ──► [frozen SMT decoder] ──► future x, r
                      stage 0                          stage 1–2: KL + min I(h; b)

frames, actions ──► [updater f] ──► carried b_t (8-d, only state) ≈ μ_t        stage 3 (DMT)

carried b_t ──► AdaLN ──► [flow-matching world model] ──► imagined frames        stage 4
```

*Figure 1. The four stages. Only the boxed parts listed for a stage are trained in it.*

### 3.1 Stage 0: future-predictive memory (SMT, P_z→future + reward)

- **Teacher.** A bidirectional transformer reads the frame latents and actions of frames 0..t and outputs one 512-d
  vector, z_t, RMS-normalised.
- **Decoder.** A causal decoder receives z_t, followed by the true frames and actions from t onward, and predicts every
  future latent x_{t+1}, x_{t+2}, … and every future reward. Each prediction sees only z_t and the frames before it.
- **Posterior.** A posterior network predicts z_{t+1} from (z_t, x_{t+1}, a_t).
- **Loss:**

  L₀ = MSE(x̂, x) + BCE(r̂, r) + MSE(f_post(z_t, x_{t+1}, a_t), z_{t+1}) + 0.1 · L_unif(z),

  where L_unif = log mean exp(−2‖z_i − z_j‖²) spreads the memories of a batch.
- **Training.** 20k steps, batch 128, learning rate 3e-4; 65M parameters.

z_t predicts the future well but is organised by episode history. In a 10-nearest-neighbour test at static frames, it
agrees with the **start** cup 97 % of the time and with the **current** cup 71 %. It is at chance on unseen orders.

### 3.2 Stage 1: a stochastic bottleneck through the frozen decoder

- **Bottleneck.** A small network h maps z_t to the mean μ_t and spread σ_t of an 8-d Gaussian. A sample
  b_t = μ_t + σ_t ε, with ε standard normal, is mapped by u back to 512 numbers and replaces z_t in the **frozen**
  stage-0 decoder and reward head.
- **Loss:**

  L₁ = MSE(x̂, x) + BCE(r̂, r) + β · KL(N(μ_t, σ_t²) ‖ N(0, I)),  β = 0.001, ramped up over the first 30 % of training.

- **Training.** Only h and u are trained: 8k steps, batch 48, learning rate 1e-3.
- **Why the decoder must be frozen.** It was pretrained with the full z, so it has already learned to follow cups
  through the future swap frames it is shown. A bottleneck trained jointly with a fresh decoder stayed empty: the new
  decoder never learned to track swaps (§6).
- **Result.** At β = 0.001, b holds about 1.1–1.8 nats in 2 of its 8 dimensions and predicts reveals as well as z
  (0.81 vs 0.82).

### 3.3 Stage 2: minimise the information the bottleneck keeps about the history

**The goals, in order:**
1. b predicts the future.
2. b is compressed by the KL term.
3. b keeps as little information as possible about the history h_t = (x_{0..t}, a_{0..t−1}).

**Why the KL is not enough.** Averaged over samples, the KL of stage 1 equals I(h; b) + KL(q(b) ‖ N(0, I)): the
mutual information plus a penalty on the shape of the overall distribution q(b) of b. The second term also charges
for a multi-modal code (one cluster per cup). We therefore add an explicit estimate of I(h; b). Since z_t is a
deterministic function of h_t, I(h; b) = I(z; b).

**Two estimators.** Both use the encoder's own Gaussian q(b | z):
- **Learned-mixture rate:**

  Î = E[log q(b | z) − log p_ψ(b)],

  where p_ψ is a 16-component Gaussian mixture fitted to the codes at every step by maximum likelihood. This is an
  upper bound on I(h; b), tight when p_ψ equals q(b).
- **Batch mixture:**

  Î = E_i[log q(b_i | z_i) − log((1/(B−1)) Σ_{j≠i} q(b_i | z_j))].

  The other posteriors in the batch stand in for q(b), as in β-TCVAE.

A CLUB upper bound was far too loose here (51 nats against a KL of 1.8), because a few posteriors with tiny σ
dominate it.

**The penalty schedule.** Starting from the stage-1 bottleneck:

  L₂(λ) = MSE + 10 · BCE + 0.001 · KL + λ · Î

The reward weight of 10 makes the reward the quantity to protect. λ follows a geometric ramp at a constant learning
rate (3e-4), so that any change in the losses is due to λ:
1. **Noise floor.** 1,000 steps at λ = 0, with 4 held-out evaluations. For each watched loss ℓ (all-frame reward BCE,
   and reward BCE on frames right after a lift starts, found from the actions), this gives a mean μ_ℓ and a spread
   s_ℓ.
2. **Ramp.** λ_k = λ₀ · 2^k for 1,000 steps each. λ₀ is set so that λ₀ · Î is 1 % of the loss.
3. **Stop rule.** Stop at the first stage k where some ℓ > μ_ℓ + max(3 s_ℓ, 0.02 μ_ℓ) at two evaluations in a row. Keep
   the checkpoint from stage k − 1 and train 3,000 more steps at that λ*.

This approximates the constrained problem: minimise I(h; b) subject to the reward losses staying at their
unconstrained level.

**Ramp outcomes:**

| Estimator | λ* | Reward broke at |
|---|---|---|
| Learned mixture | 0.031 | 0.062 |
| Batch mixture | 0.035 | 0.069 |

On the batch-mixture estimate, the information in b at static frames fell from 1.58 to 0.83 nats.

### 3.4 Stage 3: carry the bottleneck (DMT, DAgger Memory Training)

A recurrent updater keeps only b:

  b_t = b_{t−1} + f(b_{t−1}, e(x_{t−2}), e(x_{t−1}), e(x_t), a_{t−1}),  b_{−1} = learned start vector,

- **Components.**
  - e is a small convolutional frame encoder with 128-d output.
  - f is a 3-layer MLP.
  - The three newest frames let f see motion within a swap without storing it.
- **Targets.** b*_t = μ(h(z_t)) from stage 2, at every frame.
- **Training.**
  - Whole episodes are unrolled from frame 0 on the updater's own states, with no teacher forcing.
  - Loss: mean over frames of ‖b_t − b*_t‖², backpropagated through the unroll.
  - We call this DAgger Memory Training (DMT): like DAgger, the learner is trained on the states it reaches itself,
    with the teacher's target as the label at each one.
  - 6k steps of 64 episodes, learning rate 1e-3, one-cycle schedule; about 5 minutes on one GPU.

### 3.5 Stage 4: the world model

**Model.** A flow-matching video world model on SD3-VAE latents. It is a transformer with 4 blocks, width 256, 4 heads
and patch size 2, with spatial and causal temporal attention.
- **Prediction:** 8 context frames, 16 predicted; x-prediction with diffusion forcing; 16 denoising steps; temporal
  RoPE.
- **Training:** 60k steps of 128 windows, learning rate 1e-4, EMA 0.9999.

**Memory input.**
- The carried b_t is computed causally for every frame, over frames 0..t only, and cached.
- The world model receives the b of the window's last context frame through AdaLN-Zero modulation of every block.
- The memory is frozen while the world model trains. Nothing else in the world model differs from the baselines.

## 4. Experimental setup

**Baselines.** All use the same world model and recipe, differing only in the memory:

| Memory | What it is |
|---|---|
| P_ctx | No memory beyond the 8-frame window. |
| Whole past in context | Every past frame in the context, with block-masked attention. |
| P_txt | An event log written by a vision-language model (VLM) and distilled into a student. |
| P_key-frames | Key frames selected by the event log. |
| Frozen z | The 512-d stage-0 memory itself. |
| Carried b on the stage-1 b* | The same pipeline without stage 2. |

**Controls.**
- **No-I control:** stage 2 with λ = 0 (the same 4k steps of reward-weighted fine-tuning), then DMT.
- **Target only:** the stage-2 b* read directly, without carrying.
- **Privileged target (diagnostic):** DMT on the one-hot true cup instead of b*.

**Statistics.** Exact McNemar tests on paired episodes. One seed per configuration (the main limitation, §7).

## 5. Results

### 5.1 Generalisation to unseen orders and longer sequences

**Table 1.** Eval-v2 exact find. "Ball here" means at least 8 of 16 rollouts show the ball; the score is the mean over
episodes; guessing one cup scores 0.33. Training covers 0–4 swaps; every episode with 5–10 swaps is unseen.

| World model memory | 0–4 seen | 4 unseen | 5 | 6 | 7 | 8 | 9 | 10 | 5–10 |
|---|---|---|---|---|---|---|---|---|---|
| P_ctx (no memory) | 0.10 | 0.10 | | | | | | | |
| frozen z (512-d) | 1.00 | 0.40 | 0.22 | 0.41 | 0.34 | 0.27 | 0.33 | 0.30 | 0.31 |
| carried b on stage-1 b* | 0.97 | 0.86 | 0.88 | 0.84 | 0.78 | 0.62 | 0.64 | 0.62 | 0.73 |
| **carried b on min-I b* (ours)** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |

- **Ours:** every one of the 551 episodes is right.
- **Paired against the carried b on stage-1 b\*:** our model is right on 114 episodes where it is wrong, and the
  reverse happens 0 times (p = 1e-34).
- **Frozen z:** at chance beyond 4 swaps.

### 5.2 Real held-out lifts

**Table 2.** Exact find on real end lifts in held-out episodes (context = the real frames up to the lift).

| World model memory | Seen orders (452) | Unseen 4-swap orders (87) |
|---|---|---|
| frozen z | 0.92 | 0.38 |
| carried b on stage-1 b* | 0.81 | 0.78 |
| **carried b on min-I b*** | **0.90** | **0.94** |

Paired against the carried b on stage-1 b*:

| Store | Ours right, other wrong | Other right, ours wrong | p |
|---|---|---|---|
| Seen | 58 | 19 | 1e-5 |
| Unseen | 14 | 0 | 1e-4 |

Per question, accuracy by the true cup (0 / 1 / 2) is 1.00 / 0.94 / 0.94 on seen and 1.00 / 0.99 / 0.96 on unseen.

### 5.3 What causes the gain: controls

**Table 3.** Ball read from the memory at the eval-v2 context end, without the world model. 15-nearest-neighbour
classifier fitted on each memory's own static frames of 100 held-out episodes; true cups used for scoring only.

| Memory | Info term | Carried | 0–4 seen | 4 unseen | 5–10 |
|---|---|---|---|---|---|
| stage-1 b* (read directly) | – | no | 0.55 | | 0.36 |
| min-I b* (read directly) | ✓ | no | 0.49–0.54 | | 0.31–0.34 |
| carried b on stage-1 b* | – | ✓ | 0.91 | 0.83 | 0.69 |
| carried b, no-I control (same fine-tune, λ = 0) | – | ✓ | 0.87 | 0.86 | 0.71 |
| **carried b on min-I b*, batch mixture** | ✓ | ✓ | **0.98** | **0.97** | **0.97** |
| **carried b on min-I b*, learned mixture** | ✓ | ✓ | **0.99** | **0.97** | **0.98** |
| carried b on the true cup (privileged diagnostic) | – | ✓ | 1.00 | 1.00 | 1.00 |

For the two b* rows, 0–4 seen and 4 unseen are scored together; the value shown is for 0–4 swaps overall.

- **The information term without carrying does nothing.** The minimal b* is no better a ball code than the stage-1
  b*: the teacher behind it still reads the whole prefix.
- **Carrying without the information term reaches 0.69–0.71 at 5–10 swaps.** The fine-tuning alone is not the cause:
  the no-I control raised the information in b to 2.58 nats, and its carried b is no better.
- **Both together approach the privileged target.** The privileged run shows the updater can represent the exact swap
  rule given a clean target, so the limiting factor is the target. Minimising I(h; b) removes what made b* hard to
  carry, even though b* itself is not a better ball code.
- **Fitting a history-rich target longer hurts.** Training the carried b 5× longer on the stage-1 b* lowered 5–10
  swaps from 0.53 to 0.36. The closer the carried state copies a target that memorises seen orders, the less it
  applies the rule.

### 5.4 What the memory looks like

**Figure 2** ([tsne_carried_b_static_minI.png](../figures/ball_bottleneck/tsne_carried_b_static_minI.png)): t-SNE of
the 8-d memories at 3,412 static frames of 150 held-out episodes, coloured by the true cup. 10-NN cup agreement from
other episodes:

| Memory | 10-NN agreement |
|---|---|
| stage-1 b* | 0.72 |
| min-I b* | 0.74 |
| carried b on stage-1 b* | 0.86 |
| carried b, no-I control | 0.89 |
| **carried b on min-I b*** | **0.90–0.92** |

**Figure 3** ([carried_b_pca_depth_minI.png](../figures/ball_bottleneck/carried_b_pca_depth_minI.png)): the carried
memory at the eval-v2 context end, projected on its two principal axes, by swap count.
- **Carried b on stage-1 b\*:** lies on one axis and drifts toward the middle as swaps increase; the cups overlap at
  8–10 swaps (10-NN 0.92 → 0.63).
- **Carried b on min-I b\*:** two well-separated groups, stable from 0 to 10 swaps (0.98–0.99). Cup 0 lies on the
  first axis; cups 1 and 2 are separated cleanly along the second.

**Cups 1 and 2 in the target.** In both targets, the separation between cups 1 and 2 is 0.2–0.3 of the posterior
noise, against 1.6–2.6 for cup 0 versus the others. b* is effectively one bit, "cup 0 or not", an arbitrary symmetry
breaking.

The carried b nevertheless separates all three cups. To keep "cup 0 or not" correct through a swap involving cup 0,
the updater must know whether the ball was under cup 1 or cup 2 beforehand. Carrying a minimal target forces the
updater to represent the full state.

### 5.5 Uncertainty

**Table 4.** Inference stores. p = share of the 16 rollouts showing the ball under a cup; Brier = mean (p − ideal)².

| World model memory | A: p at empty cup (ideal 0) | A: p at the 2 candidates (ideal 0.5) | A Brier | B (inferred): p at ball cup (ideal 1) | B Brier |
|---|---|---|---|---|---|
| P_ctx | 0.29 | 0.31 | 0.065 | 0.50 | 0.133 |
| whole past in context | 0.30 | 0.30 | 0.072 | 0.51 | 0.125 |
| P_txt | 0.28 | 0.32 | 0.064 | 0.49 | 0.133 |
| P_key-frames | 0.29 | 0.31 | 0.066 | 0.48 | 0.132 |
| carried b on stage-1 b* | 0.12 | 0.40 | 0.040 | 0.71 | 0.067 |
| **carried b on min-I b*** | **0.08** | **0.45** | **0.024** | **0.76** | **0.058** |

- **Holding a split belief (A).** After an empty lift, the min-I memory rules out the empty cup and keeps the two
  candidates near 0.45 each.
  - The split stays the same at every swap count from 0 to 3.
  - It is equal at the true and the other candidate (0.45 vs 0.46), so the memory is not secretly committing.
  - No episode collapses to a single cup.
  - All non-carried memories forget the empty lift.
- **Combining two pieces of negative evidence (B).** After a second, empty lift, the ball must be under the last cup.
  p reaches only 0.76 there, and exact find in this case is 0.71, against 1.00 when the ball was shown. This is the
  memory's clearest remaining weakness. Training episodes rarely require it, because the end lifts usually stop once
  the ball is found.

## 6. What did not work

These variants were tried before or alongside the method. Numbers are eval-v2 exact find unless stated.

- **Shaping z with labels from tests.**
  - *VLM-judged triplets on z:* 1.00 seen / 0.47 unseen.
  - *Oracle triplets* (same action and reward = positive): broke the memory (0.09).
  - *Alignment + uniformity with oracle labels:* 1.00 / 0.41 unseen, 0.34 at 5–10.

  Reshaping the history-reading teacher does not make it apply a rule.
- **End-to-end carried state through the frozen decoder, with no b\* target:** 0.19 / 0.10 / 0.07 (0–4 seen / 4
  unseen / 5–10). The reward signal arrives only at future lifts, too sparse to teach the swap rule through up to 76
  update steps. A dense target at every frame is essential.
- **Fine-tuning b inside the world model (flow loss + posterior loss on b), three tries:** b lost the ball every time.
  - Try 1: b collapsed in scale.
  - Tries 2–3: read-out at chance, even with uniformity reduced 100×.

  The flow loss offers only a weak ball signal, and nothing protects what b holds.
- **VLM-derived ball labels for alignment and uniformity on the carried b** (245 labels, 89 % correct):
  - unseen real lifts improved (0.85);
  - 5–10 swaps worsened (0.65);
  - time-matched uniformity was worse still (0.51).
- **Removing time from b with HSIC(b, t):** time read-out only 0.74 → 0.71; 5–10 swaps 0.67. The dense b* target
  pulls the time information back.
- **Penalising memory updates instead of information** (z_{t+1} = z_t + Δ_t, cost on ‖Δ‖, same ramp):
  - The plain length cost let b shrink rather than simplify.
  - A scale-free version moved updates out of swaps and into reveals: only 5 % of the memory's movement fell in swaps.
  - Counting updates gave exactly sparse jumps, but only at the episode end. b froze at its initial value, and the
    decoder, which sees the future frames, tracked the swaps itself.
  - None improved the context-end read-out (≈ 0.55 / 0.33).

  The cheapest sufficient memory under an update cost is the state at the start, not the state now.

## 7. Discussion and limitations

**Why it works.** Three pieces fit together:
- The frozen future decoder defines what the memory must support, and it already handles what the frames show.
- The information penalty, held at the edge where the reward still holds, removes history detail from the target.
- The carried updater, with an 8-d state and no access to the history, must reproduce that target at every frame of
  every training episode. The only general way to do so is the event rule.

The cleaner the target, the more the updater's best fit is the rule rather than a memorised mapping (§5.3).

**Limitations.**
- **One seed** per configuration. A second seed of the full pipeline is the next check.
- **One discrete hidden variable** with a simple rule. Continuous hidden variables are being tested on a bar with a
  hidden centre of mass, OGBar (in progress: same pipeline at frame-skip 5, task reward = bar seated in a slot).
- **Hyperparameters set on the shell game:** the 8-d bottleneck, β = 0.001, the reward weight of 10 and the 2 %
  stopping tolerance.
- **Elimination** of two candidates by combining negative evidence is incomplete (§5.5).
- **Read-outs use the true cup** for scoring (evaluation only). No training stage uses state labels; the reward is
  part of the data.
- **A three-model pipeline.** The SMT, the bottleneck and the updater are trained in sequence. Folding the stages into
  one model (minimal information and DMT directly on z) is untested. A 512-d carried state may need the information
  term to do the work that the 8 dimensions do here.

## Appendix A: hyperparameters

| Stage | Trained | Steps × batch | Learning rate | Key settings |
|---|---|---|---|---|
| 0 SMT | teacher, decoder, posterior, reward head | 20k × 128 | 3e-4 | d = 512, 8-layer teacher, 4-layer causal decoder, 8-layer posterior, uniformity 0.1, reward BCE weight 1 |
| 1 bottleneck | h, u | 8k × 48 | 1e-3 | 8-d, β = 0.001 ramped over 30 % |
| 2 min I(h; b) | h, u, p_ψ | 1k + 1k/stage + 3k × 48 | 3e-4 constant | reward ×10, λ doubles per stage, stop on reward BCE (all frames and lift frames), tolerance max(3σ, 2 %) |
| 3 DMT | e, f, b₋₁ | 6k × 64 episodes | 1e-3 one-cycle | whole-episode unroll, MSE to b* at every frame |
| 4 world model | world model + AdaLN | 60k × 128 windows | 1e-4 | 4 × 256, 8 context + 16 predicted, x-prediction, diffusion forcing, EMA 0.9999 |

## Appendix B: code and runs

| Stage | Script | Run / output |
|---|---|---|
| 0 | `scripts/train_smt_sd3.py` | `logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0` |
| 1 | `scripts/ball_bottleneck_smtdec_sg.py` | `outputs/ball_bottleneck/smtdec_b8_beta0.001` |
| 2 | `scripts/ball_bottleneck_upd_sg.py --penalty mog\|mix` | `outputs/ball_bottleneck/smtdec_b8_info{mog,mix}` |
| 3 | `scripts/ball_post_updater_sg.py` | `outputs/ball_post/bpost_info{mog,mix}_b8_s0` |
| 4 | `scripts/train_sd3fm.py --memory-key`, chain `scripts/binfo_wm_chain.sh` | `logdir/sd3fm/sg04s_sd3fm_pbinfomog_s0` |
| eval | `scripts/eval_shellgame_sd3.py`, `scripts/depth_table_sg.py`, `scripts/infer_calibration_sg.py` | `logdir/sd3fm/<run>/eval_shellgame/` |
| figures | `scripts/tsne_carried_b_sg.py cuda:0 minI` | `figures/ball_bottleneck/*_minI.png` |

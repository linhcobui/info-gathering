# Carried bottleneck memory $b$ (shell game 0–4, 2026-11-20)

A world-model memory that keeps only **where the ball is now** and is **carried frame by frame** by a small update
rule. Conditioning the SD3 flow-matching world model on it lifts eval v2 on **unseen swap orders from 0.40 to 0.86**.

Related: [TRIPLETLOSS_TESTS.md](TRIPLETLOSS_TESTS.md) §10–11 (how we got here), [SD3FM_WM.md](SD3FM_WM.md) (the world
model), the `smt-sd3` / `smt-objectives` skills (the SMT memory $z$).

## 1. Why

- The SMT memory $z$ (P_z→future + reward) holds the ball for **seen** swap orders and is at chance on **unseen** ones
  (MLP probe 0.38 on unseen 4-swap orders).
- $z$ is organised by the ball's **start** cup and the episode's history, not by where the ball is **now**. At static
  frames, 10-NN agreement (neighbours from other episodes; chance in brackets): start cup 0.97 (0.39), lifts done
  0.90 (0.34), time 0.82 (0.20), current cup only 0.71 (0.38).
- Requirement (user): the memory must form three blobs, one per current ball cup.
- **The current ball is special.** It is the only part of the past that the present frames do not show and that still
  changes the future. Phase, a raised cup and time are visible now. The start cup, the swap order and which empty cups
  were lifted add nothing once the current ball is known. So it is the smallest summary of the past that predicts the
  future, given the present.

## 2. Symbols

| Symbol | Meaning |
|---|---|
| $x_t$ | Frame $t$ as an SD3-VAE latent (16 × 8 × 8, from 64 px) |
| $a_t$ | Action taken at frame $t$ (3 lift bits, one per cup position); it produces $x_{t+1}$ |
| $r_t$ | Reward at frame $t$: 1 if the ball is visible |
| $z_t$ | SMT teacher memory over frames $0..t$ (512-d), from P_z→future + reward `sg04s_smt_reward_unif0p1_s0` |
| $h$ | Small MLP: $z_t \mapsto (\mu_t, \sigma_t)$, 8 means and 8 spreads |
| $b_t$ | Bottleneck memory, 8-d. In training $b_t = \mu_t + \sigma_t\epsilon$, $\epsilon \sim \mathcal N(0, I)$ |
| $u$ | MLP $b \mapsto$ 512-d, fed to the frozen SMT decoder in place of $z$ |
| $\beta$ | Weight of the KL term: the price, in nats, of every bit kept in $b$ |
| $b^*_t$ | Target for the updater: $\mu(h(z_t))$ |
| $f$, $e$ | The updater MLP, and a small convolutional frame encoder |

## 3. Method (four stages, each training one small part)

No stage uses ball labels. The true ball cup (`ball_slot`) is only used to score results. Training uses episodes
0–6,699 of `shellgame_train04s` (seen swap orders only). Read-outs use the held-out episodes 6,700–7,199. "Unseen"
means 4-swap orders that appear nowhere in training.

### Stage 0: the full memory $z$ (exists, frozen)

P_z→future + reward: a bidirectional teacher writes $z_t$ from frames $0..t$. A causal decoder sees $z_t$ plus the
future frames and actions, and is trained to predict every future latent frame and reward.

### Stage 1: squeeze $z$ into $b$ (`scripts/ball_bottleneck_smtdec_sg.py`)

- $b_t$ is sampled from $h(z_t)$, then $u(b_t)$ replaces $z_t$ in the **frozen** SMT decoder and reward head. That
  decoder already follows the cups through future swap frames and sees the present.
- Loss = the SMT future loss (latent MSE + reward BCE, means over up to 76 future frames)
  $+\ \beta\,\mathrm{KL}\big(\mathcal N(\mu,\sigma^2)\,\Vert\,\mathcal N(0,I)\big)$ (nats per sample).
- $\beta$ ramps up from 0 over the first 30 % of the run. Without the ramp, the decoder learns to ignore $b$ first.
- 8k steps × 48 frames; only $h$ and $u$ train.
- **Why $b$ keeps only the current ball:** what the frames show costs nothing, because the decoder sees them. The start
  cup and the swap order cost KL and don't improve the predictions once the current ball is known.

A first version with its own small GRU reward decoder (`scripts/ball_bottleneck_sg.py`) kept almost nothing in $b$
(0–0.56 nats; reveal accuracy 0.68–0.74, about the memoryless 0.66). The GRU never learned to follow swaps through the
future frames.

### Stage 2: carry $b$ by itself (`scripts/ball_post_updater_sg.py`)

$$b_t = b_{t-1} + f\big(b_{t-1},\ e(x_{t-2}),\ e(x_{t-1}),\ e(x_t),\ a_{t-1}\big),\qquad b_{-1} = \text{learned start vector}$$

- **$b$ (8-d) is the only state carried** from frame to frame. Seeing the 3 newest frames lets $f$ detect a swap in
  motion without storing it.
- Whole episodes are unrolled from frame 0, with no teacher forcing. Loss
  $\frac1T\sum_t \lVert b_t - b^*_t\rVert^2$, trained through the whole unroll: **DMT, DAgger Memory Training**: like DAgger, the student is trained on the states it reaches itself (its own unrolled $b_{t-1}$), with the teacher's $b^*$ as the label at every one of them. 6k steps × 64
  episodes, about 5 min on the 3060 Ti.
- **Why it can generalise when $b^*$ can't:** $f$ cannot memorise a long history in 8 numbers. To match $b^*$ at every
  frame of every seen episode, it must learn "ball here, these two cups swap → ball there". That rule doesn't depend on
  the swap order.

### Stage 3: condition the world model on $b$ (`scripts/bpost_sg04s_chain.sh`)

- The carried $b_t$ is computed causally (frames $0..t$ only) for every frame of the train, eval v2, wait04 and old-eval
  caches, and stored as `smt_z/bpost_b8_s0`. The real-lift stores copy it.
- World model `sg04s_sd3fm_pbpost_s0`: the same SD3 flow-matching model and recipe as the frozen P_z→future + reward
  model `sg04s_sd3fm_preward_s0`. That is 8 context frames, 16 predicted, 60k steps × 128 windows, with the memory
  given through AdaLN. **The only change is the memory:** the 8-d carried $b$ at the window's last context frame,
  instead of the 512-d $z$.
- Evaluation: the standard scripts. The memory is $b$ carried over the real frames up to the last context frame. The
  world model imagines 16 rollouts per lifted cup, and the ball counts as "here" if at least 8 of 16 show it.

## 4. Results

### Stage 1: β sweep (frozen-decoder version, 8-d $b$)

Read-out on the 3,412 static frames of 150 held-out episodes (frames identical to the previous one, after the start
lift begins to move). "10-NN" = how often the 10 nearest frames from other episodes share the current or start cup
(Euclidean on $\mu$; cosine for $z$; chance ≈ 0.39). "Before found" = frames before the ball is revealed at an end
lift. Reveal accuracy = the predicted ball / no ball at the frame after each end-lift action, on held-out episodes
(memoryless ≈ 0.66).

| memory | info in $b$ (nats, $\tfrac12\mu^2$) | reveal acc | 10-NN current / start, all static | 10-NN current / start, before found |
|---|---|---|---|---|
| $z$ (512-d) | – | 0.82 | 0.71 / 0.97 | 0.70 / 0.98 |
| **$b$, β = 0.001** | **1.1 in 2 of 8 dims (= log 3)** | **0.81** | 0.72 / 0.63 | **0.82 / 0.70** |
| $b$, β = 0.003 | 0.2 | 0.66 | 0.62 / 0.63 | 0.71 / 0.73 |
| $b$, β = 0.01 | 0 | 0.66 | 0.69 / 0.60 | 0.80 / 0.69 |

At β = 0.001, $b$ keeps exactly one three-way choice. It predicts reveals as well as $z$ and largely drops the start
cup. It also forgets the ball once it has been found (10-NN 0.51 after the reveal), because nothing left in the future
depends on it. Cups 1 and 2 still overlap in its two informative dimensions.

Figures: [tsne_bottleneck.png](../figures/ball_bottleneck/tsne_bottleneck.png),
[b_raw_dims.png](../figures/ball_bottleneck/b_raw_dims.png).

### Stage 2: the carried $b$ generalises

Ball cup from a 15-NN classifier fitted on $b^*$ of the held-out static frames. Real-lift stores: the frame before
each real end lift. Seen = 452 items from training-order episodes; unseen = 87 items from unseen 4-swap orders.
Chance 0.33.

| memory | seen lifts | **unseen lifts** |
|---|---|---|
| target $b^* = \mu(h(z))$ (not carried) | 0.70 | 0.38 |
| **carried $b$** | 0.65 | **0.64** |

The target is at chance on unseen orders, but the carried $b$ scores the same on seen and unseen. So the updater
learned a rule that works for any order, not the target's seen-only mapping. On all static frames the carried $b$ is
still less sharp than its target (0.55 vs 0.80). After 6k steps it explains about 88 % of the target's variance.

### Stage 3: world model conditioned on $b$

Exact find = all 3 cups right, with "ball here" iff at least 8 of 16 rollouts show it, averaged over episodes. Eval v2
0–4 has 109 seen-order episodes and 58 unseen-order episodes (all 4-swap).

| world model | memory | eval v2 seen | **eval v2 unseen** | real lifts seen / unseen |
|---|---|---|---|---|
| P_ctx (no memory) | – | 0.10 | 0.10 | – |
| P_z→future + reward, frozen | 512-d teacher $z$ | 1.00 | 0.40 | 0.92 / 0.38 |
| + VLM triplet, frozen | 512-d teacher $z$ | 1.00 | 0.47 | 0.99 / 0.40 |
| **carried $b$** | **8-d carried $b$** | **0.97** | **0.86** | 0.81 / **0.78** |

Real lifts: seen = 452 items (training-order episodes 6,700–7,199), unseen = 87 items (unseen 4-swap orders); the
context is the real frames up to the lift. The unseen-lift eval was rerun after a concurrent lift-store rebuild:
same result (0.782).

**Paired per-episode test against the frozen-$z$ world model** (same episodes; counts where only one model is right;
McNemar exact):

| | $b$ right, $z$ wrong | $z$ right, $b$ wrong | p |
|---|---|---|---|
| eval v2 unseen (58) | 28 | 1 | 1e-7 |
| real lifts unseen (87) | 40 | 5 | 8e-8 |
| eval v2 seen (109) | 0 | 3 | 0.25 |
| real lifts seen (452) | 13 | 62 | 8e-9 |

Unseen orders: a large, certain gain. Seen real lifts: a real loss (0.92 → 0.81). The carried $b$ is less sharp than
the target on seen data (§4, stage 2: 0.55 vs 0.80 at static frames), and seen real lifts include later lifts that the
512-d $z$ answers by memory of the exact sequence.

### Stage 3: out to 10 swaps (training has 0–4)

Eval v2 exact find by swap count (`scripts/depth_table_sg.py`, runs scored with `--max-swaps 10`). Seen = the swap
sequence is in training; every episode with 5–10 swaps is unseen. Guessing one cup at random ≈ 0.33.

| world model | 0–4 seen (109) | 4 unseen (58) | 5 (64) | 6 (64) | 7 (64) | 8 (64) | 9 (64) | 10 (64) | 5–10 (384) |
|---|---|---|---|---|---|---|---|---|---|
| frozen $z$ (P_z→future + reward) | 1.00 | 0.40 | 0.22 | 0.41 | 0.34 | 0.27 | 0.33 | 0.30 | 0.31 |
| frozen $z$, align + uniformity (oracle-2 labels) | 1.00 | 0.41 | 0.36 | 0.36 | 0.47 | 0.25 | 0.42 | 0.19 | 0.34 |
| **carried $b$** | 0.97 | **0.86** | **0.88** | **0.84** | **0.78** | **0.62** | **0.64** | **0.62** | **0.73** |

Paired against frozen $z$ (same episodes; counts where only one model is right; exact McNemar): 5–7 swaps 111 vs 13
(p = 2e-20); 8–10 swaps 79 vs 15 (p = 1e-11). The frozen-$z$ models are at chance beyond 4 swaps. The carried $b$
holds 0.78–0.88 up to 7 swaps and about 0.62 at 8–10, i.e. at 2–2.5× the longest training length.

Rollout MSE on the world model's own validation windows (SD3 latents vs the real future, at step 44k):

| | mean | 1 step | 4 steps | 8 steps | 16 steps |
|---|---|---|---|---|---|
| frozen $z$ | 0.051 | 0.0086 | 0.045 | 0.086 | 0.022 |
| **carried $b$** | **0.038** | **0.0062** | **0.024** | **0.078** | **0.018** |

### Diagnostics: why does accuracy fall at 8–10 swaps? (2026-11-20)

Ball cup read directly from the carried state at the eval-v2 context end, without the world model
(`scripts/ball_post_updater_sg.py depth`). For the $b^*$ target: a 15-NN classifier fitted on $b^*$ of the held-out
static frames. For the privileged target: argmax. Chance 0.33.

| updater (all 6k steps unless noted) | target fit, static frames | 0–4 seen | 4 unseen | 5 | 6 | 7 | 8 | 9 | 10 | 5–10 |
|---|---|---|---|---|---|---|---|---|---|---|
| $b^*$ target (the $b$ used above) | 0.55 | 0.72 | 0.66 | 0.56 | 0.52 | 0.47 | 0.52 | 0.56 | 0.53 | 0.53 |
| $b^*$ target, 30k steps | 0.64 | 0.76 | 0.59 | 0.45 | 0.41 | 0.31 | 0.38 | 0.36 | 0.27 | 0.36 |
| **true ball cup (privileged, diagnostic)** | 1.00 | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |

- **The updater can learn the exact swap rule.** With a correct target it is perfect out to 10 swaps (2.5× the training
  length), on both real-lift stores too (1.00 / 1.00).
- **The limit is the target.** $b^* = \mu(h(z))$ inherits the SMT's errors: cups 1 and 2 overlap, and it is only 0.80
  at static frames even on seen data.
- **Training longer on $b^*$ hurts.** At 30k steps the state fits $b^*$ better (0.64 vs 0.55; monitor MSE 0.12 vs
  0.21), but 5–10 swaps fall to 0.36. Copying a target that memorises seen orders more closely replaces the general
  rule with that memorisation. Early stopping was accidentally helping. Undertraining is not the problem.

Next: a sharper target without labels, e.g. train the updater end-to-end through the frozen SMT decoder with the KL
bottleneck (no $b^*$), or the §6 2 × 2.

### First attempt at the fix: end-to-end updater (2026-11-20, failed)

`scripts/ball_e2e_updater_sg.py`, chain `scripts/be2e_sg04s_chain.sh`, state `be2e_b8_s0`, world model
`sg04s_sd3fm_pbe2e_s0`. The carried state is trained through the frozen SMT decoder, with no $b^*$:
- $\mu_t = \mu_{t-1} + f_\mu(\cdot)$ is carried; a per-frame spread $\sigma_t$ is added only for decoding;
- $u(\mu_t + \sigma_t\epsilon)$ replaces $z$ at 4 random frames per episode;
- loss = future latent MSE + reward BCE $+\ 0.001 \cdot \mathrm{KL}$ on every frame; 20k × 32 episodes.

| | read-out from the state (15-NN, true cups for scoring only): static frames / eval v2 0–4 seen / 4 unseen / 5–10 / real lifts seen, unseen | WM eval v2: 0–4 seen / 4 unseen / 5–10 |
|---|---|---|
| $b^*$ updater (6k) | – / 0.72 / 0.66 / 0.53 / 0.65, 0.64 | 0.97 / 0.86 / 0.73 |
| end-to-end updater | 0.77 / 0.48 / 0.31 / 0.31 / 0.56, 0.45 | **0.19 / 0.10 / 0.07** |

It holds the ball at rest in seen episodes, but loses it right after swaps. KL settled at 0.9 nats in one dimension,
less than log 3. The WM on it is at or below the memoryless level. Likely cause: a sparse, delayed signal. The decoder
only needs the ball at future lifts, so credit has to flow back through up to 76 update steps to teach the swap rule.
The $b^*$ and privileged updaters had a target at every frame. Untried fixes: start from the $b^*$ updater and only
fine-tune end to end, or decode from every frame with a lower β.

### Variants of the carried $b$ (2026-11-20)

Each fine-tunes the $b^*$ updater `bpost_b8_s0` for 3k steps (lr 3e-4). Read-out = ball cup from the carried $b$ at the
eval-v2 context end, by a 15-NN fitted on that $b$'s own static frames of 100 held-out episodes (true cups for scoring
only). WM = frozen-memory world model, eval v2 exact find. Chance ≈ 0.33. Time bin = 8-frame bin of $t$ predicted from
$b$ by a 15-NN (chance 0.21).

| variant | extra loss terms | read-out 4 unseen / 5–10 | time bin from $b$ | WM 0–4 seen / 4 unseen / 5–10 |
|---|---|---|---|---|
| original `bpost_b8_s0` | – | – | – | **0.97 / 0.86 / 0.73** |
| control `bctl_b8_s0` | none (+3k steps on $b^*$) | 0.79–0.81 / 0.67 | 0.74 | – |
| `bvlm_b8_s0` | VLM align + uniformity (weight 1, 245 labels) | 0.66 / 0.43 | – | 0.95 / 0.88 / 0.65 |
| `btm_b8_s0` | VLM align + time-matched uniformity (6-frame bins) | 0.66 / 0.46 | – | 0.87 / 0.66 / 0.51 |
| `bhsict_b8_s0` | normalised HSIC($b$, $t$), weight 1 | 0.86 / 0.65 | 0.71 | 0.93 / 0.78 / 0.67 |

VLM labels (`scripts/build_vlm_ball_labels_sg.py`): from the VLM's own words about each test ("a ball is revealed under
the left cup"), majority over its answers, cup words mapped by its own action descriptions. 245 tests labelled, 89 %
right (privileged check only). `bvlm` gives the best unseen real lifts so far (0.85 vs 0.78), but every VLM term hurt eval v2 at 5–10
swaps. HSIC on $t$ barely lowered the time information in $b$ (0.74 → 0.71): the dense $b^*$ target carries time and pulls it back.
Untried: take time out of the target, $\tilde b^*_t = b^*_t - \mathbb E[b^* \mid t] + \mathbb E[b^*]$ (the ball cup is
uniform at every $t$ in the data, 0.333 / 0.333 / 0.335 per 8-frame bin).

### Stage 1.5: fine-tune the teacher $b$ with the world model (user, 2026-11-21; stopped: lost the ball in all 3 tries)

The point is to sharpen the stage-2 target before distilling. `train_sd3fm.py --smt-finetune
logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 --smt-memory posterior --smt-b-dim 8 --smt-b-init <stage-1 net.pt>`
(`SmtFinetuneWM` with a b head, `src/world_model/models/smt_sd3/finetune.py`):
- $b_t = \mu(h(z_t))$, with the SMT teacher and $h$ (from stage 1) both trained here;
- the WM reads $m = b_t + f_b([b_t, x_{t+1}, a_t])$ through AdaLN (8-d);
- losses: the flow-matching loss + 1 × posterior loss $\lVert m - b_{t+1}\rVert^2$ (both sides live) + 0.1 × uniformity
  on the unit $b_t$;
- 60k × 128 windows, gradient accumulation 4: the earlier posterior fine-tune recipe, with $b$ instead of $z$.

**First run collapsed (2026-11-21).** `sg04s_sd3fm_bft_posterior_s0` scored like a memoryless model (eval v2 0–4 seen 0.09,
5–10 0.08; rollout MSE 0.054 vs 0.037 for the 512-d $z$ fine-tune). Its $b$ shrank to about 0.03 per dimension (vs about 1
in stage 1), and the ball read-out fell to 0.61. Cause: nothing fixed $b$'s scale. The both-live posterior loss is
smallest when $b \to 0$, and uniformity on the unit-normalised $b$ does not care about scale; the SMT's own $z$ is
RMS-normalised, which is why the $z$ fine-tunes did not collapse. Fix: $b$ is RMS-normalised ($\lVert b\rVert = \sqrt 8$).
Rerun as `sg04s_sd3fm_bftn_posterior_s0` → `bpostftn_b8_s0` → `sg04s_sd3fm_pbpostftn_s0` (`scripts/bftn_sg04s_chain.sh`).

**Rerun with RMS-normalised $b$ also lost the ball (stopped at step 9k).** At step 8k, a 5-fold 15-NN read-out of
the teacher's $b$ at the eval-v2 context end gave 0.25 (0–4 swaps) and 0.31 (5–10). Chance is 0.33; the stage-1 $b^*$
behind `bpost_b8_s0` gives 0.55 / 0.36 (correction 2026-11-21: 0.87 / 0.80 is the CARRIED b of `bpost_b8_s0`, not $b^*$; the guard's 0.6 threshold was set from that wrong reference, though 0.25–0.31 is still below the 0.55 start). Likely cause: uniformity at weight 0.1 (loss about −0.31) is about 100 × the
flow loss (about 0.001). In 8 dimensions it reorganises $b$ to spread evenly, while the flow signal about the ball,
needed only at a few reveal frames, is far too weak to hold it. The 512-d $z$ fine-tunes could spread out and still
keep the ball; 8 dimensions cannot.

**Third try, uniformity 0.001, $b$ RMS-normalised, also lost the ball (stopped by the guard at step 8.5k).**
`sg04s_sd3fm_bftu_posterior_s0`: the same read-out gave 0.31 (0–4 swaps) and 0.31 (5–10), i.e. chance. The guard is
`scripts/bft_guard.sh`. So the uniformity weight was not the cause, or not the only one. In all three tries, once the
WM's flow loss trains the 8-d $b$, the ball goes, even though the stage-1 $b^*$ starts at 0.55 (0–4) on this read-out. The flow signal about
the ball comes only at a few reveal frames and is far smaller than everything else the WM wants from $b$ (about 0.001
total flow loss). Nothing in this recipe protects what $b$ already holds.

Planned after a pass (not run): eval this WM; cache the fine-tuned teacher's $b^*$ (`scripts/cache_ft_b_targets.py`); stage 2 updater
`bpostft_b8_s0` distilled from it (6k, DMT); stage 3 WM `sg04s_sd3fm_pbpostft_s0`; eval v2 0–10 + real lifts. Chain
`scripts/bft_sg04s_chain.sh`.

### Minimising $I(h; b)$ on top of future prediction and KL (user, 2026-11-21)

**Goals, in order (user):**
1. $b$ predicts the future (frames and reward) through the frozen SMT decoder.
2. KL ($\beta$ = 0.001) compresses $b$ and makes holding information costly.
3. Final: $\min I(h; b)$, where $h$ is the history $b$ is computed from (frames $0..t$ and actions, i.e. $z_t$).

**Why goal 3 differs from KL.** $\mathrm{KL}(q(b\mid z)\,\Vert\,\mathcal N(0,I))$ averaged over samples equals
$I(h;b) + \mathrm{KL}(q(b)\,\Vert\,\mathcal N(0,I))$. So the KL also charges for the shape of the marginal $q(b)$: three
blobs cost extra. An estimate of $I(h;b)$ charges only for information.

**Method** (scripts/ball_bottleneck_upd_sg.py `--penalty mix|mog`, chain scripts/info_b_chain.sh):
- Start from the stage-1 bottleneck. Loss = latent MSE + 10 × reward BCE + 0.001 × KL + λ · Î(h; b).
- λ is doubled every 1,000 steps at a constant learning rate (3e-4). Stop when either held-out reward loss rises
  (docs/UPDATE_PENALTY.md §3), keep the stage before, then train 3,000 more steps at λ*.
- Then stage 2 (DMT, 6k steps) on the new $b^*$.

Two estimators of $I$:
- **mix:** $\mathbb E\big[\log q(b_i\mid z_i) - \log \tfrac{1}{B-1}\sum_{j\ne i} q(b_i\mid z_j)\big]$. The batch's other
  posteriors stand in for the marginal (as in β-TCVAE).
- **mog:** $\mathbb E[\log q(b\mid z) - \log p_\psi(b)]$, with $p_\psi$ a learned mixture of 16 Gaussians fitted to the
  codes at every step. This is an upper bound on $I$, tight when $p_\psi$ = the marginal.
- CLUB (Cheng et al. 2020) was tried and dropped: about 51 nats against a KL of about 1.8, so far too loose. A few
  posteriors with tiny σ dominate it.

**Ramp.**
- **mix:** λ* = 0.035; the reward broke at 0.069 (reveal-frame BCE 0.357 → 0.396).
- **mog:** λ* = 0.031; the reward broke at 0.062.

**Effect on the target $b^*$** (150 monitor episodes, static frames):
- $I$ (mix estimate, batches of 256) went 1.58 → 0.83 nats.
- KL to $\mathcal N(0,I)$ went 1.83 → 0.95 (mix) and 1.07 (mog).
- Ball read-out of $b^*$ itself at the eval-v2 context end barely changed: 0.54 / 0.34 (mix) and 0.49 / 0.31 (mog),
  against 0.55 / 0.36.
- Time-bin read-out 0.58 (unchanged).

**Effect on the carried $b$ after DMT.** Read-out: 15-NN fitted on the carried $b$ at static frames of 100 held-out
training episodes (true cups, evaluation only), applied at the eval-v2 context end (last swap frame), 64 episodes per
swap count.

| carried $b$ (DMT on …) | 0–4 seen | 4 unseen | 5 | 6 | 7 | 8 | 9 | 10 | 5–10 |
|---|---|---|---|---|---|---|---|---|---|
| stage-1 $b^*$ (`bpost_b8_s0`, re-scored) | 0.91 | 0.83 | 0.80 | 0.75 | 0.72 | 0.61 | 0.61 | 0.63 | 0.69 |
| control: same 4k-step reward×10 fine-tune, no $I$ term (`bpost_infoctl_b8_s0`) | 0.87 | 0.86 | 0.81 | 0.81 | 0.77 | 0.61 | 0.64 | 0.63 | 0.71 |
| **$\min I$, mix** (`bpost_infomix_b8_s0`) | **0.98** | **0.97** | 0.95 | 0.98 | 0.98 | 0.98 | 0.95 | 0.98 | **0.97** |
| **$\min I$, mog** (`bpost_infomog_b8_s0`) | **0.99** | **0.97** | 1.00 | 0.97 | 1.00 | 1.00 | 0.95 | 0.98 | **0.98** |

- The control rules out the reward fine-tune and a fresh DMT run as the cause; the $I$ term is what moved the carried
  memory. The control's $b^*$ holds more information (mix estimate 2.58 nats), the penalised ones 0.83.
- The penalised $b^*$ is no better a ball code by itself. What changed is that it became a target an updater can
  carry: the updater learns the swap rule and holds it to 10 swaps.
- Caveats:
  - one seed each;
  - the read-out uses true cups (evaluation only);
  - the `lifts_*` numbers in the metrics files use a read-out fitted on $b^*$, not on the carried $b$, so they are not
    comparable here;
  - the decisive test is stage 3; see below.

**Stage 3: the WM on the carried min-I $b$** (`sg04s_sd3fm_pbinfomog_s0`, learned-mixture version; recipe of
`sg04s_sd3fm_pbpost_s0`: frozen carried $b$ through AdaLN, 60k × 128; chain `scripts/binfo_wm_chain.sh`). Exact find =
all 3 cups right, majority of K = 16 rollouts per cup; eval v2 at 64 episodes per swap count above 3.

| WM | 0–4 seen | 4 unseen | 5 | 6 | 7 | 8 | 9 | 10 | 5–10 | real lifts seen | real lifts unseen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| carried $b$ on stage-1 $b^*$ (`sg04s_sd3fm_pbpost_s0`) | 0.97 | 0.86 | 0.88 | 0.84 | 0.78 | 0.62 | 0.64 | 0.62 | 0.73 | 0.81 | 0.78 |
| **carried $b$ on min-I $b^*$ (`sg04s_sd3fm_pbinfomog_s0`)** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **0.90** | **0.94** |

- All 551 eval-v2 episodes (0–10 swaps) right.
- McNemar, paired by episode (exact find): eval v2 114 vs 0 discordant, p = 1e-34; real lifts seen 58 vs 19,
  p = 1e-5; unseen 14 vs 0, p = 1e-4.
- Per-question accuracy on real lifts by the true final cup: seen 1.00 / 0.94 / 0.94, unseen 1.00 / 0.99 / 0.96
  (cups 0 / 1 / 2). Cups 1 and 2 are close together in $b$ but the WM tells them apart; the remaining real-lift misses
  lean slightly to cups 1 and 2.
- One seed. The batch-mixture version (`sg04s_sd3fm_pbinfomix_s0`) is still training.

**Uncertainty (inference axis, `data/shellgame_infer.zarr`, docs/SHELLGAME_DATA.md §7; 2026-11-21).**
- **A:** the start lift is one EMPTY cup, then 0–3 swaps. Ideal P(ball): 0 at the tracked empty cup, 1/2 at each
  other cup.
- **B:** A plus one real end lift. If that lift is empty ("inferred"), the ball is under the remaining cup (ideal 1);
  if it shows the ball, ideal 0 at both remaining cups.
- p = share of the K = 16 rollouts showing the ball under that cup. Brier = mean (p − ideal)² over questions.
- "Committed" = one candidate ≥ 13/16 and the other ≤ 3/16.
- Script: `scripts/infer_calibration_sg.py`.

| WM | A: p at the empty cup (ideal 0) | A: p at the 2 candidates (ideal 0.5) | A: committed eps | A Brier | B inferred: p at the ball cup (ideal 1) | B: p elsewhere | B Brier |
|---|---|---|---|---|---|---|---|
| P_ctx (`sg04s_sd3fm_h8f16_s0`, 60k) | 0.29 | 0.31 | 0.00 | 0.065 | 0.50 | 0.17 | 0.133 |
| whole past (`sg3_sd3fm_full_s0`) | 0.30 | 0.30 | 0.00 | 0.072 | 0.51 | 0.16 | 0.125 |
| P_txt | 0.28 | 0.32 | 0.00 | 0.064 | 0.49 | 0.16 | 0.133 |
| P_key-frames | 0.29 | 0.31 | 0.00 | 0.066 | 0.48 | 0.16 | 0.132 |
| carried $b$ on stage-1 $b^*$ (`pbpost`) | 0.12 | 0.40 | 0.03 | 0.040 | 0.71 | 0.09 | 0.067 |
| **carried $b$ on min-I $b^*$ (`pbinfomog`)** | **0.08** | **0.45** | 0.00 | **0.024** | **0.76** | **0.08** | **0.058** |

- **A:** the min-I memory keeps the 50/50 belief: 0.45 ± 0.16 on the candidates, the same at the true and the other
  candidate (0.45 / 0.46) and at every swap count, with the empty cup excluded. The earlier WMs forget the empty lift
  and sit at ~1/3 everywhere.
- **B, the elimination step (the ball is under the cup neither lifted):** this is the weak point. Exact find is
  0.71 in the inferred case (1.00 when the ball was shown), against 0.70 for `pbpost`. The p at the ball cup is
  0.76, not 1.

**Random slack between swaps (2026-11-21; `data/shellgame_eval_slack4.zarr`, `scripts/generate_shellgame_eval_slack4.py`).**
- **Design:** 4 swaps. Seen orders: all 8 trained four-swap orders × 3 start cups = 24 pairs. Unseen: 64 pairs drawn
  from the 73 untrained orders. Each pair appears twice: back to back (as in training), and with 1–10 still frames in
  each of the 3 gaps between swaps (uniform per gap; a swap is 6 frames; training never has slack).
- **Scoring:** eval-v2 layout and exact find. The last column is the paired comparison of no slack vs slack over the
  88 pairs: count where only the no-slack copy was right / count where only the slack copy was right, with the exact
  McNemar p. Script `scripts/slack4_table.py`.

| WM | seen, no slack | seen, slack | unseen, no slack | unseen, slack | paired |
|---|---|---|---|---|---|
| P_ctx | 0.08 | 0.04 | 0.11 | 0.09 | 9 / 7, p = 0.8 |
| frozen $z$ | 1.00 | 0.67 | 0.48 | 0.23 | 29 / 5, p = 4e-5 |
| carried $b$ on stage-1 $b^*$ | 0.92 | 0.29 | 0.91 | 0.33 | 55 / 3, p = 2e-13 |
| carried $b$ on min-I $b^*$, learned mixture | 1.00 | 0.21 | 1.00 | 0.34 | 61 / 0, p = 9e-19 |
| carried $b$ on min-I $b^*$, batch mixture | 1.00 | 0.38 | 1.00 | 0.38 | 55 / 0, p = 6e-17 |

**Slack breaks every memory, and the carried $b$ worst: it falls to about chance.**

Read-out from the carried $b$ after each swap: 15-NN fitted on the training cache's carried $b$ at static frames of
100 held-out episodes; true cups for scoring only.

| min-I carried $b$ | swap 1 | swap 2 | swap 3 | swap 4 |
|---|---|---|---|---|
| no slack | 0.91 | 1.00 | 0.99 | 0.97 |
| slack | 0.91 | 0.64 | 0.42 | 0.39 |

The first swap, which comes before any slack, is tracked. The ball is lost from the first gap on.
- During slack frames $b$ keeps moving: 0.065 per frame, about 20 % of a swap step, where it should not move at all.
- The updater learned the swap rule tied to the fixed back-to-back rhythm (a clock), not to the cup motion alone.
- This fits the time information the target $b^*$ still carries (time read-out 0.58). The updater copies it.

**Next options:**
- Take time out of the target (e.g. centre $b^*$ per time step).
- Penalise $b$'s movement on frames where the image does not change.
- Train with variable slack. This is the planned `train04s_slackyaw` store, a change of data rather than of method.

### The same recipe on the CoM bar (OGBar v4, 2026-11-21/22): no memory at any stage

**Pipeline.** `scripts/og_carried_b_chain.sh`, control `scripts/og_control_chain.sh`:
- Frameskip-5 cache `data/cache/ogbar_v4_k5_sd3_64px.zarr` (`scripts/build_ogbar_k5_cache.py`): about 200 steps per
  episode, 25-d actions, reward = `success` (1.4 % of steps).
- SMT `ogv4k5_smt_reward_unif0p1_s0`: 20k steps on episodes 0–4,499.
- Bottleneck + min-I ramp: `scripts/com_bottleneck_og.py`. DMT: `scripts/com_post_updater_og.py`.
- World model `ogv4_sd3fm_pbinfomog_s0`: the P_ctx recipe, 200k × 128, carried $b$ expanded to raw frames.
- Recall eval: `scripts/ogbar_recall_eval.py`, now able to feed a frozen memory.

**Recall eval.** Mean |error| in degrees of the imagined tilt over a probe's last 10 hold frames, on held-out episodes
4,500–4,999:

| WM | later probes (660) | first probes (478) | control, tilt in view (660) |
|---|---|---|---|
| P_ctx `ogv4_sd3fm_h8f16_s0` | 24.8 | 26.2 | 1.2 |
| P_key-frames (best so far) | 15.4 | 22.1 | 1.2 |
| carried min-I $b$ | 24.8 | 24.9 | 1.1 |

**Why: the SMT memory $z$ is empty, so there was nothing to compress or carry.**
- SMT validation: memory gain (decoder loss with another anchor's $z$ minus with the right $z$) is −5e-6, and the
  teacher step change is 0.0008. The decoder ignores $z$, and $z$ hardly changes.
- CoM offset $c$ read from $z$ on held-out episodes, 5-fold by episode: R² −0.35 (ridge) and −0.80 (15-NN), before
  and after probes alike. The same read-out from the bottleneck $b^*$ and from the carried $b$: R² −0.09 to −0.21.
- The ramp tripped at its first stage, with $b$ holding about 0.36 nats (control 0.38).

**Likely reason.**
- The decoder is shown the future frames causally. Once a lift starts tilting, the tilt is in the frames it reads, so
  only the first few frames of each tilt need the memory: a tiny share of the frame loss.
- The task reward (bar seated) is rare and mostly predictable from the visible grip.
- In the shell game, the reward at reveal frames carried the hidden state. Here no dense signal does.
- This matches the earlier OGBar-SMT result (memory gain ≈ 0).

**Next option (not run):** weight the decoder loss on the frames right after a lift starts, found from the actions
(gripper closed, then up). These are the analogue of the shell game's reveal frames, where only the memory can predict
which way the bar will tilt.

## 5. What made it work

| | minimal (only the current ball)? | carried frame by frame? | unseen lifts |
|---|---|---|---|
| $z$ | no | no (a teacher reads frames $0..t$ at once) | 0.38 |
| $b^* = \mu(h(z))$ | mostly | no | 0.38 |
| **carried $b$** | yes | **yes** | **0.64** |

The KL made the memory minimal, but generalisation only appeared once the small state had to be **carried**. A
teacher that reads the whole prefix can work out "where the ball is now" by recognising a seen sequence, even if its
output is tiny. An updater that keeps only $b$ has to apply a swap rule at every step. This matches ALL3, where
labelling the carried posterior at every still frame generalised to longer orders.

## 6. Why not KL on $z$ directly?

KL on $z$ would make the teacher minimal (probably cleaner blobs on seen orders). It would not by itself fix unseen
orders, because the teacher still reads the whole history. Two things are missing from the SMT today:

1. **Its posterior is not carried.** $f_\text{post}$ is trained one step from the teacher,
   $f_\text{post}(z^{\text{teacher}}_{t-1}, x_t, a_{t-1}) \approx z_t$, and the posterior fine-tune reads it the same
   way. It is never unrolled on its own outputs.
2. **Its state is large.** A 512-d carried state could still store the history and memorise; a small or KL-penalised
   one cannot.

Risks of KL on $z$:
- It works against uniformity. KL pulls $z$ toward the origin and uniformity spreads it over the sphere, and uniformity
  is what stopped memory collapse before. Collapse would then be prevented only by the decoder needing the
  information, plus a KL warm-up or a free-bits floor.
- It is sharp in β: β = 0.001 kept log 3 nats and 0.003 kept almost nothing.

**Proposed 2 × 2 (not run).** The world model always reads the posterior's state.

| | posterior one step from the teacher (today) | **posterior carried, unrolled from frame 0** |
|---|---|---|
| no KL | current P_z→future + reward | carried 512-d posterior: is carrying alone enough? |
| **KL on $z$** | minimal teacher only | **the full method in one model** (expected to match $b$) |

## 7. Caveats

- One seed of every stage. β = 0.001 was picked because it was the only value that kept any information, not on test
  scores.
- $b$ is not three clean blobs yet: cups 1 and 2 overlap in the target, and the carried $b$ is less sharp than the
  target.
- $b$ is distilled from $z$ on seen data, in three separate stages. The 2 × 2 above is the end-to-end version.
- Seen real lifts drop 0.92 → 0.81 (paired p = 8e-9): the carried $b$ is still less sharp than its target. Longer
  updater training and a cleaner target are the obvious fixes.

## 8. Files

| What | Where |
|---|---|
| Stage 1 v2 (frozen SMT decoder) | `scripts/ball_bottleneck_smtdec_sg.py`, `scripts/ball_bottleneck_smtdec_sweep.sh` → `outputs/ball_bottleneck/smtdec_b8_beta*/` |
| Stage 1 v1 (own GRU decoder) + figures | `scripts/ball_bottleneck_sg.py` (`--plot`) → `outputs/ball_bottleneck/b8_beta*/`, `figures/ball_bottleneck/` |
| Stage 2 updater | `scripts/ball_post_updater_sg.py` (`train`, `cache`) → `outputs/ball_post/bpost_b8_s0/` (`updater.pt`, `metrics.json`) |
| Stage 3 chain | `scripts/bpost_sg04s_chain.sh` → `logdir/sd3fm/sg04s_sd3fm_pbpost_s0/` (`eval_shellgame/`) |
| Cached memory | `smt_z/bpost_b8_s0` in `data/cache/shellgame_{train04s,eval_v2,eval_wait04,eval}_sd3_64px.zarr` and the lift stores |
| What organises $z$ | `scripts/z_factors_knn_sg.py` |

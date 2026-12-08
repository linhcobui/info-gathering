# RMBench observe_and_pickup: minimal carried memory on DINO features → policy (2026-12-05, reviewed; not launched)

Status: method only, nothing trained. Builds on [KL_ANNEAL_METHOD.md](KL_ANNEAL_METHOD.md) (KL anneal → DMT
updater, shell game) and [GCBC_MEMORY_PLAN.md](GCBC_MEMORY_PLAN.md) (frozen carried memory → flow-matching policy,
OGBar). Setup of the benchmark: `submodules/rmbench`, pixi env `rmbench`, `scripts/setup_rmbench.sh`.

**Idea in one sentence.** Train a memory $m$ on the 50 expert demos so that it predicts the next DINO frames and the
next expert actions, squeeze it with the KL anneal until it holds only what those predictions need (which object was on
the shelf), carry it frame by frame with a small updater trained by DMT, freeze that updater, and train a flow-matching
policy that reads the carried memory.

## 1. The task and the data

| | |
|---|---|
| Scene | Aloha-AgileX dual arm. Five objects on the table, drawn from toy car, mouse, stapler, bell, playing cards (each class has several mesh instances). One of the five is the **target**; an identical copy (same class, same mesh) stands on a shelf at the back. |
| Hide | A wall drops in front of the shelf. After that the target copy is never visible again. |
| Act | Pick the matching object from the table and lift it (success: target z > 0.8 m). Left arm if the target is at x < 0, right arm otherwise. |
| Distractors | Each distractor is of the target's class with probability 0.2 (a different mesh instance), so sometimes class alone is not enough and the exact mesh matters. |
| Demos | 50 expert episodes (`data/demo_clean/observe_and_pickup/aloha_agilex/`), 147–154 frames at 15 Hz. Frames 0–43: shelf visible, robot still. Frame 44: wall appears. Frames 44–68: wall, robot still. Frame 69 on: reach, grasp, lift. |
| Cameras | head, third-view, left wrist, right wrist; 240 × 320 RGB. Only the head camera sees both shelf and table. |
| Action | 14 numbers per frame: per arm 6 joint targets + 1 gripper (RMBench `qpos` action type). |
| Eval | RMBench protocol: 100 trials, seeds from 100000, step limit 250 actions. Published bar: Mem-0 (2.7 B, Qwen3-VL + DiT) **3 %** on this task. |

**The test-time catch (measured 2026-12-05 with `scripts/rmbench_labels.py`).** At eval the wall is added after 20 simulator
substeps and every policy action runs 50 substeps, so **the policy sees the shelf in exactly one observation (the
first)**; from the second observation on, the wall is up. In the demos the shelf is visible for 44 frames. A memory
trained only on demos never sees that case. It is handled by the heads predicting to the **end of the episode** (§3):
then the memory at frame 0, which has seen one shelf frame, must already name the target, so one look is a training case
in every episode and no change to the demos is needed. Checked, not assumed: the probes (§6) also score the carried
memory on demos shortened to one shelf frame (frames 1–43 removed; the robot is still then, so this is an episode the
simulator could produce). Also from the eval code: the episode fails if either
arm moves > 3 cm during those first 20 substeps, so the first action must be "hold still" (the demos' idle start teaches
it).

Labels for probes only (never in training): replaying each demo's seed in the simulator gives the target's class,
mesh id, table index and position (`seed.txt`; `scripts/rmbench_labels.py` → `data/rmbench/observe_and_pickup_labels.json`). Over the 50 demos: target class toy car 13, stapler 11, bell 11, playing cards 8, mouse 7; target on the left
(left arm) in 29; **in 21 of 50 at least one distractor is of the target's class**, so in 42 % of episodes the memory
must hold the mesh, not just the class.

## 2. Symbols

| Symbol | Meaning |
|---|---|
| $x_t$ | the observation at frame $t$, **all streams**: DINO features of all four cameras (head, third-view, left wrist, right wrist; DINOv2 ViT-S/14 = the DINO-WM encoder, each frame resized to 224 × 224, 16 × 16 patch tokens × 384, frozen, cached in fp16) + proprio $q_t$ (14-d joint state, standardised) |
| $a_t$ | the 14-d action at frame $t$, standardised per dimension over the 50 demos |
| $h_t$ | history: $x_0..x_t$ and $a_0..a_{t-1}$ |
| $m_t$ | the memory after frame $t$; Gaussian, $m_t \sim \mathcal N(\mu_t, \sigma_t^2)$, 256 dimensions; the teacher outputs $\mu_t$ and $\log\sigma_t^2$ |
| $b_t$ | the carried memory: the updater's own estimate of $\mu_t$, built frame by frame (§5) |
| $T$ | episode length (147–154); every batch is padded to 154 and masked |

## 3. Stage 1 — the memory teacher and its two future heads (SMT style)

**Frame encoder** $e(x_t)$: per camera, 4 learned queries cross-attend its 256 DINO patches (one attention layer,
256 wide) → 4 tokens; 4 cameras → 16 tokens, + 1 proprio token; one small attention layer fuses these 17 into one
frame token. Patches rather than the CLS token, because the shelf object is ~15 × 15 px of a 320 × 240 frame and the
same-class distractors need mesh-level detail; CLS pooling would likely wash that out.

**Teacher**: a causal transformer (4 layers, width 256) over the **whole episode**
$[e(x_0), a_0, e(x_1), a_1, \dots]$, padded to the longest episode (154 frames) with a padding mask, so padded steps
are never attended to and never scored. One pass gives the memory at every frame: the output at frame $t$ (causal
mask: frames $\le t$ only) goes through two linear heads → $\mu_t$, $\log\sigma_t^2$ (256-d). No window, no
crop: $m_t$ summarises everything from frame 0 to $t$.

**Head 1 — future observations, all streams.** A causal transformer decoder over the tokens
$[\,m_t,\; x_t,\; a_t, a_{t+1}, \dots, a_{T-2}\,]$ (to the end of the episode; $x_t$ enters as its 4 × 64 2 × 2-pooled
patch tokens + the proprio token). The output at the token of $a_{t+k}$ predicts all of $x_{t+k+1}$: the 2 × 2-pooled
DINO patches of all four cameras (4 × 64 × 384, through 256 patch queries that cross-attend the decoder's outputs up to
that token) and the proprio $q_{t+k+1}$. Causal mask: the prediction of $x_{t+k+1}$ sees $m_t$, $x_t$ and the
actions $a_t..a_{t+k}$ only, never a true future observation. Loss: MSE per number (patches standardised per channel
over the demos), cameras and proprio weighted equally per stream. Cost control: the proprio is scored at every
future step; the patch targets at 16 future steps per anchor drawn at random (always including the next one).

**Head 2 — future expert actions (replaces the reward head).** A causal transformer decoder over
$[\,m_t,\; e(x_t),\; e(x_{t+1}), \dots, e(x_{T-1})\,]$ (to the end of the episode). The output at the token of $x_{t+j}$ predicts the 8 actions
$a_{t+j}..a_{t+j+7}$: with only $m_t$ and $x_t$ it predicts $a_{t:t+8}$; with $x_{t+1}$ added it predicts the chunk
one frame later, and so on. Loss: MSE on standardised actions. Expert actions say what the right move is, i.e. carry
the reward information the reward head used to carry.

Decided (user, 2026-12-05): a fixed 8-action chunk that shifts by one with each new frame (not a growing chunk).

**Where the memory is needed, and why the heads run to the episode end.** Both heads predict from frame $t$ to the
end of the episode, so at every $t$ the future contains the reach, the grasp and the lift of the target, and $m_t$ must
name the target at every frame from the first look onwards, including frame 0 (one shelf frame seen) and all the wall
frames. With a short horizon (the first draft had 8 frames) this breaks under compression: for $t \le 60$ the next 8
frames are "nothing moves" whatever the target, so the KL penalty would empty $m_t$ on frames 0–60 (no head needs it
there), the teacher could still read the target at frame 61 by attending back to the shelf frames, but the carried
updater, trained to copy an empty $m_t$ through the wall frames, would have nothing left to recall when the reach
starts. Predicting to the end makes "hold it from the first look to the end" the minimal solution.

**Training R0** (the fully trained, uncompressed memory): deterministic $m_t = \mu_t$, loss = head 1 + head 2 +
uniformity 0.1 on $\mu$ (as the shell-game R0), each step a batch of 16 whole episodes (padded to 154, masked); the teacher
gives $m_t$ for every frame and both heads are applied at every real frame $t$; future targets past the episode end
(and padded steps) are masked out of the loss. AdamW 3e-4, 20k steps.

## 4. Stage 2 — KL anneal (exactly [KL_ANNEAL_METHOD.md](KL_ANNEAL_METHOD.md) steps 2–3)

1. **Calibrate on R0, no labels**: $\sigma_0$ = the largest noise the heads tolerate (both losses rise < 1 %);
   $\beta_0$ = the weight at which $\beta\,\mathrm{KL}$ starts at 1 % of the loss.
2. **Anneal from R0**: Gaussian memory at $\sigma_0$, adapter $\tilde m = m + \tanh(\gamma)A(m)$ in front of the
   frozen heads, uniformity 0.1 → 0 and head lr → 0 over the first 5k steps, then 16 stages × 1,500 steps with
   $\beta_k = \beta_0 2^k$. Loss = head 1 + head 2 + $\beta_k\,\mathrm{KL}(\mathcal N(\mu,\sigma^2)\,\|\,\mathcal N(0,I))$.
3. **Save the teacher at the end of every stage** (16 checkpoints + stage −1), logging KL, active dimensions
   (> 0.01 nats), and the two losses split into "decision frames" vs the rest.

"Decision frames" (label-free, from the expert's own actions): the frames $t$ whose next 8 actions contain the first
arm movement of the episode, i.e. $t \in [t_\text{move} - 8,\ t_\text{move}]$, $t_\text{move}$ = first frame where
any joint target changes. $D_\text{dec}$ = head-2 loss at $j = 0$ on those frames: the analogue of $D_\text{rev}$ on
the shell game.

## 5. Stage 3 — carry it (DMT)

For each saved stage, the target is the teacher's $\mu_t$ (256-d, deterministic centre). The updater:

$$b_t = b_{t-1} + \mathrm{MLP}\big(b_{t-1},\ g(x_{t-2}),\ g(x_{t-1}),\ g(x_t),\ a_{t-1}\big),\qquad
\text{loss} = \textstyle\sum_t \|b_t - \mu_t\|^2$$

$g$ = its own small attention pool over the DINO patches (same design as $e$, trained jointly), $b_{-1}$ learned.
DMT: whole episodes (all ~150 frames) unrolled on the updater's own outputs, gradients through the whole unroll; all
50 episodes per step, 6,000 steps, one-cycle lr 1e-3. This updater is what runs at test time.

**Choosing the stage (rule B, label-free).** Feed the carried $b_t$ to the frozen heads; compute $D_\text{dec}$.
Keep the most compressed stage whose carried $D_\text{dec}$ is no more than halfway from R0's $D_\text{dec}$ to the
memoryless level (the collapsed last stage). Applied once, written down before the policy is trained.

## 6. Probe: does the memory hold the shown object?

Labels from the seed replay. Read-outs, each with **5-fold cross-validation over episodes** (no episode in both fit
and score; 50 episodes is small, so report the fold spread too):

| Label | Classes | Chance |
|---|---|---|
| target class | 5 | ~0.2 (from label counts) |
| target mesh (class + mesh id) | as many as appear | majority rate |
| target table slot (rank of the target's x among the 5) | 5 | 0.2 |
| arm side (x < 0) | 2 | majority rate |

Read from $\mu_t$ of R0, of every anneal stage, and of the carried $b_t$; at frame 43 (last frame the shelf is
seen), frame 60 (hidden, before any movement), and averaged over all hidden frames 44–68; and the same three on the
**$k = 1$ episodes** (one shelf frame, then the wall: what eval looks like). The $k = 1$ row is the one
that matters for the policy. Linear (logistic) and a
1-hidden-layer MLP. Control: the same probe on $x_t$ alone at frame 60 (the wall hides the shelf, so it should be at
chance for class / mesh; slot and side may leak from the table layout, which is why class/mesh is the main readout).

Optional (asks for ~1–2 h of 4090 sim time): collect 100 more expert demos on new seeds with `collect_data.py`, used
**only** to score the probes and the carried memory on unseen layouts, never to train.

## 7. Stage 4 — the policy on the frozen carried memory

**Inputs** at frame $t$: the carried $b_t$ (frozen updater, run online), 2 × 2-pooled DINO patches of all four cameras at $t$
and $t-5$, proprio $q_t$ (14-d joint state).
**Output**: a chunk of 16 actions $a_{t:t+16}$, the first 8 executed, then re-plan.

**Generator**: flow matching (10 Euler steps), transformer over [b token, proprio token, patch tokens (2 frames × 4
cameras × 64), 16 noisy action tokens], width 256, 6 layers. Same recipe that worked on OGBar
GCBC v2: AdamW 3e-4, wd 1e-4, 5 % warm-up + cosine, EMA 0.999, 30k steps × batch 64 frames (32 episodes × 2
times). Diffusion is the same thing with a different noise path; with 50 demos the bigger risk is overfitting either way,
so the EMA, small width and 2-frame visual context matter more than the generator.

Training-time $b_t$ = the frozen updater unrolled over each demo (cached); at test time it is unrolled online on the
policy's own frames.

**Arms** (identical except the memory input; 2 training seeds each):

| Arm | Memory input | Role |
|---|---|---|
| `none` | $b = 0$ | floor: the 2-frame policy guesses |
| `dmt` | carried $b_t$ of the chosen stage | the method |
| `priv` | one-hot target mesh + target $(x, y)$ from the sim | ceiling |

## 8. Evaluation

RMBench `eval_policy.py` with our deploy adapter, `demo_clean`, 100 trials per arm and seed, seeds 100000+ (the same
100 scenes for every arm: paired). Report success rate, and from the sim at the end of each trial, which object was
lifted: **correct / wrong object / none**. "Wrong object" vs "none" separates memory failures from grasp failures.
Paired differences with bootstrap 95 % intervals. Sim on the 4090 (rendering fails on the 3060 Ti); policy and
updater can sit on the 3060 Ti.

## 9. Cost (estimates)

DINO cache (4 cameras × 7,450 frames) ~5 min, ~5.9 GB. R0 ~20 min, anneal ~40 min, DMT ~3 min × 17 stages, probes
minutes. Policy ~1 h per arm-seed. Sim eval: a trial is ≤ 250 actions; budget ~1–2 min per trial → ~2–3 h per 100
trials per arm-seed, the bottleneck (6 arm-seeds ≈ 15 h on one GPU).

## 10. Decisions (user, 2026-12-05)

1. Action head: 8-action chunk, shifted by one per frame. Both heads run to the episode end (padded to 154, masked).
2. Patch pooling: yes, 4 attention-pool tokens per frame for the teacher and updater; 2 × 2-pooled patches for the
   policy.
3. Policy arms: `none`, `dmt`, `priv` (no `r0`).
4. Data: only the 50 expert demos, for everything (no extra probe-only demos; probes use 5-fold CV over the 50).

## 11. Implementation and runs (2026-12-05)

| Step | File | Notes |
|---|---|---|
| DINO cache | `scripts/cache_dino_rmbench.py` → `data/rmbench/op_dino/` | 7,468 frames × 4 cameras × 256 × 384 fp16 (5.5 GB) + action / qpos / episode_ends. In this data **$a_t = q_{t+1}$ exactly** (the action is the next joint state), so head 1's proprio target is copyable from its action inputs; harmless, kept. |
| Model | `src/rmbench_mem/model.py` | FrameEnc, Teacher, ObsHead, ActHead, MemoryModel (Gaussian + adapter options), Updater |
| R0, calib, anneal | `scripts/rmb_mem.py` | Batch = **4 whole episodes × 8 anchors** (32 anchors), not 16 × 4: the 4090 is shared and only ~5 GB is free, so patches live in pinned CPU memory and the frame encoder is checkpointed. ~0.39 s/step. Validation: every 4th frame + decision frames of all 50 episodes, fixed patch steps. |
| DMT + rule B | `scripts/rmb_dmt.py` | Updater frame code from the **2 × 2-pooled** patches (64 per camera; memory/speed), 6,000 steps × 16 episodes, ~30 min per stage on the 3060 Ti |
| Probes | `scripts/rmb_probe.py` | 5-fold CV logistic regression; full demos and one-shelf-frame demos |
| Chain | `scripts/rmb_chain.sh` → `outputs/rmb_mem/chain.log` | R0 → calib → anneal (cuda:0) → DMT per stage (cuda:1 as stages appear, cuda:0 after the anneal) → select → probes |

Control already measured (`outputs/rmb_mem/init_ctrl`, a teacher after 2 training steps, i.e. ~random weights, with a
30-step updater): its $\mu$ at frame 43 (shelf still visible) reads the target class at 0.86 (chance 0.26) — random
features of a frame that shows the object identify it. So the meaningful rows are the **hidden** frames, where that
control drops to 0.46–0.60 (full demos) and 0.34–0.36 (one shelf frame); the trained memory must beat those.

## 12. v1 result and the v2 change (2026-12-05, user)

**v1 (DINO-fed heads, width 256, depth 4; archived in `outputs/rmb_mem/_v1_dino_dec/`): the heads never used the
memory.** Over the KL anneal the memory's information fell 423 → 0 nats (0 active dimensions from stage 03) while every
loss stayed flat (future obs 0.1564, future actions 0.00022, D_dec 0.00044). With 50 demos the current frame
fingerprints the episode, and large DINO-fed heads memorise "this layout → this target" without $m_t$.

**v2 (user): small networks, poor decoder inputs.**

| | v1 | v2 |
|---|---|---|
| Teacher | width 256, depth 4, $m$ 256-d | width 128, depth 2, $m$ 128-d (input unchanged: DINO of 4 cameras + proprio) |
| Heads | width 256, depth 4 | width 64, depth 2 |
| Head frame input | DINO patches of 4 cameras + proprio | **head camera only, SD3-VAE latent at 64 px (16 × 8 × 8), 2 × 2 average-pooled → 256 numbers, standardised, one token; no proprio** (`scripts/cache_sd3_rmbench.py` → `head_sd3_64.npy`) |
| Head 1 target | DINO of 4 cameras + proprio | DINO of 4 cameras (the proprio target was a copy of the action inputs; dropped) |
| Head 2 target | absolute 8-action chunks | unchanged |
| Validation | — | + the same losses with each episode's memory swapped for another episode's (`D_shuf`, `D_dec_shuf`): the memory gain, visible during R0 |

~0.15 s/step; R0 20k steps ≈ 50 min, then the same chain (calib → anneal → DMT → rule B → probes).

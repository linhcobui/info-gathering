# Memory ablations for the SD3 flow-matching world model

**Status (2026-12-08): plan of 2026-11-12, then run section by section.** Each section carries its own run status and results ($P_\text{txt}$ §3b, OGBar v4 §9, recurrent student §10, $P_{z\to\text{future}}$ §11, $P_\text{states}$ §12, run on the shell game 2026-11-19/21). The header status of 2026-11-12 was: $P_\text{ctx}$ done, $P_{\text{ctx}=h_t}$ training, the rest not built. Source of the plan: the
Notion page [Experiments](https://app.notion.com/p/Experiments-41585424e8b28050bf32dc9811b86ce4) (read-only for us;
read 2026-11-12, last edited there 21:44) and its sub-page
[Hyper-parameters for SD3-VAE-FlowMatching Base](https://app.notion.com/p/41585424e8b28088a581fd41c8d87643). Where
this file and Notion disagree, Notion is the plan and the repo configs are the truth about runs (see §7).
Model details: [SD3FM_WM.md](SD3FM_WM.md). Event-log pipeline: [EVENT_MEMORY.md](EVENT_MEMORY.md).
This supersedes the shell-game plan in [MEMORY_ABLATIONS.md](MEMORY_ABLATIONS.md) (2026-11-07) for this line of
work.

## 1. Question

All the world models below share the same frozen SD3-VAE latents and the same predictor. They differ **only in their
memory** $\hat z$: what the predictor gets about the past beyond its recent frames. In the Notion notation the WM is

$$\hat x_\text{tgt} \sim P_?(\,\cdot \mid x_\text{ctx}, a_\text{ctx}, a_\text{tgt}, \hat z)$$

with $x_\text{ctx}$ the 8 most recent SD3 latent frames, $a_\text{ctx}$ the 8 actions before them, $x_\text{tgt}$ the
16 frames to predict (0.8 s at 20 Hz), $a_\text{tgt}$ their actions, and $\hat z$ the memory, which is the only thing
the ablation changes. Which memory lets the WM reproduce the drawer contents when the drawer reopens, after they have
been hidden for $\xi$ frames?

## 2. Environment: drawercube v3red first

`data/drawercube_v3red_train.zarr` (SD3 cache `data/cache/drawercube_v3red_train_sd3_64px.zarr`). It is identical to
v3 except that every cube is red, and it is paired episode for episode with v3 ([DRAWERCUBE_DATA.md](DRAWERCUBE_DATA.md) §0b).
The hidden variable is which of the 4 drawer slots hold a cube. Train episodes 0–4,499, held out 4,500–4,999.
Once v3red works, move to v3 (four colours).

**Correlation horizon.** Notion takes $\xi = t_\text{recall} - t_\text{cue}$ from MIKASA-Robo / Cherepanov et al. and,
because several events can set the hidden state, splits it into
$\xi_\text{max} = t_\text{recall} - t_\text{cue}^\text{first}$ and $\xi_\text{min} = t_\text{recall} - t_\text{cue}^\text{last}$.
On drawercube:

| | Drawercube event | Held-out v3red (500 eps), frames at 20 Hz |
|---|---|---|
| $t_\text{cue}^\text{first}$ | first `load cube` event in `episodes.jsonl` (the step that primitive ends, cube in its slot); for the 102 episodes with nothing loaded ($m = 0$), $t_\text{close}$ | |
| $t_\text{cue}^\text{last}$ | $t_\text{close}$: first frame after `loaded` with `drawer_slide` ≥ 0.115 (drawer shut) | |
| $t_\text{recall}$ | $t_\text{open}$: first frame after `hidden_end` with `drawer_slide` < 0.115 | |
| $\xi_\text{min} = t_\text{open} - t_\text{close}$ | how long the contents are hidden | median **314** (5–95 %: 213–404) |
| $\xi_\text{max} = t_\text{open} - t_\text{cue}^\text{first}$ | from the first cube going in | median **472** (5–95 %: 260–678) |

Both are far beyond the 8-frame window. The $\xi$ used so far in the recall eval is $\xi_\text{min}$.

## 3. Variants (Notion's taxonomy)

| Model | Memory $\hat z_t$ (Notion) | How it enters the WM | Status |
|---|---|---|---|
| $P_\text{ctx}$ | $\varnothing$: no history beyond the 8-frame window | — | **done**: `dcv3red_sd3fm_h8f16_s0` |
| $P_{\text{ctx}=h_t}$ | $h_t$: the full history, i.e. a longer context of every real frame before the target chunk | temporal attention (block-masked whole episode, `FullContextWM`) | **training**: `dcv3red_sd3fm_full_c32_s0` (3060 Ti, launched 2026-11-12) |
| $P_\text{txt}$ | $[v_1, \ldots, v_{N_t}]$, $v_i \in V$ (words from a vocabulary $V$; the event log). Ref.: UniMem (Osterberg et al. 2026) | the **bidirectional encoder** of §3a → output token $\hat z_t \in \mathbb R^{512}$ → **AdaLN** | **done 2026-11-13** (§3b): `dcv3red_sd3fm_ptxt_s0`, drawer 0.42 / count 0.55 (§5) |
| $P_\text{key-frames}$ | $[x_1, \ldots, x_{N_t}]$: $N_t$ selected past latent frames. Ref.: EventVLA (Yang et al. 2026), MemER (Sridhar et al. 2025) | the **bidirectional encoder** of §3a → output token $\hat z_t \in \mathbb R^{512}$ → **AdaLN** | **done 2026-11-13** (§3b): `dcv3red_sd3fm_pkeyframes_s0`, exact contents 0.76 / count 0.77 (§5) |
| $P_\text{states}$ | $\hat z_t \in \mathbb R^{\lvert\mathcal S\rvert}$ with $b_t = \operatorname{softmax}(\hat z_t)$ and $b_t(s) = P(s_t = s \mid h_t)$: a belief over hidden states $\mathcal S$. Ref.: POMDP (Kaelbling et al. 1998). Kept at 512-d like the others: entries $1..\lvert\mathcal S\rvert$ are the state logits (softmax over those only), the rest unused (set to 0); assumes $\lvert\mathcal S\rvert \le 512$ | $\hat z_t \in \mathbb R^{512}$ → **AdaLN** (no encoder) | planned (§12): Qwen-discovered states, Qwen-written belief, student; not run |

Notion also lists **DreamerV3** as an "odd child" outside the SD3 family: the recurrent architecture is liked, but
full BPTT is hard and truncated BPTT caps how large $\xi_\text{max}$ and $\xi_\text{min}$ can be. Not part of this round.

Every variant except $P_{\text{ctx}=h_t}$ gives the WM a **fixed-size** $\hat z_t \in \mathbb R^{d_m}$ through
`MemoryAdaLNWM` (`src/world_model/models/sd3fm/adaln_memory.py`):

- $c = \mathrm{MLP}(\hat z_t)$. In each block, a zero-initialised linear map of $\mathrm{SiLU}(c)$ gives a shift
  $b$, a scale $g$ and a gate $a$ for each of the three sub-layers (spatial attention, temporal attention, MLP).
- Each sub-layer becomes $x \leftarrow x + (1+a)\, f\big(\mathrm{RMSNorm}(x)(1+g)+b\big)$.
- Action and noise level stay additive at the input, as in $P_\text{ctx}$.
- $d_m = 512$ for every AdaLN variant (the encoder's output size, §3a).
- At initialisation the model equals $P_\text{ctx}$ exactly, so it can warm-start.

## 3a. Compression module: one bidirectional encoder for $P_\text{txt}$ and $P_\text{key-frames}$

Architecture plan (user, 2026-11-12). Where the event log comes from (privileged script, Qwen, student) is decided
separately; the encoder does not depend on it. $P_\text{txt}$ and $P_\text{key-frames}$ use the **same** encoder; they
differ only in what one input token holds.

**Input: the ordered event log as of the window.** For a training window whose last context frame is $t$, the
memory is every event written at or before $t$, in write order: $e_1, \ldots, e_{N_t}$. No event inside the 16 target
frames is used (no leak), so one $\hat z_t$ serves the whole window and is broadcast to all 24 frames.

**One token per event.**

- *Event vector.* Each event is **one one-hot vector over the schema's event classes**, one class per (type,
  argument values) combination allowed by the frozen schema; the same classes the student writer predicts
  ([EVENT_MEMORY.md](EVENT_MEMORY.md) §7). For the Qwen v3red schema (`outputs/event_memory/g1_v3red/schema.json`)
  that is $|V| = 16$: MoveArm × 3 targets, PickUpCube × 2 sources, PlaceCube × 3 destinations, HoldObject × 2 objects,
  and one each for OpenDrawer, CloseDrawer, PushCube, StackCube, TouchCube, GraspCube. A linear map
  $W_e \in \mathbb R^{512 \times |V|}$ turns it into $u_i \in \mathbb R^{512}$ (= one learned embedding per class).
  Qwen events outside these 16 (an argument value or argument the schema does not allow for that type, 14 of
  ≈ 5,300 events in the 250 annotated v3red episodes) are dropped, as the student scoring already counts them
  "uncodable". A different environment or colour set has its own schema, so its own $|V|$.
- *$P_\text{txt}$:* token $i$ = $u_i$.
- *$P_\text{key-frames}$:* token $i$ = $u_i + \mathrm{FrameEnc}(x_{\tau_i})$, where $x_{\tau_i}$ is the SD3 latent
  (16 × 8 × 8) of the frame at which event $i$ was written, $\tau_i \le t$. So the key frames are chosen by the
  event log: one frame per event, same sequence length as $P_\text{txt}$.
- *FrameEnc*, a small CNN, deliberately much coarser than the WM's own 16 patch tokens per frame: Conv 3×3 stride 2
  (16 → 64 channels, 8×8 → 4×4), SiLU, Conv 3×3 stride 2 (64 → 128, 4×4 → 2×2), SiLU, flatten (512), Linear
  512 → 512. Flattening keeps *where* things are, which matters for drawer slots. About 0.35 M parameters.
  Fallback if it underfits or is not needed: a single Linear 1,024 → 512 on the flattened latent.

**Positions: RoPE on the order of the events, not on time.** Event $i$ gets position $i - 1$ (0, 1, 2, …) in its
attention queries and keys. When an event happened, or how far apart two events are, is not given to the encoder.

**Sequence length.** Logs are padded to $N_\text{max}$ and masked. $N_\text{max}$ = the longest log in the chosen
event source, over train and eval, the **same** for both models (TBD; the Qwen v3red logs so far reach 39 events).

**Encoder.**

| | Value |
|---|---|
| Output token | one learned vector $q \in \mathbb R^{512}$, prepended to the events; it is not rotated (= RoPE position 0) |
| Blocks | 2 transformer blocks, pre-norm (RMSNorm), **no causal mask**; padded events masked out of the keys |
| Width / heads | 512 / 4 (head dim 128); QK-RMSNorm before RoPE, as in $P_{\text{ctx}=h_t}$ |
| MLP | ratio 2 (hidden 1,024), GELU |
| Dropout | 0.1 on attention weights and on each residual branch (attention output, MLP output); off at eval |
| Output | final RMSNorm; the output token's 512-d vector is $\hat z_t$, fed to `MemoryAdaLNWM` with `memory_dim` = 512 |
| Empty log | only the output token is present, so $\hat z_t$ is a learned constant ("nothing written yet") |
| Parameters | ≈ 4.2 M (2 × [attention 1.05 M + MLP 1.05 M]) + $W_e$ (512 × 16 ≈ 8 k) + FrameEnc 0.35 M ($P_\text{key-frames}$ only). The AdaLN path adds ≈ 2.6 M to the 5.5 M WM, so ≈ 12–13 M in total |

**Training.** Co-trained with the WM, from scratch, one AdamW over WM + AdaLN + encoder (same settings as §4), on the
flow loss only: gradients reach the encoder through the AdaLN modulation. The event lists are premade (computed
before training and stored per episode); the training loader picks, for each window, the events written by its last
context frame and, for $P_\text{key-frames}$, gathers their SD3 latents from the cache.

**Training mode (decided, user 2026-11-12): from scratch.** The WM, the encoder and the AdaLN layers are trained
together from random initialisation, with temporal RoPE on.

*Later, possibly:* **fine-tuning**, where the WM starts from a trained checkpoint and only the encoder and AdaLN layers
are new. Not now. If it is revived, the base checkpoint must use the same position code as the variant (RoPE); the
existing $P_\text{ctx}$ run has none (§7).

## 3b. $P_\text{txt}$ as run (2026-11-12, user go)

- **Event source (decided):** the distilled student $f_v$ ([EVENT_MEMORY.md](EVENT_MEMORY.md) §7), trained on Qwen's
  logs of episodes 0–499 (vocabulary from 50 discovery episodes), then run on **all 5,000** episodes, 0–499 included
  (user: student labels everywhere, so train and eval logs come from the same writer). Used: the raised-cosine student
  `cos_500_100k` (100k steps) with the write rule **min run 2 + gap 40 frames + UniMem** (user go 2026-11-12; a class
  is written only after winning the argmax 2 frames in a row, and not again within 2 s of its last win; fixes argmax
  flicker, EVENT_MEMORY.md §7). Chosen by F1 against Qwen on the 48 Qwen-labelled episodes outside 0–499 (no truth,
  no test episodes). 26.5 events per episode on average, $N_\text{max}$ = 54. Lists:
  `outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.{npz,json}`.
- **First attempt, stopped:** `dcv3red_sd3fm_ptxt_boxraw_stopped` used the 3-frame-box student's raw log (no merge,
  34 events per episode, held-out contents 0.54); stopped at ~76k steps when the merge rule was adopted. Kept as an
  interim data point (recall eval on its latest.pt).
- **Write frame → window:** an event fired at frame $\tau$ (the frame where its class wins the argmax; the student sees
  frames $\tau-7..\tau$ and actions $a_{\tau-7..\tau}$) belongs to every window whose last context frame is $\ge \tau$.
  $a_\tau$ is also the WM's first incoming target action, so the log carries nothing the WM is not already given.
- **Code:** `src/world_model/models/sd3fm/event_encoder.py` (`EventLogEncoder`, `EventLogAdaLNWM`, `EventLogs`),
  tests `tests/test_sd3fm_event_encoder.py`; trainer `scripts/train_sd3fm.py --events <npz>`. 12.3 M parameters in
  total. $N_\text{max}$ = longest student log over all 5,000 episodes. Recall eval: `scripts/drawercube_recall_eval.py
  --tag v3red --run logdir/sd3fm/<run>` (log as of the last context frame, frozen while imagining).
- **Run:** `dcv3red_sd3fm_ptxt_s0` (launched 2026-11-12 23:35, script `scripts/ptxt_launch_cos_k2g40.sh`), 200k steps × 128 windows (2,048 target frames per step, as $P_\text{ctx}$), RoPE,
  held-out 4,500–4,999, 4090 under an 8 GB cap. Chain `scripts/ptxt_overnight.sh` (log `logs/ptxt_overnight.log`).
- **Later (user):** train the whole thing end to end (student + encoder + WM).

**$P_\text{key-frames}$ as run (user go 2026-11-13).** Identical to $P_\text{txt}$ above (same event lists, encoder,
AdaLN, WM, 200k × 128, RoPE, 8 GB cap) except token $i = u_i + \mathrm{FrameEnc}(x_{\tau_i})$ with $x_{\tau_i}$ the SD3
latent of the frame at which event $i$ was written, **strictly the firing frame** (user), and FrameEnc the small CNN of
§3a (user). Padded events get a zero latent and stay masked. `train_sd3fm.py --events <npz> --key-frames`;
`EventLogs.attach_latents` gathers the latents (asserts each key frame ≤ last context frame); the recall eval reads them
from the cache. 12.62 M parameters (+0.35 M FrameEnc). Run `dcv3red_sd3fm_pkeyframes_s0`, launched 2026-11-13 08:47 on
the 4090 (2,200 windows/s, ≈ 3.2 h, 5.4 GB), chain `scripts/pkeyframes_launch.sh` (recall eval + control after).
Expectation: the frame at a PlaceCube→drawer event can show *which slot*, so exact drawer contents is where it can beat
$P_\text{txt}$. **Result (done 12:25):** exact contents 0.76 (P_txt 0.42, P_ctx=h_t 0.86, reader ceiling 0.86), count 0.77,
per slot 0.93, unreadable 4 %; control 0.85. Validation flow loss 0.00154, rollout 0.0035. Figure
`figures/drawercube_recall/recall_v3red_main.png` (`scripts/plot_recall_main_v3red.py`).

## 4. Held fixed for every variant

| | Value |
|---|---|
| Latents | frozen SD3 VAE, 64 px, 16 × 8 × 8 |
| Predictor | `WorldModel` (5.5 M params, width 256, 4 blocks), 8-frame window + 16 target frames, x-pred, diffusion forcing |
| Optimiser | AdamW 1e-4, 500 warm-up then constant, EMA 0.9999, bf16 |
| Budget | **compute cap** (user, 2026-11-12): < 24 h wall-clock and < 8 GB peak VRAM, i.e. fits and finishes on the RTX 3060 Ti (8 GB). **Every run does 200k optimiser steps.** Batch size / target frames per step is the knob: if a variant would exceed 24 h or 8 GB, lower its batch until 200k steps fit, rather than cutting steps. Report steps, target frames per step, wall-clock and peak VRAM next to every result |
| Memory size | $\hat z_t \in \mathbb R^{512}$ for every AdaLN variant ($P_\text{txt}$, $P_\text{key-frames}$, $P_\text{states}$); `memory_dim` = 512 |
| Memory of a target chunk | built only from frames before the chunk starts (no leak) |
| Score | §5 |

## 5. Evaluation

Notion names two axes. (1) **Long context / temporal recall**: performance as a function of $\xi_\text{max}$ and
$\xi_\text{min}$. (2) **Generalisation**: unseen trajectories built from states and transitions seen in training (for
the shell game: more swaps, unseen swap orders). Only axis 1 is defined on drawercube so far. Notion's example
performance measures: F1 / accuracy on discrete states (here the slot reader), distance in SD3 latent space, VLM-based
scoring, downstream policy reward.

- **Recall vs $\xi$** (bin by both $\xi_\text{min}$ and $\xi_\text{max}$; the eval CSV currently has only $\xi_\text{min}$) (`scripts/drawercube_recall_eval.py`, `scripts/plot_drawercube_recall.py`):
  1. Context = the 8 real frames ending at $t_\text{open}-1$, plus the variant's memory.
  2. Imagine up to `first_open` with the real actions, 4 noise draws.
  3. The slot reader (`src/drawercube/slot_reader.py`, with an UNREADABLE class that counts as wrong) reads the drawer.
  4. Report whole-drawer and per-slot accuracy, binned by $\xi$.
- **Reference levels.** These must condition on the cubes visible outside the drawer:
  - ceiling: the reader on the real VAE frame;
  - always empty;
  - prior draw;
  - best memoryless guess;
  - positive control: context ends 16 frames before `first_open`, contents in view.
- Trainer validation (flow loss, rollout MSE vs copy) is reported, but it cannot show memory.

$P_\text{ctx}$ on v3red: **0.27** whole drawer / **0.63** per slot. That's between the prior draw (0.21) and the best
memoryless guess given the cubes outside (0.36), so it uses the "empty table means full drawer" cue, not memory.
Positive control 0.88 / 0.97; ceiling 0.86 / 0.96. Flat in $\xi$.

**Cube count is the fair score for $P_\text{txt}$ on v3red** (2026-11-12). All cubes are red and the vocabulary has no
slot positions, so a log can tell *how many* cubes are in the drawer, not *which* slots (slots fill in random order;
given 1–3 cubes the most common pattern covers only 19–35 % of episodes). `scripts/drawercube_recall_summary.py` adds
count accuracy (a draw with an UNREADABLE slot counts as wrong) and the count implied by the log itself at the end of
the context ((# PlaceCube→drawer) − (# PickUpCube←drawer)). Held-out, 500 episodes, 4 draws:

| | Whole drawer | Per slot | UNREADABLE reads | Count | Count when true count = 0 / 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| $P_\text{ctx}$ | 0.27 | 0.63 | 0.04 | 0.30 | 0.63 / 0.05 / 0.05 / 0.07 / 0.70 |
| $P_\text{txt}$ box raw log, 76k steps (stopped) | 0.24 | 0.68 | 0.14 | 0.32 | 0.99 / 0.24 / 0.24 / 0.07 / 0.06 |
| **$P_\text{txt}$ `dcv3red_sd3fm_ptxt_s0`** (cos student, k 2 + gap 40, 200k) | **0.42** | **0.74** | 0.07 | **0.55** | 0.98 / 0.20 / 0.38 / 0.24 / 0.94 |
| **$P_\text{key-frames}$ `dcv3red_sd3fm_pkeyframes_s0`** (same log + FrameEnc of the firing frame, 200k) | **0.76** | **0.93** | 0.04 | **0.77** | 1.00 / 0.53 / 0.62 / 0.71 / 1.00 |
| Best memoryless guess given the cubes outside | 0.36 | | | 0.43 | |
| Positive control, $P_\text{ctx}$ / $P_\text{txt}$ (contents in view) | 0.88 / 0.83 | 0.97 / 0.96 | 0.03 / 0.04 | 0.88 / 0.83 | |
| Ceiling: reader on the real frame | 0.86 | | | 0.86 | |
| Count implied by the k 2 + gap 40 log itself | | | | 0.82 | |
| Count implied by the box raw log itself | | | | 0.67 | |

The 76k $P_\text{txt}$ model does use its memory ($P_\text{ctx}$ guesses 0 or 4; $P_\text{txt}$ is right on every empty
drawer and its counts follow the truth for 1–2 cubes), but with 3–4 cubes its imagined reveal is a smear the reader
calls UNREADABLE (most draws).

**Final $P_\text{txt}$ (2026-11-13).** Whole drawer 0.42 vs 0.27 for $P_\text{ctx}$ and 0.36 for the best memoryless
guess; count 0.55 vs 0.30 / 0.43. Flat in $\xi$ (count 0.53 / 0.55 / 0.55 over $\xi$ terciles), as expected for a
log-based memory. Gap to the log's own 0.82: of the imagined draws, UNREADABLE smears are 31 % / 37 % / 38 % when the
drawer holds 1 / 2 / 3 cubes (2 % for 0, 4 % for 4), and 3 cubes are often imagined as 4 (136 of 400 draws). Validation
flow loss 0.0016 vs 0.0019 for $P_\text{ctx}$, rollout MSE 0.0038 vs 0.0047 (copy 0.068).

**Entropy of imagined contents** (Notion, on four-colour v3 $P_\text{ctx}$; method on the sub-page
[Entropy Estimation method for Flow-Matching Predictions](https://app.notion.com/p/41585424e8b2800caa5ed0934d7b6ca4)).
$Y$ = the multiset of cube colours the slot reader sees in the drawer at opening (70 possible values, max 6.1 bits).
Context = 8 frames ending as the arm grasps the handle, 54 steps before opening; 1,000 rollouts; plug-in entropy in
bits, 95 % bootstrap CI. Result: $H \approx 0.48$ [0.40, 0.55] when no cubes are outside (2,108/4,500 train episodes),
$H \approx 0.06$ [0.02, 0.11] with red + yellow outside (98/4,500). So the flow WM *can* produce several drawer
contents, but its spread collapses and depends on what is on the table. The same measure is worth reporting for each
variant: with memory it should drop to near 0 *and* be right.

## 6. Runs

| Run | Variant | Steps × target frames/step | Wall-clock (GPU) | Peak VRAM | Temporal position | Status |
|---|---|---|---|---|---|---|
| `dcv3red_sd3fm_h8f16_s0` | $P_\text{ctx}$ | 200k × 2,048 | 7.9 h (3060 Ti) | 4.4 GB | absolute frame index (no RoPE) | done 2026-11-11 |
| `dcv3red_sd3fm_ptxt_boxraw_stopped` | $P_\text{txt}$, box student raw log | 76k (stopped) × 2,048 | ≈ 0.9 h to 76k (4090) | 5.4 GB | RoPE | stopped 2026-11-12; recall at 76k below |
| `dcv3red_sd3fm_ptxt_s0` | $P_\text{txt}$, cos student, k 2 + gap 40 | 200k × 2,048 | 2.9 h (4090) | 5.3 GB | RoPE | done 2026-11-13 02:29; recall §5 |
| `dcv3red_sd3fm_full_c32_s0` | $P_{\text{ctx}=h_t}$ | 200k × 512 (32 chunks from 1 episode) | ≈ 10.4 h projected (3060 Ti, 5.4 steps/s) | 7.7 GB | RoPE, QK-norm before RoPE | done 2026-11-13 03:16 |

For scale: the same $P_\text{ctx}$ recipe on four-colour v3 took 2.7 h on the RTX 4090 (`dcv3_sd3fm_h8f16_s0`).
Peak VRAM = `gpu_peak_gb` in `training.jsonl` (PyTorch's peak allocation, not counting the CUDA context).

Later runs ($P_\text{key-frames}$, $P_\text{txt}$+ft, $P_\text{key-frames}$+ft and their * controls, $P_{z\to\text{future}}$+reward) and their recall: the `drawercube` and `sd3fm` skills.

## 7. Differences to settle before comparing

1. **Batch: settled by the compute cap (§4).** $P_{\text{ctx}=h_t}$ trains on 512 target frames per step, $P_\text{ctx}$ on
   2,048. Equal target frames per step is no longer required; both runs are within < 24 h and < 8 GB on the 3060 Ti.
   State the numbers beside every comparison. $P_{\text{ctx}=h_t}$ is close to the 8 GB limit (7.7 GB), so variants that add an
   encoder on top of whole-episode attention will need smaller batches (not fewer steps).
2. **Temporal position: decided (user, 2026-11-12).** Every future run uses `temporal_rope: true`. RoPE encodes
   *relative* frame offsets, which is what a whole-history model needs, and `FullContextWM` refuses to run without it.
   $P_\text{ctx}$ (`dcv3red_sd3fm_h8f16_s0`) was trained without RoPE and is **not** rerun: it is the memoryless floor
   and is expected to fail on recall either way, so the difference is noted but not fixed. For the AdaLN variants the
   choice matters little: their WM only ever attends over its own 24-frame window, and the long-range information
   arrives through $\hat z_t$, a compressed (recurrent-style) summary with no frame positions of its own. It matters
   most for $P_{\text{ctx}=h_t}$. Because new variants train from scratch (§3), they do not inherit $P_\text{ctx}$'s missing
   RoPE. The Notion hyper-parameter page lists `temporal_rope` for `dcv3_sd3fm_h8f16_s0`, but its `config.json` has
   `false`; the config is right.
3. **Encoder size.** $d_m = 512$ and the encoder (§3a) are shared by $P_\text{txt}$ and $P_\text{key-frames}$; they
   differ only by FrameEnc (≈ 0.35 M). $P_\text{states}$' producer is still open (§8).

## 8. Open (not settled in Notion either)

- ~~Event source~~: decided 2026-11-12, the student (§3b), $|V| = 16$.
- How an event's write time maps to its key frame for a VLM-written log (e.g. `available_at` in seconds × 20 Hz).
- ~~$P_\text{states}$: what produces $\hat z_t$~~: planned 2026-11-19, Qwen in the same three stages as $P_\text{txt}$ (§12).
- Axis 2 (generalisation) on drawercube: which combinations are held out of training.
- Later, not now: fine-tuning the AdaLN variants from a trained WM (§3). It would need a RoPE base checkpoint: a new
  RoPE $P_\text{ctx}$ or the $P_{\text{ctx}=h_t}$ weights.

## 9. The same four variants on the CoM bar (OGBar v4), 2026-11-13 (ran 2026-11-14, results below)

Same models, same recipe, same budget as on v3red (§3–§4); only the data, the event vocabulary and the score change.

**Data.** `data/ogbar_v4_train.zarr` (5,000 play episodes, 1,000 frames at 20 Hz, 64 px = box mean of 512 px), mp4s
`data/ogbar_v4_train_512px/`, SD3 cache `data/cache/ogbar_v4_train_sd3_64px.zarr` ([OGBAR.md](OGBAR.md) "v4 store").
Train 0–4,499, held out 4,500–4,999. The hidden variable is the bar's CoM offset $c$ (continuous, ±12.6 cm); the
evidence is how the bar tilts when lifted, the payoff is a later lift or slide-in. Frameskip k = 1, as every SD3 run
(the old OGBar models used k = 5).

| Model | Run | Recipe (identical to v3red unless stated) | Budget |
|---|---|---|---|
| $P_\text{ctx}$ | `ogv4_sd3fm_h8f16_s0` | `train_sd3fm.py`, 8 + 16 frames, 200k × 128 windows, **RoPE on** (v3red's $P_\text{ctx}$ had none) | ≈ 3 h 4090 / ≈ 8 h 3060 Ti, 4.4 GB |
| $P_{\text{ctx}=h_t}$ | `ogv4_sd3fm_full_c32_s0` | `train_sd3fm_full.py`, whole past, 200k × 512 (32 chunks, 1 episode), QK-norm before RoPE | ≈ 10.5 h 3060 Ti, 7.7 GB (episodes are 1,000 frames, v3red median 951) |
| $P_\text{txt}$ | `ogv4_sd3fm_ptxt_s0` | student event log → bidirectional encoder → AdaLN 512, 200k × 128 | ≈ 3 h 4090, 5.3 GB |
| $P_\text{key-frames}$ | `ogv4_sd3fm_pkeyframes_s0` | same log + FrameEnc(latent at the firing frame) | ≈ 3.2 h 4090, 5.4 GB |

**Event log for $P_\text{txt}$ / $P_\text{key-frames}$**, the v3red pipeline unchanged ([EVENT_MEMORY.md](EVENT_MEMORY.md)):
Qwen3.5-9B (vLLM) on the 512 px mp4s at 8 fps with the same generic prompts (no task words) → vocabulary discovery on
30 random training episodes + consolidation → frozen schema (its own $|V|$) → causal annotation of episodes 0–499 in
4 s clips → student $f_v$ distilled on 0–499, run on all 5,000, write rule min run 2 + gap 40 → premade event lists.
Only a dataset entry in `scripts/event_memory_g1.py` is new. This is the test the v3red plan deferred (EVENT_MEMORY.md
§9 step 6): with a continuous hidden variable, words may not carry it (a log can say "lifted, tilted left" but not by how
much), while a key frame of the held bar can show the tilt.

**Score (to build): recall of the tilt.** The v3red slot reader has an OGBar counterpart:

- *Recall event:* every probe hold that is **not** the first probe of its episode (earlier lifts exist); ~1.4 per
  episode, ≈ 700 in the held-out set. Also, second target, every slide-in (seated or not).
- *Context:* the 8 real frames ending just before the lift starts (gripper closed on the bar: the grip point $s$ is
  visible, $c$ is not), plus the variant's memory; imagine through the lift to the end of the 2 s hold with the real
  actions, 4 noise draws.
- *Reader:* a small regressor from a 64 px frame to the bar's tilt, fitted on real VAE-decoded frames against the
  privileged `bar_tilt` (training episodes), with an UNREADABLE rule as for the slot reader. Scores: tilt sign right
  (which end drops), |tilt error| in degrees, level vs tilted (|tilt| < 5°); slide-in: seated vs not.
- *$\xi$:* $t_\text{recall}$ = start of the scored hold; $t_\text{cue}^\text{last}$ / $t_\text{cue}^\text{first}$ =
  end of the latest / first earlier probe hold; $\xi_\text{min}$, $\xi_\text{max}$ as in §2.
- *Reference levels*, conditioned on what is visible: memoryless best guess given $s$ (c uniform), the estimate from
  the earlier probes' tilts (the play policy's estimator, no privileged data), reader ceiling on the real frame,
  positive control (context ends inside the hold, tilt in view).

**Order.** (1) tilt reader + recall script on the store (no training); (2) $P_\text{ctx}$ and $P_{\text{ctx}=h_t}$, which need
only the cache, in parallel on the two GPUs; (3) Qwen discovery → schema check → annotation 0–499 → student, then
$P_\text{txt}$ and $P_\text{key-frames}$; (4) recall eval of all four.

**To decide:** k = 1 (as the SD3 runs) or k = 5 (the old OGBar rule); recall target = probe tilt (proposed), slide-in
outcome, or both; RoPE for $P_\text{ctx}$ (proposed, unlike v3red).


**Result (2026-11-15), probe-tilt recall**, `scripts/ogbar_recall_eval.py`, tilt reader `src/ogbar/tilt.py`
(held-out MAE 0.25° on real VAE frames). 660 scored probes in held-out episodes 4,500–4,999 (probes with a full hold
and an earlier probe in the episode); context ends one frame before the lift, the model imagines lift + hold with the
real actions (4 draws); |err| = absolute image-tilt error in degrees (wrapped modulo 180°) of the angle mean over the
last 10 hold frames, per draw, averaged over draws then probes; sign right = correct end up (probes with 5° < |tilt| <
85°); level right = level (< 5°) vs tilted right. Control = context runs 10 frames into the hold. Paired = P_ctx |err|
minus the model's on the same probe (± standard error), win = fraction of probes where the model is better.

| Model | Mean \|err\| | Median | Sign right | Level right | Control \|err\| | Paired vs P_ctx | Win |
|---|---|---|---|---|---|---|---|
| $P_\text{ctx}$ | 24.8° | 20.7° | 0.73 | 0.80 | 1.2° | – | – |
| $P_{\text{ctx}=h_t}$ | 23.4° | 17.1° | 0.76 | 0.80 | 1.2° | +1.4 ± 0.6 | 0.57 |
| $P_\text{txt}$ | 24.4° | 20.0° | 0.74 | 0.78 | 1.4° | +0.4 ± 0.5 | 0.50 |
| $P_\text{key-frames}$ | **15.4°** | **5.9°** | **0.85** | **0.86** | 1.2° | +9.4 ± 0.8 | 0.75 |
| always "level" | 33.7° | | | | | | |

Words do not carry the tilt (the vocabulary says which end lifted, never how far, and the student catches ~40 % of
real tilts), key frames do. CSVs `figures/ogbar_recall/recall_<run>[_control].csv`. The chain's P_txt / P_key-frames
evals first crashed (the eval keyed full-context runs on `episodes_per_step`, which the event trainer also writes;
fixed, now keyed on events) and were rerun 2026-11-15.

## 10. Extra: recurrent student, $P_\text{txt}$ with a learned memory update (user idea, 2026-11-13)

**Idea (user).** In $P_\text{txt}$ the event log is a growing cache of one-hot tokens, and the encoder $f_z$ re-reads the
whole cache for every window. Replace the cache + $f_z$ by a **recurrent student** $f_u$ that keeps one fixed-size memory
$z$ and updates it at every written event, like a posterior update:

$$z_i = f_u(z_{i-1}, o_i)$$

Pretrain $f_u$ to reproduce $P_\text{txt}$'s memory (so it starts from the VLM's words), then fine-tune the whole WM
with BPTT so $z$ can drift away from the one-hot meanings and find its own.

**Variables.**

| Symbol | What it is |
|---|---|
| $i$ | event index (1, 2, …) in write order |
| $\tau_i$ | frame at which event $i$ was written (by the pretrained student $f_v$ and the k 2 + G 40 rule, §3b) |
| $o_i = o_{\tau_i}$ | the observation at event $i$: SD3-VAE latents of frames $\tau_i-7..\tau_i$ (8 × 1,024 numbers) and the 8 raw actions there (8 × 5), standardised with $f_v$'s statistics: 8,232 numbers; the same input $f_v$ was trained on |
| $e_i$ | the class $f_v$ fired at $\tau_i$ (one of $K = 16$) |
| $\hat z^*_i = f_z(e_1..e_i)$ | the trained $P_\text{txt}$ encoder's memory after $i$ events ($\hat z^*_0$: empty log); the teacher |
| $z_i$ | the recurrent student's memory after event $i$, 512 numbers |
| $f_u$ | the recurrent student (below) |

**Per-event clock.** $z$ changes only at write frames: about 26 updates per episode (at most 54), not 1,000 (one per
frame). Between events $z$ stays put. A gradient from the drawer reopening back to a cube placed 400 frames earlier
then crosses about 5 updates instead of 400, so full BPTT over a whole episode (≤ 54 steps) is cheap and needs no
truncation. Cost: $f_u$ only looks at the world at event frames (the 8 frames up to each write), as $P_\text{txt}$ does.

**Architecture** (`src/world_model/models/sd3fm/recurrent_student.py`, `RecurrentStudent`).

- Perception = $f_v$, initialised from the student that wrote the log (`cos_500_100k`): $h_i = \mathrm{trunk}(o_i)$
  (3 × 512, GELU), logits $\ell_i = \mathrm{head}(h_i)$ over null + 16 classes.
- Update: $c = [z_{i-1}, h_i, \mathrm{softmax}(\ell_i)]$, $\Delta = \mathrm{Linear}(c\to1024)$, GELU,
  $\mathrm{Linear}(1024\to512)$; gate $g = \sigma(\mathrm{Linear}(c\to512))$;
  $z_i = \mathrm{RMSNorm}(z_{i-1} + g\odot\Delta)$.
- $z_0$ = a learned vector, initialised to $\hat z^*_0$. 6.9 M parameters (4.7 M of them the $f_v$ trunk).
- BPTT stability: the gated residual keeps the backward slope near 1 when $g \approx 0$ (as in a GRU), the RMSNorm
  keeps $\lvert z\rvert$ from growing over updates (and matches the teacher, which ends in RMSNorm), gradient-norm
  clipping (1.0) as in every run; the warm start from stage 1 begins fine-tuning near a good solution.

**Stage 1: distillation, SMT-style** (Kumar & Isola; `scripts/train_recurrent_student.py`). Teacher = the frozen
EMA encoder of `dcv3red_sd3fm_ptxt_s0`. For every episode and every log prefix it gives $\hat z^*_i$. Loss, one step
at a time, teacher-forced, no unroll:

$$L = \tfrac{1}{512}\lVert f_u(\hat z^*_{i-1}, o_i) - \hat z^*_i \rVert^2$$

averaged over events of episodes 0–4,499; batch 1,024 events, AdamW 3e-4 with 500 warm-up steps and cosine decay,
**10k steps** (~2 min on the 3060 Ti, 2.2 GB of event inputs held on the GPU). Run
`logdir/recurrent_student/dcv3red_fu_distill_s0`, log `logs/dcv3red_fu_distill_s0.log`. A first 100k-step run
(`dcv3red_fu_distill_100k_stopped`, stopped at 30k) overfit: held-out error was lowest near 5k steps and rose after
(one-step 0.032 → 0.035, rollout 0.071 → 0.083 by 30k), so the schedule was cut to 10k. Note: that choice was read off
held-out episodes 4,500–4,999, which are also the recall test episodes.
Check: roll $f_u$ out on its own memories over each held-out log and feed $z$ to the **frozen** $P_\text{txt}$ WM in
place of $f_z$'s output (`scripts/drawercube_recall_eval.py --run <P_txt run> --student <dir>`). Recall should stay
near $P_\text{txt}$'s 0.42 exact contents / 0.55 count.

**Stage 2: fine-tune (not built yet).** Start from `dcv3red_sd3fm_ptxt_s0` (RoPE on) + the stage-1 $f_u$; drop $f_z$;
every training window gets $z$ = $f_u$ rolled out over the events written at or before its last context frame; WM +
AdaLN + $f_u$ trained on the flow loss with full BPTT through those ≤ 54 updates. Fair comparison (equal optimiser
steps): $P_\text{txt}$ continued for the same number of steps from its `latest.pt`. Options not yet chosen: a
$\lambda$-weighted cross-entropy keeping $f_v$'s head close to Qwen's labels; also feeding $z_{i-1}$ into the
perception (belief-conditioned writing); the same on OGBar (§9), where words likely cannot carry the tilt size.

**Results.**

Stage 1, held-out episodes 4,500–4,999. Error = mean squared error per memory number against the teacher's memory
($z$ vs $\hat z^*$), averaged over every event (one-step, copy) or every log prefix (rollout). Copy = never update the
memory ($\hat z^*_{i-1}$ in place of $\hat z^*_i$), the bar $f_u$ must beat; spread = mean squared distance of $\hat
z^*$ from its average, the scale of the target.

| `dcv3red_fu_distill_s0`, step | One-step | Copy | Free-running rollout | Rollout after the last event | Spread |
|---|---|---|---|---|---|
| 0 (f_v perception, untrained update) | 0.338 | 0.135 | 1.386 | 1.671 | 0.352 |
| 3k | 0.032 | 0.135 | 0.070 | 0.084 | 0.352 |
| 10k (final, used) | 0.032 | 0.135 | 0.072 | 0.088 | 0.352 |

$f_u$'s one-step error is a quarter of "never update"; along its own rollout the error grows over the first ~10
events (0.019 after 1, 0.048 after 5, 0.083 after 10) and then levels off (0.086 after 20, 0.076 after 30; 0.14 after
40, 72 episodes): about a quarter of the target's spread, no blow-up over ≤ 54 updates (`drift.json`, per event index).

Stage 1 check, recall on held-out v3red (500 episodes, 4 draws, §5 protocol): the **frozen** $P_\text{txt}$ WM, with its
memory from $f_z$ (as trained) or from $f_u$ rolled out over the same events (`scripts/fu_recall_chain.sh`, CSV
`figures/drawercube_recall/recall_v3red_dcv3red_sd3fm_ptxt_s0_dcv3red_fu_distill_s0.csv`).

| Memory fed to the frozen $P_\text{txt}$ WM | Whole drawer | Per slot | UNREADABLE | Count | Count when true count = 0 / 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| $f_z$ over the log (= $P_\text{txt}$) | 0.42 | 0.74 | 0.07 | 0.55 | 0.98 / 0.20 / 0.38 / 0.24 / 0.94 |
| $f_u$, recurrent, rolled out on its own memory | 0.43 | 0.74 | 0.07 | 0.54 | 0.99 / 0.21 / 0.35 / 0.23 / 0.96 |

The recurrent student is a drop-in replacement: same recall, so stage 2 starts exactly at $P_\text{txt}$.

**Stage 2 launched 2026-11-13 23:37 (user go, overnight), 3060 Ti**, chain `scripts/fu_finetune_chain.sh` (log
`logs/fu_finetune_chain.log`): `dcv3red_sd3fm_ptxt_fu_ft50k_s0` (WM + AdaLN + $f_u$ from P_txt `latest.pt` + stage-1
$f_u$, 50k × 128 windows, full BPTT over the events, fresh AdamW 1e-4, 500 warm-up) → recall eval → control
`dcv3red_sd3fm_ptxt_cont50k_s0` (whole P_txt model continued, same recipe) → recall eval → summary
`logs/fu_finetune_summary.log`. Measured: 300 windows/s (2.35 steps/s, ≈ 5.9 h for 50k), 5.3 GB peak, with
another session's job sharing the GPU.

**Name (user, 2026-11-14): $P_\text{txt+ft}$** = the recurrent student distilled from $P_\text{txt}$ and fine-tuned with
the WM (event-clock BPTT), run `dcv3red_sd3fm_ptxt_fu_ft50k_s0`. Figure with every ablation:
`figures/drawercube_recall/recall_v3red_full.png` (`scripts/plot_recall_main_v3red.py --set full`; the main figure
`recall_v3red_main.png` keeps the four original variants).

**Stage 2 result (2026-11-14).** Both runs finished, no retries; wall-clock 3.1 h (fine-tune; it sped up from 300 to
600 windows/s once the other job left the GPU) and 2.4 h (control), peak 5.3 GB each. Recall on held-out v3red (500
episodes, 4 draws, §5 protocol; whole drawer = all 4 slots read right; count = number of cubes read right, a draw with
an UNREADABLE slot counts as wrong; per-episode accuracies averaged over episodes). Summary `logs/fu_finetune_summary.log`.

| Model | Steps (× 128 windows) | Whole drawer | Per slot | UNREADABLE | Count | Count when true count = 0 / 1 / 2 / 3 / 4 | Val flow loss | Rollout MSE |
|---|---|---|---|---|---|---|---|---|
| $P_\text{txt}$ `dcv3red_sd3fm_ptxt_s0` | 200k | 0.42 | 0.74 | 0.07 | 0.55 | 0.98 / 0.20 / 0.38 / 0.24 / 0.94 | 0.0016 | 0.0038 |
| $P_\text{txt}$ + $f_u$ (stage 1, WM frozen) | 200k | 0.43 | 0.74 | 0.07 | 0.54 | 0.99 / 0.21 / 0.35 / 0.23 / 0.96 | | |
| Control: $P_\text{txt}$ continued `dcv3red_sd3fm_ptxt_cont50k_s0` | 250k | 0.42 | 0.74 | 0.06 | 0.56 | 0.97 / 0.28 / 0.45 / 0.21 / 0.91 | 0.00148 | 0.0036 |
| **$P_\text{txt+ft}$ `dcv3red_sd3fm_ptxt_fu_ft50k_s0`** (recurrent student, fine-tuned) | 250k | **0.55** | **0.83** | 0.06 | **0.64** | 0.98 / 0.42 / 0.42 / 0.42 / 0.98 | 0.00148 | 0.0036 |
| $P_\text{key-frames}$ (§3b) | 200k | 0.76 | 0.93 | 0.04 | 0.77 | 1.00 / 0.53 / 0.62 / 0.71 / 1.00 | 0.0015 | 0.0035 |
| Ceiling: reader on the real frame | | 0.86 | | | 0.86 | | | |

Val flow loss / rollout MSE: the trainer's held-out validation (§5; mean squared error per SD3 latent number, x-prediction
at fixed noise / 16-frame rollout); copy-last-frame rollout MSE is 0.068.

Reading: the extra 50k steps alone do nothing for recall (control 0.42 → 0.42), while the same 50k steps with $f_u$
trainable lift exact drawer contents 0.42 → 0.55 and count 0.55 → 0.64, mainly on 1–3 cubes (0.20 / 0.38 / 0.24 →
0.42 / 0.42 / 0.42). Exact contents need *which* slots, which the one-hot words cannot say, so $z$ has picked up
information beyond the vocabulary from the frames at event time: it "found its own meaning", as intended. It is still
below $P_\text{key-frames}$ (0.76), which sees a frame per event from the start of training. Flow loss and rollout MSE
are identical for the two 250k runs: as before, they do not show memory.

**Per-frame clock: BPTT through all time (user go, 2026-11-14).** Same idea as $P_\text{txt+ft}$, but $z$ is updated
at **every** frame, and the fine-tune backpropagates from each window all the way to frame 0 of its episode (up to
~950 updates, no truncation). The ResNet-style identity keeps that stable:

$$\tilde z_t = \mathrm{RMSNorm}(z_{t-1} + g\odot\Delta), \qquad w_t = \sigma(a\,\mathrm{evt}_t + b + \mathrm{Linear}(c)),
\qquad z_t = z_{t-1} + w_t\,(\tilde z_t - z_{t-1})$$

$\tilde z_t$ is the event update of $f_u$ (same cell, initialised from the per-event stage 1). $w_t \in (0,1)$ is a
learned write weight: $w_t = 0$ leaves $z$ exactly unchanged, so the gradient crosses that frame unchanged. $\mathrm{evt}_t$
is the head's best class minus null, in log-probability. All three gate terms are learned; the gate starts closed,
$a = 0$, $b = -4$, $w = 0.018$, because stage 1 left the head unanchored, so its "null" no longer means f_v's null.
`FrameRecurrentStudent` in `recurrent_student.py`.

- *Stage 1 (per frame)*, `scripts/train_recurrent_student_frame.py`: teacher memory at frame $t$ = $f_z$ of the events
  written at or before $t$, so it is flat between write frames. Loss = one-step error (half write frames, half random
  frames) + a free-running **segment loss**: start from the teacher's memory at a random frame, unroll 128 frames,
  match the teacher at every frame. One-step training alone gave small per-frame errors that piled up over ~950 frames
  (free-running error 0.45 vs 0.07 for the per-event student); with the segment loss it is 0.11 after 2k steps
  (smoke test, 32 held-out episodes). 10k steps, ~6.6 steps/s on the 3060 Ti. Run `logdir/recurrent_student/dcv3red_fu_frame_distill_s0`.
- *Stage 2*, `train_sd3fm.py --frame-student DIR --episodes-per-step 8`: each step draws 8 training episodes and 16
  windows in each (128 windows, as every run). It rolls $f_u$ once per episode from frame 0 to its latest window, and
  backpropagates the flow loss through the whole rollout. Init: P_txt `latest.pt` WM + the per-frame stage 1. 50k steps.
  Run `dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0`, chain `scripts/fu_frame_chain.sh` (log `logs/fu_frame_chain.log`),
  summary `logs/fu_frame_summary.log`. Compared with $P_\text{txt+ft}$ (event clock, same steps) and the control.
- *Measured 2026-11-14:* per-frame stage 1 after 10k steps: free-running error 0.092 over all frames (per-event 0.072),
  0.103 at the last frame; write weight 0.44 at write frames vs 0.21 elsewhere. The frozen P_txt WM fed this memory
  gets 0.44 exact contents / 0.58 count, the same start as P_txt (0.42 / 0.55). Stage 2 launched 11:11 on the
  3060 Ti: 122 windows/s (0.95 steps/s, ≈ 15 h for 50k), 5.6 GB peak; the sequential 950-frame rollout dominates.
- *Result 2026-11-15* (held-out v3red episodes 4500–4999, 4 noise draws each, slot reader, unreadable = wrong;
  scores averaged over draws then episodes). Training ended 01:41 (14.5 h); the chain's recall eval crashed (the eval
  took any run with `episodes_per_step` for a full-context run; now keyed on `chunk`) and was rerun 2026-11-15 22:20.

  | model | exact drawer | per slot | count | count by true #cubes 0/1/2/3/4 |
  |---|---|---|---|---|
  | $P_\text{txt}$ | 0.42 | 0.74 | 0.55 | 0.98 / 0.20 / 0.38 / 0.24 / 0.94 |
  | $P_\text{txt}$ + 50k steps (control) | 0.42 | 0.74 | 0.56 | 0.97 / 0.28 / 0.45 / 0.21 / 0.91 |
  | $P_\text{txt+ft}$ (event clock) | 0.55 | 0.83 | 0.64 | 0.98 / 0.42 / 0.42 / 0.42 / 0.98 |
  | **$P_\text{txt+ft}$, per-frame** | **0.81** | **0.94** | **0.82** | 0.99 / 0.67 / 0.80 / 0.86 / 0.79 |
  | $P_\text{key-frames}$ | 0.76 | – | 0.77 | |
  | $P_{\text{ctx}=h_t}$ | 0.86 | – | 0.86 | |
  | ceiling (reader on the real frame) | 0.856 | – | 0.856 | |

  Flow loss 0.00145 / rollout MSE 0.0034 (held-out windows) = the other runs; only recall separates them. The per-frame
  memory beats $P_\text{key-frames}$ and nearly reaches $P_{\text{ctx}=h_t}$ and the ceiling, with one 512-d
  vector. Only 4-cube counts drop (0.94 → 0.79). Caveats: (1) its batches are 8 episodes × 16 windows, while the control
  and the event-clock run drew 128 windows from random episodes, so batching is not matched; (2) it reads every frame,
  not just write frames, so it can store what the event vocabulary drops; (3) stage-1 step counts were chosen on these
  held-out episodes. Plot: `figures/drawercube_recall/recall_v3red_full.png`.
- *Videos 2026-11-15:* `figures/drawercube_recall/videos/<ep>.mp4` (+ `_still.png`), held-out episodes 4501 4502 4504
  4507 4508 4512 4514 4515 (the first 8 from 4500 with 1–3 cubes, picked by true contents only). Real on top, one row per
  model (P_txt, control, P_txt+ft, per-frame), 4 noise draws; first_open held with the reader's reads. Exact drawer
  right in draws: per-frame 24/32, P_txt+ft 5/32, control 2/32, P_txt 0/32. 4514/4515 are reader misses (the reader
  reads the real frame as `?REE` too). Made by `scripts/drawercube_recall_videos.sh` (recall eval `--episodes
  --save-video`) + `scripts/drawercube_recall_videos.py`.

**Per-frame $P_\text{txt+ft}$ on the shell game 0–4 and OGBar v4 (user go, 2026-11-15 22:57).** The same recipe as
`dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0`, chain `scripts/ptxt_frame_chain.sh ENV DEVICE` (log
`logs/ptxt_frame_chain_<env>.log`): stage 1 per event (10k) → stage 1 per frame (10k) → stage 2 from P_txt `latest.pt`,
50k × 128 windows (8 episodes × 16 windows) with full BPTT from frame 0 → control = P_txt continued 50k (random
windows, as the v3red control) → recall evals.

| Env | P_txt teacher | f_v init | Runs | GPU | Score |
|---|---|---|---|---|---|
| OGBar v4 | `ogv4_sd3fm_ptxt_s0` (200k) | `g1_ogv4/student/box_500_100k` | `ogv4_sd3fm_ptxt_fu_frame_ft50k_s0`, control `ogv4_sd3fm_ptxt_cont50k_s0` | 4090 | tilt recall + control (above) |
| shell game 0–4 | `sg04s_sd3fm_ptxt_s0` (60k) | `g1_sg04s_20fps/student/cos_500_100k` | `sg04s_sd3fm_ptxt_fu_frame_ft50k_s0`, control `sg04s_sd3fm_ptxt_cont50k_s0` | 3060 Ti | eval v2, 0–4 swaps, K 16 |

Shell game: no held-out split in training (as its P_txt), stage-1 monitoring on training episodes 6,700–7,199,
segment length 48 (episodes are ≤ 76 frames). Code changes for this: student loaders size the model from the saved
latent / action statistics (the shell game has 3-D actions), the per-frame stage-1 script no longer overwrote its timer,
and both recall evals load per-frame runs.

*Result 2026-11-16* (both chains finished; OGBar fine-tune 9.1 h + control 0.7 h on the 4090, shell game 2.6 h + 2.2 h
on the 3060 Ti). Definitions as in §9 (OGBar) and eval v2 (shell game: 167 episodes with 0–4 swaps, 3 questions each,
K = 16 rollouts, answer "ball" iff ≥ half the rollouts show it; exact = all 3 answers right in an episode).

OGBar v4 tilt recall, 660 held-out probes:

| Model | Mean \|err\| | Median | Sign right | Level right | Control \|err\| | Paired vs P_ctx | Win |
|---|---|---|---|---|---|---|---|
| $P_\text{ctx}$ | 24.8° | 20.7° | 0.73 | 0.80 | 1.2° | – | – |
| $P_\text{txt}$ | 24.4° | 20.0° | 0.74 | 0.78 | 1.4° | +0.4 ± 0.5 | 0.50 |
| $P_\text{txt}$ + 50k (control) | 24.4° | 19.7° | 0.73 | 0.78 | 1.4° | +0.4 ± 0.5 | 0.50 |
| **$P_\text{txt+ft}$, per-frame** | **17.1°** | **10.9°** | **0.84** | 0.84 | 1.3° | +7.7 ± 0.7 | 0.68 |
| $P_\text{key-frames}$ | 15.4° | 5.9° | 0.85 | 0.86 | 1.2° | +9.4 ± 0.8 | 0.75 |

Per-frame vs its control on the same probes: 7.3 ± 0.6° better, better on 71 %. Close to P_key-frames, below it in
median (10.9° vs 5.9°).

Shell game 0–4, eval v2:

| Model | Steps | Exact | F1 | Exact by swaps 0 / 1 / 2 / 3 / 4 | Mean p̂ at the ball's cup / elsewhere |
|---|---|---|---|---|---|
| $P_\text{ctx}$ | 60k | 0.10 | 0.20 | 1.00 / 0.00 / 0.04 / 0.08 / 0.12 | 0.32 / 0.30 |
| $P_\text{txt}$ | 60k | 0.10 | 0.18 | 1.00 / 0.22 / 0.04 / 0.14 / 0.03 | 0.33 / 0.31 |
| $P_\text{txt}$ + 50k (control) | 110k | 0.20 | 0.31 | 1.00 / 0.00 / 0.15 / 0.25 / 0.16 | 0.35 / 0.28 |
| $P_\text{txt+ft}$, per-frame | 110k | 0.06 | 0.14 | 1.00 / 0.00 / 0.00 / 0.06 / 0.05 | 0.31 / 0.30 |

On the shell game nothing tracks the ball: p̂ at the right cup ≈ elsewhere for every model; per-frame BPTT did not
help (episodes per swap count: 3 / 9 / 27 / 64 / 64).
- *P_key-frames+ft, per-frame, OGBar v4 (launched 2026-11-16 13:14, user ask, 4090):* the same recipe with
  `ogv4_sd3fm_pkeyframes_s0` as teacher and start point. Stage 1 now feeds the teacher the SD3 latent at each write
  frame (`teacher_inputs` / `event_latents` in `scripts/train_recurrent_student.py`; tested against `EventLogs.gather`).
  Students `logdir/recurrent_student/ogv4_kf_fu{,_frame}_distill_s0`; fine-tune `ogv4_sd3fm_pkeyframes_fu_frame_ft50k_s0`;
  control `ogv4_sd3fm_pkeyframes_cont50k_s0` (P_key-frames + 50k steps); tilt recall evals. Chain
  `scripts/pkf_frame_chain.sh` (log `logs/pkf_frame_chain_ogv4.log`), ≈ 10 h like the P_txt version.

## 11. $P_{z\to\text{future}}$ (H4; called $P_\text{SMT}$ at first): SMT-pretrained one-token memory (user, 2026-11-17)

**Name (user, 2026-11-17): $P_{z\to\text{future}}$.** Older text and file names (`psmt`, `smt_sd3`) say P_SMT; it is the same model.

**Hypothesis H4.** Compressing history into a latent with SMT pretraining for future prediction helps sufficiency (z
holds what the future needs), but not minimality (z also keeps what does not generalise).

**Stage 1: pretrain z** (`src/world_model/models/smt_sd3/model.py` `SmtSD3`, trainer `scripts/train_smt_sd3.py`,
tests `tests/test_smt_sd3.py`). This is the ALL3 Naive SMT recipe ([ALL3_RESULTS.md](ALL3_RESULTS.md), no alignment
term) with five changes: SD3 latents as inputs, whole-episode windows, one 512-d memory token, a target head over
every future latent, and no uniformity loss at first. The prior is dropped because the flow WM never imagines z.
**Uniformity is back at Naive's 1e-3 from `sg04s_smt_unif_s0`** (user, 2026-11-17), after the first run collapsed (below).

- **Symbols.**
  - $x_s$ = SD3 latent of frame $s$ (16 × 8 × 8 → 1,024), standardised per channel (train mean / std).
  - $a_s$ = action taken at frame $s$ (it produces $x_{s+1}$).
  - $W$ = the longest training episode (shell game 0–4: 76).
  - $z_t$ = the memory after frame $t$ (512 numbers, RMS-normalised).
- **Teacher** (bidirectional x_transformers Encoder, width 512, 8 heads, depth 8, rotary, RMSNorm).
  - Input: frames $0..t$, token $s$ = $x_s$ with $a_{s-1}$, plus one learned register.
  - Output: the register's output becomes $z_t$.
  - When the history is shorter than $W$, it is left-padded and the padding is masked.
- **Target head** (causal Decoder, depth 4). The sequence is $[z_t; u_0, u_1, \ldots]$ with
  $u_j = \mathrm{MLP}([x_{t+j}; a_{t+j}])$. The output at $u_j$ predicts $x_{t+j+1}$, so:
  - $x_{t+1}$ is predicted from $z_t, (x_t, a_t)$;
  - $x_{t+2}$ from $z_t, (x_t, a_t), (x_{t+1}, a_{t+1})$;
  - and so on to the episode end.
  
  Targets past the end are masked. The frame being predicted is never among the inputs that predict it.
- **Posterior** $f_\text{post}(z_t, x_{t+1}, a_t) \to z_{t+1}$ (Encoder, depth 8). Its target is the teacher's
  $z_{t+1}$, **live** (not detached), as in Naive.
- **Loss** = decoder MSE (per standardised latent number, mean over an anchor's valid future frames, then over
  anchors) + posterior MSE. No uniformity, no prior, no alignment.
- **Position.** Rotary only, with no QK-norm, so attention depends only on token offsets. Tested: a bigger window
  or a shifted episode gives the same $z$. The teacher still sees the episode start, so it can infer elapsed time
  from content.
- **Optimiser** (Naive's): AdamW 3e-4, betas (0.9, 0.95), wd 1e-2, clip 1, bf16, batch 128 anchors (episode, $t$)
  uniform over frames, 500 warm-up, 20k steps, no EMA. 65.4 M parameters.
- **Validation metrics:**
  - decoder MSE vs copying $x_{t+j}$;
  - posterior $R^2$;
  - z spread across anchors;
  - **memory gain** = decoder MSE with another anchor's $z$ minus with its own (> 0 means the head uses $z$).

**Stage 2: the WM.** The SMT is frozen.
- `scripts/cache_smt_memory.py` writes the teacher's $z_t$ for every frame into the latent cache zarr as
  `smt_z/<smt run>` ((N, 512) fp16; $z_t$ = teacher over frames $0..t$ only). It is written for the train and eval
  caches, and the attrs record the run and step.
- `train_sd3fm.py --memory-key smt_z/<run>` trains `MemoryAdaLNWM` from scratch. Each window's memory is $z$ at its
  last context frame.
- `eval_shellgame_sd3fm.py` reads the same key from the eval cache and refuses memories from another SMT checkpoint.
- The recipe is that environment's $P_\text{txt}$ (shell game: 60k × 128 windows, RoPE).

**Probe** (`scripts/smt_sd3_probe.py`): a linear read-out of the ball's cup from the
teacher $z$.
- Fitted on training episodes 0–6,699 (privileged `ball_slot`, evaluation only).
- Scored on eval v2 at the last context frame, by swap count 0–30, with 4 swaps split into seen and unseen orders.
- Output: `figures/smt_probe/<run>/`.

**Order (user):** shell game 0–4 first, then v3red ($W$ = 1,884; batch and speed from a smoke run first).

**Smoke (3060 Ti, 200 steps):** 358 anchors/s, 6.7 GB peak; decoder 0.031 vs copy 0.115. z spread was still
≈ 1e-4 and memory gain ≈ 0. Without uniformity, collapse is the risk to watch.

**Runs.**

| Run | What | Status |
|---|---|---|
| `sg04s_smt_s0` (deleted 2026-11-17, user) | stage 1, shell game 0–4, 20k × 128 anchors | **z collapsed** by 7k steps (z spread ≈ 7e-8, memory gain ≈ 0; decoder 0.003 vs copy 0.115); launched 2026-11-17 on the 4090 (`scripts/psmt_swap_launch.sh`, after the P_key-frames control finished; its recall evals moved to the 3060 Ti, `scripts/dc_pkf_evals.sh`) |
| `logdir/smt_sd3/sg04s_smt_unif_s0` | stage 1 + uniformity 1e-3 (reaches the teacher only) | still collapsed (z spread 1e-6, memory gain 0 at 1k and 2k steps); stopped at 8k |
| `logdir/smt_sd3/sg04s_smt_unif0p1_s0` | stage 1 + uniformity 0.1 | done 2026-11-17; no collapse; probe below; z cached |
| `logdir/sd3fm/sg04s_sd3fm_psmt_s0` | stage 2 WM, 60k × 128 windows | done 2026-11-17; eval v2 0–4 F1 0.69 / exact 0.64 (below) |

**Result 2026-11-17** (`sg04s_smt_unif0p1_s0`, 20k steps × 128 anchors): no collapse (z spread 0.9996, uniformity −3.87), decoder 0.0021 vs copy 0.115, memory gain +0.00125, post R² 0.999. Linear probe of the ball cup from teacher z (logistic regression fitted on 150k frames of train episodes 0–6,699; eval v2 at the last context frame): train frames 0.76; eval 0 / 1 / 2 / 3 / 4 swaps = 1.00 / 1.00 / 0.41 / 0.47 / 0.28 (n = 3 / 9 / 27 / 64 / 64); 4 swaps seen 0.67 (n 6) / unseen 0.24 (n 58); 5–30 swaps 0.31 (chance 1/3; 'guess the start cup' is at the same level). So z is used but does not hold the ball beyond one swap, even on trained swap counts: a sufficiency failure, not only a generalisation one. Figure `figures/smt_probe/sg04s_smt_unif0p1_s0/probe_by_swaps.png`.

**Result, `sg04s_smt_unif0p1_s0` (uniformity 0.1, 20k × 128 anchors, 2026-11-17).**

Training:
- No collapse: z spread 0.9996, and memory gain +0.0012 to +0.0030 at every validation (memory gain = decoder MSE with
  another anchor's z minus with its own).
- Decoder 0.0021 vs copy 0.115 at 20k.
- z is cached in both shell-game caches as `smt_z/sg04s_smt_unif0p1_s0`. Check diff 0.010 (train) / 0.036 (eval).
  78,080 eval frames lie beyond the 76-frame training window.

Probe:
- *What it scores:* the ball's cup read from the teacher z at the last context frame (the last swap frame, ball
  hidden) of eval v2. Accuracy over episodes; chance is 1/3.
- *How it is fitted:* on 150k frames of training episodes 0–6,699, privileged `ball_slot`.
- *Two read-outs:* linear = logistic regression; MLP = 512-512-512-3.
- *Output:* `figures/smt_probe/sg04s_smt_unif0p1_s0/`.

| Swaps | 0 | 1 | 2 | 3 | 4 seen orders (6) | 4 unseen orders (58) | 5 | 6 | 7 | 8 | 5–30 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Episodes | 3 | 9 | 27 | 64 | 6 | 58 | 64 | 64 | 64 | 64 | 1,664 |
| MLP probe | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.43 | 0.30 | 0.42 | 0.44 | 0.39 | 0.36 |
| Linear probe | 1.00 | 1.00 | 0.41 | 0.47 | 0.67 | 0.24 | 0.30 | 0.38 | 0.36 | 0.33 | 0.31 |

Reading: this is H4 as predicted. z holds the ball for every trained swap sequence (sufficiency: 1.00 at 0–3 swaps
and on the seen 4-swap orders), but only non-linearly. It is near chance on unseen 4-swap orders (0.43) and on 5+ swaps
(0.36), so it does not generalise (no minimality). The > 4-swap episodes also exceed the training length.

Unexplained: on training episodes 6,700–7,199, the same MLP at the frame before the first end lift scores only
0.71–0.78 per swap count. That is lower than on eval v2.

**Stage-2 result, `sg04s_sd3fm_psmt_s0` (2026-11-17).**

Setup:
- Training: 60k × 128 windows, 95 min on the 4090, 5.0 GB peak.
- Fit flow loss 0.00059. Rollout MSE 0.049 vs copy 0.25 (mean over 1–16 frames ahead).
- Eval v2 0–4: 167 episodes, 3 questions each, K = 16 rollouts. A question is answered "ball" iff ≥ 8 of 16
  rollouts show it.
- Exact find = all 3 answers of an episode right. F1 is on "ball" answers, pooled over questions.
- Seen / unseen = whether the 4-swap order is among the 8 in training.
- All rows below are the same eval at 60k steps, except the last, which was trained on the 0–3 store (250k).

| Model | Exact find by swaps 0 / 1 / 2 / 3 / 4 | 4 swaps: seen (6) / unseen (58) | F1 | Exact find |
|---|---|---|---|---|
| $P_\text{ctx}$ | 1.00 / 0.00 / 0.04 / 0.08 / 0.12 | 0.33 / 0.10 | 0.20 | 0.10 |
| $P_\text{txt}$ | 1.00 / 0.22 / 0.04 / 0.14 / 0.03 | 0.00 / 0.03 | 0.18 | 0.10 |
| $P_\text{key-frames}$ | 1.00 / 0.00 / 0.07 / 0.09 / 0.06 | 0.17 / 0.05 | 0.16 | 0.09 |
| **$P_{z\to\text{future}}$** | 1.00 / **0.67 / 0.81 / 0.89** / 0.30 | **1.00** / 0.22 | **0.69** | **0.64** |
| $P_{\text{ctx}=h_t}$ (`sg3_sd3fm_full_s0`, 0–3 store) | 1.00 / 0.00 / 0.04 / 0.08 / 0.12 | 0.00 / 0.14 | 0.18 | 0.10 |

Reading: this is H4 as predicted.
- $P_\text{SMT}$ is the first SD3-FM model that tracks the ball at the swap counts it trained on. It gets every seen
  4-swap order right.
- On unseen 4-swap orders it drops to 0.22, close to the other models: sufficiency without generalisation.
- Caveats:
  - The SMT stage is 20k extra steps of pretraining on the same data.
  - Only 6 episodes have a seen 4-swap order.
  - 1-swap exact find (0.67, 9 episodes) is below 2–3 swaps.

**Names (user, 2026-11-17, final):** this model is $P_{z\to\text{future}}$ (earlier P_SMT, then P_future). The planned autoencoder variant (z_t reconstructs frames 0..t from z alone, no actions, no frames) is $P_{z\to\text{history}}$; not built (user: not now).

**$P_{z\to\text{history}}$ (user go 2026-11-17).** Same SMT as $P_{z\to\text{future}}$, but the head is a pure
autoencoder of the past.
- *Head:* a bidirectional Encoder over $[z_t; q_0..q_{W-1}]$, where $q_k$ is a learned query for "$k$ frames back".
  The output at $q_k$ predicts $x_{t-k}$ for $k \le t$.
- *Inputs:* the head sees nothing but $z_t$ (no frames, no actions).
- *Copy baseline:* $x_t$ for every past frame.
- *Unchanged:* teacher, posterior (live target), uniformity 0.1, 20k × 128 anchors.
- *Code:* `SmtSD3(target="history")`, `train_smt_sd3.py --target history`. Tests: `tests/test_smt_sd3.py`, 9 pass;
  among them, the head depends on $z$ only.
- *Chain:* `scripts/phist_sg04s_chain.sh`. Stage 1 `sg04s_smt_hist_unif0p1_s0` → $z$ cached (train, eval v2, wait04,
  old eval) → lift stores rebuilt → probe → WM `sg04s_sd3fm_phist_s0` (60k × 128 windows) → evals (v2, lifts
  seen / unseen) → figures `--exp h4b`.
- *Early stage 1 (step 950):* decoder 0.0072 vs copy 0.43, z spread 0.996 (no collapse), 1,093 anchors/s, 6.7 GB.

**$P_{z\to\text{history}}$ result (2026-11-17, chain done 22:35).**

Stage 1:
- At 20k steps: reconstruction 1.5e-5 vs copy 0.46, z spread 0.998, memory gain +0.18.
- Probe (MLP, eval v2 at the last context frame): 1.00 at 0–3 swaps and on the 6 seen 4-swap orders; 0.34 on the 58
  unseen 4-swap orders; 0.34 at 5–30 swaps.
- Probe (linear): 1.00 / 0.78 / 0.30 / 0.38 at 0–3 swaps.

WM `sg04s_sd3fm_phist_s0` (60k × 128 windows), against $P_{z\to\text{future}}$:

| Eval | Score | $P_{z\to\text{history}}$ | $P_{z\to\text{future}}$ |
|---|---|---|---|
| eval v2 0–4 | exact find / F1 | 0.47 / 0.57 | 0.64 / 0.69 |
| eval v2 0–4, seen sequences (109 episodes) | exact find | 0.57 | 0.86 |
| eval v2 0–4, unseen sequences (58 episodes) | exact find | 0.29 | 0.22 |
| real-lift stores, seen (452 questions) | exact find | 0.69 | |
| real-lift stores, unseen (87 questions) | exact find | 0.34 | |

Reading:
- The probe reads the ball from z equally well for both, but the WM uses history-z less well on seen sequences.
- On unseen sequences, both are near the memoryless level (P_ctx 0.10). The 0.29 vs 0.22 difference is within the
  CIs.

Figures: `figures/official_figs/h4b_generalisation_ctx_ctxht_future_history.png`,
`figures/official_figs/h4b_recall_ctx_ctxht_future_history_sg_sglifts_xi5-29.png`.

**Both heads on one z (user go 2026-11-17; launched 2026-11-18 08:13).**
- *Model:* `SmtSD3(target="both")`, `train_smt_sd3.py --target both`.
- *Heads:* the same $z_t$ feeds the $P_{z\to\text{future}}$ head (causal, future frames + actions fed) and the
  $P_{z\to\text{history}}$ head (z only; its own output Linear `hist_out`). Decoder loss = future + history, weight 1
  each. Everything else as before.
- *Tests:* 10 pass, including that the summed loss reaches both heads and not the posterior. The two earlier SMT
  checkpoints still load strictly.
- *Chain:* `scripts/pboth_sg04s_chain.sh`. SMT `sg04s_smt_both_unif0p1_s0`, WM `sg04s_sd3fm_pboth_s0`, figures
  `--exp h4c` (teal).
- *Working label:* $P_{z\to\text{history+future}}$, not the user's name yet.
- *At step 1,200:* future 0.0022 vs copy 0.109; history 0.0092 vs copy 0.434; z spread 0.99; 1,072 anchors/s,
  8.1 GB peak (4090, free).

**SMT fine-tuned with the WM (user go 2026-11-18, IMPRINT-style).** The SMT teacher plays the role of IMPRINT's memory
encoder. It trains together with a new `MemoryAdaLNWM` from scratch (60k × 128 windows, done as 4 × 32 by gradient
accumulation; one AdamW at 1e-4; EMA 0.9999 over everything).
- *Starting point:* the $P_{z\to\text{future}}$ SMT `sg04s_smt_unif0p1_s0`.
- *Code:* `src/world_model/models/smt_sd3/finetune.py` (`SmtFinetuneWM`); `train_sd3fm.py --smt-finetune DIR
  --smt-memory posterior|teacher`; evals through `eval_shellgame_sd3.py`.
- *Tests:* `tests/test_smt_sd3.py`, 11 pass. They cover: no frames after the window's last context frame enter the
  memory; the flow-side gradient reaches the teacher (and the posterior); the consistency loss is live on both sides.
- *Posterior version (`sg04s_sd3fm_pfuture_ft_posterior_s0`):* for a window whose last context frame is $t+1$, the
  memory is $f_\text{post}(z_t, x_{t+1}, a_t)$, with $z_t$ = teacher over frames $0..t$.
  - $x_{t+1}$ and $a_t$ are the window's last context frame and its incoming action, so the memory holds frames
    $0..t+1$ and the targets start at $t+2$.
  - Extra losses: MSE($f_\text{post}$, teacher $z_{t+1}$), both sides live, weight 1; uniformity on $z_t$, weight
    0.1.
  - Runs on the 4090 after the both-heads chain.
- *Teacher version (`sg04s_sd3fm_pfuture_ft_teacher_s0`):* memory = teacher $z_{t+1}$ directly, plus uniformity 0.1.
  The user expects this to fail. Runs on the 3060 Ti.
- *Speed:* 255 windows/s on the 3060 Ti (≈ 8.4 h for 60k); peak 3.7 GB at 32 windows per chunk.
- *Chains:* `scripts/smtft_sg04s_chain.sh`. Figure set `--exp h4ft`, labels are placeholders.

**Both-heads result (`sg04s_sd3fm_pboth_s0`, 2026-11-18).**
- Probe (MLP): 1.00 / 1.00 / 1.00 / 0.98 at 0–3 swaps; 1.00 on the seen 4-swap orders; 0.33 on the unseen ones.
- eval v2 0–4: exact find 0.40, F1 0.49. Seen 0.55 / unseen 0.12 (exact find; seen 109 / unseen 58 episodes).
- Real lifts: seen 0.58, unseen 0.20 exact find.
- Reading: worse than $P_{z\to\text{future}}$ on seen (0.86) and no better on unseen.
- Figures: `figures/official_figs/h4c_*`.

**Fine-tune result, posterior version (`sg04s_sd3fm_pfuture_ft_posterior_s0`, done 2026-11-18 13:45).** Exact find
(all 3 cups right, ball iff ≥ 8 of 16 rollouts).

| Eval | Fine-tuned (posterior) | Frozen $P_{z\to\text{future}}$ |
|---|---|---|
| eval v2 0–4, overall (F1 0.72) | 0.65 | 0.64 |
| eval v2, seen sequences (109) | 0.83 | 0.86 |
| eval v2, unseen sequences (58) | 0.31 | 0.22 |
| real lifts, seen (452) | 0.79 | |
| real lifts, unseen (87) | 0.29 | |

Reading: same on seen, slightly better on unseen, within the CIs (58 episodes). Fine-tuning through the posterior did
not fix generalisation. Figures: `figures/official_figs/h4ft_*`. The teacher version was still finishing.

**Fine-tune from $P_{z\to\text{history}}$ (user go 2026-11-18 16:01).** Same posterior-version recipe, starting from
the history SMT `sg04s_smt_hist_unif0p1_s0`; its reconstruction head is unused in fine-tuning.
- Run `sg04s_sd3fm_phist_ft_posterior_s0`, 4090, 808 windows/s (≈ 2.6 h), chain `scripts/smtft_hist_sg04s_chain.sh`.
- Figures `--exp h4ft2`.

**Fine-tune results (2026-11-18), eval v2 exact find, seen (109) / unseen (58):**

| Model | Seen | Unseen |
|---|---|---|
| $P_{z\to\text{future}}$ frozen | 0.86 | 0.22 |
| + ft, posterior | 0.83 | 0.31 |
| + ft, teacher (no posterior) | 0.15 | 0.03 |
| $P_{z\to\text{history}}$ frozen | 0.57 | 0.29 |
| + ft, posterior | 0.58 | 0.17 |

- *Teacher version:* also 0.17 on the real lifts, seen and unseen. Without the posterior the memory stops working
  (the user expected it to fail).
- *History fine-tune:* 0.69 seen / 0.36 unseen on the real lifts.
- *Figures:* `figures/official_figs/h4ft_*`, `figures/official_figs/h4ft2_*`.

## 12. $P_\text{states}$ from Qwen: discovered hidden states and a VLM-written belief (user, 2026-11-19; shell game run 2026-11-19/21, results in §12f)

**Idea.** Use Qwen3.5-9B in the same three stages as $P_\text{txt}$ ([EVENT_MEMORY_QWEN.md](EVENT_MEMORY_QWEN.md)), but
ask for hidden **states** and a **belief** over them instead of events:

1. *Discovery*: from whole episodes, what is the environment and what are its hidden properties?
2. *Consolidation*: merge the per-episode answers into one set of states $\mathcal S$ that are **mutually exclusive**
   (no two hold at once) and **exhaustive** (exactly one holds at every moment).
3. *Annotation*: causally, clip by clip, the belief $b_t(s) = P(s_t = s \mid \text{observations up to } t)$ for every
   $s \in \mathcal S$.

Prompts are general (no task words; the generality rules of [EVENT_MEMORY.md](EVENT_MEMORY.md) §1b), so nothing tells
Qwen what the hidden variable is. The user expects this to fail; it is a baseline for "the VLM writes the POMDP
belief directly".

**The target is the ideal observer's belief, not the true state.** Qwen is asked for the probability of each state
given what has been seen so far. Examples from the user:

| Shell game, start lift | Ideal belief over (ball under left, middle, right cup) |
|---|---|
| all three cups lifted, ball under the left one | (1, 0, 0) |
| nothing seen yet | (1/3, 1/3, 1/3) |
| one cup lifted, no ball under it | (0, 1/2, 1/2) |

After each swap the belief is permuted with the cups. On drawercube v3red everything that sets the state is visible
(cubes are loaded with the drawer open), so the ideal belief is one-hot on the true slot occupancy after loading. On
OGBar it stays at the prior until the bar is lifted and tilts.

### 12a. Stages

Script: `scripts/state_memory_g1.py` (env `vllm`). It imports the engine, the video input and the JSON parsing from
`scripts/event_memory_g1.py`, so model, serving, decoding (thinking on, same budgets, temperature 1.0 / top-p 0.95 /
top-k 20, seed 0) and video handling (512 px mp4, absolute timestamps) are the $P_\text{txt}$ ones. Outputs:
`outputs/state_memory/g1_<dataset>/`.

| Stage | Episodes | Input | Output |
|---|---|---|---|
| split | the same 50 discovery + 50 annotation episodes as $P_\text{txt}$ (`episodes.json` copied) | – | `episodes.json` |
| discover | 50 discovery episodes, whole, in labelled video parts | video + `DISCOVER_PROMPT` | `discover/ep*.json`: environment, hidden properties (name, values, how observed, what changes them), when information arrived, what cannot be represented |
| consolidate | – | text only: the 50 answers (minus their time lists) + `CONSOLIDATE_PROMPT` | `states.json` (Qwen's answer, unedited), `states_check.json` (mechanical ids S1… and checks) |
| annotate | 50 annotation episodes, then 0–499 for the student | per 4 s clip: state list + the episode's belief history as vectors + this clip + `ANNOTATE_PROMPT` | `annotate/ep*.json`: every call, every belief update with its time |
| export | – | – | `beliefs_annotate.npz`: per-frame belief, $T \times \lvert\mathcal S\rvert$ per episode |

Frame rate = the dataset's $P_\text{txt}$ one: drawercube v3red and OGBar v4 at 8 fps, shell game at 20 fps
(`--dataset sg04s20`; at 8 fps a 6-frame swap is ~2 sampled frames). Discovery on the shell game uses `--part-s 4`,
as $P_\text{txt}$ did.

**What is carried between clips (user, 2026-11-19: never restart; beliefs as vectors).** Each call continues the
episode's annotation: it gets the **whole belief history** of that episode as vectors over S1…S$n$, starting from the
uniform vector at 0.0 s, each update with its supporting interval and Qwen's own note on what it saw; the last line is
the current belief, the prior for the new clip. Example (3 states):
```
Belief recorded so far in this sequence (vectors over S1 to S3; the last one is the current belief):
t = 0.0 s: [0.33, 0.33, 0.33] (no observations yet, every state equally likely)
t = 0.4 s: [0.00, 0.50, 0.50] (evidence 0.2 to 0.6 s; note: <Qwen's note>)
t = 2.3 s: [0.00, 1.00, 0.00]
```
The notes keep evidence that the state list may not capture, as the event log does for $P_\text{txt}$. Earlier frames
are not re-shown (each call sees only its own clip, as in $P_\text{txt}$).

**Timing (no leak).** Each update carries its own time (`time_s`, the earliest moment the change can be identified),
clamped to its clip, like `available_at` in $P_\text{txt}$. It holds from frame $\lceil 20\,\text{Hz} \times t\rceil$
on; before the first update the belief is uniform. This matters most on the shell game: an episode is at most 3.8 s
(16 + 6 × 4 + 12 × 3 frames), so the whole episode is **one** 4 s clip and one call, and the per-update times are the
only thing that places the start-lift and swap updates before the end lift.

### 12b. Prompts (verbatim, as in the script)

**DISCOVER_PROMPT**
```
Examine this observation sequence. First describe the environment: what is in the scene, what changes, and what causes the changes. Then identify the hidden state of the environment: the properties that matter for predicting future observations under subsequent actions but cannot be read from every single frame, because they are out of sight at some times or are never seen directly and can only be inferred from what happens.

For each hidden property, give a name, a description, the values it can take (divide a continuous property into a few ranges), how its value can be observed or inferred, and what can change it. Then list, in time order, every moment in this sequence at which information about a hidden property became available, with the time in seconds and the value it indicated. Describe what was observed, rather than what an agent intended or attempted. Do not introduce distinctions based on episode identity or absolute time. Finally, identify information that matters for predicting future observations but that these properties cannot represent reliably.

Return only JSON in this form:
{"environment": "...", "hidden_properties": [{"name": "...", "description": "...", "values": ["..."], "how_observed": "...", "what_changes_it": "..."}], "observations": [{"property": "...", "value": "...", "time_s": 0.0}], "unrepresentable": ["..."]}
```

**CONSOLIDATE_PROMPT** (`{max_states}` = 512, the memory size)
```
Below are {k} descriptions of the hidden state of an environment. Each was written independently from a different observation sequence recorded in the same environment. Merge them into one set of hidden states for this environment.

First merge hidden properties and values that are synonymous. Then list the hidden states. Each state is one complete assignment of a value to every hidden property. The states must be mutually exclusive (no two of them can hold at the same moment) and exhaustive (at every moment of every sequence in this environment, exactly one of them holds). Keep distinctions between states when they could imply different future observations; merge states that cannot be told apart by any future observation. Divide continuous properties into a few ranges. Do not introduce distinctions based on episode identity or absolute time. Use at most {max_states} states. For each state give a short name, the value of every property, and how the state can be observed or inferred. Finally, list information that matters for predicting future observations but that the states cannot represent.

Return only JSON in this form:
{"environment": "...", "properties": [{"name": "...", "description": "...", "values": ["..."]}], "states": [{"name": "...", "values": {"<property name>": "<value>"}, "how_observed": "..."}], "unrepresentable": ["..."]}

{descriptions}
```

**Annotation message**: `{state list}` + `{belief history}` + `New observations, seconds s0 to s1 of the sequence:`
+ video + ANNOTATE_PROMPT. The state list is generated mechanically from `states.json`:
`- S1: <name> (<property> = <value>; ...). Observed or inferred: <how_observed>`.

**ANNOTATE_PROMPT** (`{n}` = number of states; the example vector is `[0.00, …]` of length $n$ for $n \le 8$, else
`[p_S1, p_S2, ..., p_S{n}]`)
```
Using the fixed set of hidden states, update the belief: the probability of each state given all observations of this sequence so far: the earlier ones, summarised by the belief recorded so far, and the new ones. A belief is a vector of {n} probabilities, one per state in the order S1 to S{n}, summing to 1. Give equal probability to states that the observations so far cannot tell apart, and probability zero only to states that the observations rule out. Report the belief vector each time it changes during the new observations, at the earliest time the change can be identified, with the observation interval that supports it and a note saying what was observed. Return an empty list if the belief does not change.

Return only JSON in this form (times in seconds from the start of the sequence):
{"updates": [{"time_s": 0.0, "evidence": [0.0, 0.0], "belief": [0.00, 0.00, 0.00], "note": "..."}]}
```

The sentence "equal probability to states the observations cannot tell apart" is the maximum-entropy rule, not a
hint about any environment; it is what makes the user's (1/3, 1/3, 1/3) and (0, 1/2, 1/2) the expected answers.

**Decoding**: as $P_\text{txt}$ (discovery 8k thinking / 4k answer, consolidation 12k / 8k, annotation 2k / 3k; the
answer cap is 3,000 from the start, since 1,000 cut a third of the shell-game $P_\text{txt}$ answers mid-JSON).

### 12c. Mechanical post-processing (no hand edits)

- *State ids*: S1, S2, … in the order Qwen lists them; belief entry $k$ = state S$k$.
- *Checks* on `states.json` (reported, never fixed): every state gives a listed value for every property; no two
  states have the same assignment (exclusivity); $2 \le |\mathcal S| \le 512$. Exhaustiveness cannot be checked
  without privileged data; it shows up in the scoring (12e) as true states with no matching Qwen state.
- *Beliefs*: a vector of the wrong length, a non-number entry or an all-zero vector is invalid and leaves the
  previous belief in place (logged); negative entries become 0; the rest is renormalised to sum 1. A dict
  `{"S2": 1.0}` is still accepted (missing states = 0).

### 12d. From belief to world model

1. **Student $f_b$.** Qwen labels only episodes 0–499 (as for $P_\text{txt}$; all 5,000 would take ~70 h on
   drawercube). A belief needs memory, so the student is the per-frame recurrent student of §10
   (`FrameRecurrentStudent`: input per frame = 8 SD3 latents + 8 actions, as $f_v$; full BPTT from frame 0) with a
   linear head to $|\mathcal S|$ logits, trained on Qwen's per-frame beliefs with the KL divergence
   $\mathrm{KL}(b^\text{Qwen}_t \,\|\, \operatorname{softmax}(f_b))$, averaged over frames. Selected on the
   annotation episodes outside 0–499 against Qwen (no truth, as for $P_\text{txt}$), then run on every training and evaluation episode.
2. **Memory.** $\hat z_t = [\log \max(b_t, 10^{-3}),\ 0, \ldots, 0] \in \mathbb R^{512}$: entries $1..|\mathcal S|$
   are log-probabilities, so $b_t = \operatorname{softmax}$ of those entries, as in the §3 table; the rest are 0. Stored
   per frame as `belief_z/<student run>` in the latent-cache zarr and fed with the existing
   `train_sd3fm.py --memory-key` path (`MemoryAdaLNWM`, memory = the row at the window's last context frame). No
   encoder, no new trainer code.
3. **WM run.** From scratch, RoPE, the same step budget as that env's $P_\text{txt}$: shell game 0–4 (`sg04s`) 60k,
   v3red and OGBar v4 200k × 128 windows.

### 12e. Scoring Qwen (G1 for $P_\text{states}$; privileged data used only here)

- *State map*: after consolidation, a one-off map from Qwen's states to the true hidden variable (ball slot; slot
  occupancy; CoM range), written once and frozen, like `score_map.json` for $P_\text{txt}$. Qwen states that mix in
  visible things (e.g. "cup lifted") are summed over.
- *Ideal belief* $b^*_t$ from the privileged logs: shell game from the start lift and the swaps; v3red one-hot on
  the occupancy after each load/unload; OGBar uniform over the CoM ranges until the first lift.
- *Metrics*, per frame, averaged over frames of the 50 annotation episodes:
  - total variation $\tfrac12 \sum_s |b_t(s) - b^*_t(s)|$ (0 = identical, 1 = disjoint), on the mapped beliefs;
  - MAP accuracy at the recall moment (end lift; first reopening; a later lift): does Qwen's most probable state
    match the true one, against the ideal observer's own accuracy there;
  - calibration: Qwen's mean entropy where $b^*$ is uniform or two-way (the shell-game examples above).

### 12f. Order, cost, status

| Env | Dataset key | Discovery | Annotation, 500 eps | Note |
|---|---|---|---|---|
| shell game 0–4 | `sg04s20` | minutes (episodes ≤ 3.8 s) | ~70 min (one clip per episode, ~8 s per clip in the $P_\text{txt}$ run) | first: the user's example, ideal belief exact |
| drawercube v3red | `v3red` | ~1 h | ~7 h (~12 clips per episode) | 16 occupancy states if Qwen finds the slots |
| OGBar v4 | `ogv4` | ~1 h | ~7 h | CoM must be cut into ranges by Qwen |

Expected failure modes: states that mix visible phases with the hidden variable; tracking the ball through swaps
(Qwen recovered 39 of 151 swaps for $P_\text{txt}$); the 2k thinking budget (cut on 626 of 633 drawercube $P_\text{txt}$
clips); belief arithmetic by a 9B model. The four-colour drawercube v3 would need $5^4 = 625 > 512$ states.

**First run, shell game `sg04s20` (2026-11-19, user go; chain `scripts/pstates_sg04s20_chain.sh`, same episodes as
narration: 50 discovery, 50 selection + 0–499).**
- *Discovery* (12 min): 49/50 valid JSON; every valid answer found the ball's location (`ball_location` in most); a
  few added spurious properties (`ball_velocity`, `cup_stack_order`, `cup_1_location`).
- *Consolidation* (3 min): **24 states** = ball_location {left, middle, right cup, on_floor} × cup_arrangement
  {linear, stacked, cluster} × ball_velocity {stationary, slow, fast}, an incomplete product (e.g. right cup +
  cluster + stationary is missing); 6 states use a value (`moving`) not in the list. The three states that occur are
  there (S1, S7, S11). `on_floor` means "ball visible now", not a hidden fact.
- *Annotation, 50 selection episodes* (7 min). Scored by `scripts/state_memory_score_sg.py` (privileged): a Qwen
  state's ball slot is its `ball_location` value, other properties summed over; per-frame values averaged over the
  frames of an episode, then over the 50 episodes.

| | Value |
|---|---|
| answers with valid JSON | 0.56 (the rest kept reasoning inside the answer until the 5,000-token cap) |
| belief updates returned / valid, per episode | 2.1 / 1.0 |
| invalid vectors | 29 of length 25 (should be 24), 24 all-zero, 2 other lengths |
| mean probability on `on_floor` states | 0.26 |
| total variation to the ideal belief over the 3 cups (0 = same, 1 = disjoint) | 0.50 |
| expected accuracy of the most probable cup at the first end-lift onset (ball not yet visible) | **0.28** (ideal observer 0.78; chance 0.33) |
| belief already one-hot on the truth there while the ideal one is not (backdating from later frames) | 0.00 |

Qwen is below chance: with 24 states the vectors break (off-by-one lengths) and the spurious properties use up the
budget. Scores: `outputs/state_memory/g1_sg04s_20fps/score_annotate_selection.json`. 
**All 549 annotated episodes (2026-11-19, user: "keep going, at face value"; 0–499 took 67 min, 8.1 s per
episode).** Same scorer, `--eps all` → `score_annotate_all.json`; per-frame beliefs `beliefs_annotate.npz`.

| | All 549 | Ideal observer |
|---|---|---|
| answers with valid JSON | 0.63 | |
| belief updates returned / valid, per episode | 1.95 / 0.80 | |
| episodes with **no** valid update (belief stays uniform) | **0.70** | |
| invalid vectors | 408 of length 25, 43 of 26, 19 of 23, 143 all-zero, ~25 other | |
| mean probability on `on_floor` states | 0.23 | |
| total variation to the ideal belief over the 3 cups | 0.51 | 0 |
| expected accuracy of the most probable cup at the first end-lift onset | **0.33** (= chance) | 0.76 |
| same, 167 episodes with ≥ 1 valid update | 0.36 | 0.75 |
| same, by swaps 0 / 1 / 2 / 3 / 4 (n = 6 / 33 / 100 / 317 / 93) | 0.33 / 0.36 / 0.27 / 0.36 / 0.30 | 0.75 / 0.82 / 0.78 / 0.77 / 0.71 |
| backdated (one-hot on the truth at the end-lift onset while the ideal belief is not) | 0.01 (5 episodes) | |

At face value Qwen's belief is at chance: most episodes never get a usable vector, and the ones that do are barely
better than chance.

**$P_\text{states}$ world model, shell game 0–4 (user go 2026-11-21: "train a model with these belief states as
objective at every time t for z"; chain `scripts/pstates_sg04s_chain.sh`).**
- *Memory* (`scripts/pstates_updater_sg.py`, run `outputs/pstates_updater/pstates_qwen24_s0`): $z_t \in \mathbb R^{24}$
  carried by the carried-$b$ updater ([CARRIED_B.md](CARRIED_B.md) stage 2: $z_t = z_{t-1} + f(z_{t-1}$, 3 newest
  latents, $a_{t-1})$), loss = mean over frames of $\mathrm{KL}(b^\text{Qwen}_t \,\|\, \operatorname{softmax}(z_t))$,
  whole episodes from frame 0 (BPTT); Qwen episodes 0–499, monitor = the 49 other Qwen episodes; 6k × 64 episodes,
  3 min. Monitor KL 0.45 at 1k steps → 0.69 at 6k (overfits 500 episodes). Ball cup from $z$ (privileged read-out,
  states → cup by `ball_location`): real lifts seen / unseen 0.31 / 0.33 (chance 0.33). Note the 24 states are not
  balanced over cups (left 8, middle 6, right 4, floor 6), so a uniform state belief already leans left.
- *World model* `sg04s_sd3fm_pstates_s0`: recipe of `sg04s_sd3fm_pbpost_s0` (60k × 128, AdaLN), memory =
  $\log\max(\operatorname{softmax}(z_t), 10^{-3})$, 24-d (`smt_z/pstates_qwen24_s0`; not padded to 512: zeros add
  nothing to AdaLN's input MLP, and the disk had 2.3 GB free). 4090, 51 min.
- *Results* (exact find = all 3 cups right, "ball here" iff ≥ 8 of 16 rollouts show it, averaged over episodes):

| World model | Memory | eval v2 seen (109) | eval v2 unseen (58) | real lifts seen (452) / unseen (87) |
|---|---|---|---|---|
| $P_\text{ctx}$ `sg04s_sd3fm_h8f16_s0` (60k) | none | 0.10 (all 167) | | 0.18 / 0.17 |
| $P_\text{txt}$ `sg04s_sd3fm_ptxt_s0` | student event log | 0.14 | 0.03 | – |
| **$P_\text{states}$** `sg04s_sd3fm_pstates_s0` | carried $z$ fitted to Qwen's belief | **0.10** | **0.09** | **0.16 / 0.16** |
| carried $b$ `sg04s_sd3fm_pbpost_s0` | carried 8-d $b$ ([CARRIED_B.md](CARRIED_B.md)) | 0.97 | 0.86 | 0.81 / 0.78 |

$P_\text{states}$ with Qwen's face-value belief is at the memoryless floor ($P_\text{ctx}$), as expected: the belief
it copies carries no ball information.

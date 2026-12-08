# Carried-belief memory for action policies: the method

Status 2026-12-08. The recipe is built and checked on RMBench press_button; the closed-loop policy result is pending
(§8). Worked details, failed variants and every run: [PRESS_BUTTON.md](PRESS_BUTTON.md).

## 1. Problem

An imitation policy sees the current observation (and, in Diffusion Policy, the last 3). Some tasks need things that
happened earlier and are no longer visible: how many times a button was already pressed, which number was on a card
that the arm now covers, where an object was before it was hidden. The policy needs a **memory**: a short vector m_t
that summarises the episode so far and is updated online, one frame at a time.

Constraints we hold ourselves to (so the method transfers to other tasks):
- **No labels.** The memory is learned only from demonstrations (observations and actions). Task-state labels are
  used only to probe and diagnose, never to train or choose.
- **Few demos.** RMBench gives 50 demos per task. Anything that can memorise 50 episodes will.
- **Policy unchanged.** The memory is one extra low-dimensional input to an existing policy (XPolicyLab Diffusion
  Policy as shipped), next to its own image and joint-state inputs.
- **Every choice made by one label-free rule on held-out demos**, then scored once on a separate test set and in the
  simulator.

## 2. Notation

| symbol | meaning |
|---|---|
| o_t | observation at frame t: 4 camera images (DINOv2 ViT-S/14 patch features, 2×2-pooled to an 8×8 grid per camera) + 14 joint angles |
| a_t | action at frame t (14 joint targets) |
| H_t | history: o_0..o_t and a_0..a_{t−1} |
| m_t | memory: a 128-d Gaussian sample from q(m_t \| H_t) = N(μ_t, σ_t²), computed by the teacher |
| μ_t | centre of that Gaussian ("belief centre"); used wherever a deterministic memory is needed |
| e_t | the rate-limited view of one frame: a 32-d Gaussian code e_t ~ q(e \| o_t) |
| F | the future actions the decoder predicts (§3.3) |
| b_t | carried memory: the GRU updater's online copy of μ_t (§5) |
| λ | weight on the memory's rate (KL of q(m\|H) to N(0, I)) |
| β_v | weight on the view's rate (KL of q(e\|o) to N(0, I)) |
| KL(q ‖ N(0, I)) | Kullback–Leibler divergence to a standard normal, in nats; it upper-bounds the mutual information between the code and its input, i.e. how many nats of the input the code can carry |

## 3. Step 1: learn what to remember (memory pretraining)

### 3.1 Networks

- **Frame encoder (PatchMLP).** Every pooled patch → 16 numbers (one shared linear map). The 4 × 64 × 16 grid is
  flattened in place, with no pooling, so small details such as digits on a card survive. Joint angles are
  appended, then a 3-layer MLP → 128-d.
- **Rate-limited view.** The encoder output goes to a 32-d Gaussian code e_t, with mean and log-variance from a linear
  layer, and then back up to 128-d. The KL cost is β_v · KL(q(e | o_t) ‖ N(0, I)) per frame.
- **Teacher (memory).** A causal transformer (2 layers, 128-d, 4 heads) over the interleaved sequence
  [e_0, a_0, e_1, a_1, …]. Its output at frame t is the memory q(m_t | H_t): μ_t = gain · RMSNorm(r_t), and
  log σ_t² comes from a small head. **The teacher reads the same rate-limited codes e_t as the decoder**
  ("shared view", §3.4).
- **Action decoder F.** A causal transformer with tokens [m_t, e_t, e_{t+1}, …]. Its output at slot j predicts the
  next H = 48 actions a_{t+j}..a_{t+j+47}.
  - Slot j sees m_t and the observations from t to t+j only.
  - Positions count the time since t, never absolute time.
  - Slot 0 is the one-step policy "actions given memory and current frame".

### 3.2 Objective

  maximise  I(M_t; F | O_{t+1:})  −  λ · I(M_t; H_t)  −  β_v · I(E; O)

- The first term asks the memory to carry what the future actions need beyond what the future observations
  already show.
  - Its practical form is the decoder's MSE over all slots, on standardised actions.
  - The memory gets no credit for things the decoder can see for itself in later frames.
- The second term asks the memory to carry as little of the history as possible. Its bound is
  KL(q(m | H) ‖ N(0, I)).
- The third term limits how much any single frame can tell the decoder or the teacher. Its bound is the view KL.
- A uniformity term on μ_t keeps the memory from collapsing early on. Its weight is 0.1 during R0, then fades to 0
  over the first 5k steps of the anneal.

Batches contain 4 whole episodes with 8 random anchor frames t each.

### 3.3 Why the decoder predicts *future actions given the observations in between*

The policy needs the memory only for what it cannot see. Conditioning each slot on the observations up to t+j means
that facts which become visible later (a button lights up, the arm reaches a pose) are not pushed into m_t. What is
left for m_t is the hidden state: the count, the covered digits.

### 3.4 Two rules that were needed, both task-agnostic

1. **Every per-frame input must be rate-limited, including the teacher's.** With 50 demos, a network that reads a
   full frame can recognise which demo and which time step it is in ("fingerprinting"), and then recall the demo's
   next actions without any memory.
   - The decoder fingerprinted when it read full frames. Input noise did not stop it.
   - Once only the decoder's view was limited, the teacher fingerprinted instead.
   - Only when both read the same 32-d code e_t did the memory start to matter on held-out demos.
   - The rate β_v is one knob, chosen by the rule in §4. It needs no knowledge of which pixels matter.
2. **The decoder's horizon H must span the time over which the hidden state changes the actions.**
   - In press_button the arm holds still for about 27 frames after a non-final press and moves away after the final
     one. With H = 16, even a perfect, privileged count was ignored, because the difference lies beyond 16 steps.
   - With H = 48, about one press cycle, the true count is used. For a new task, H should cover one "decision cycle";
     this can be checked with the privileged-memory diagnostic (§7).

## 4. Step 2: choose the two rates (label-free)

One rule throughout: **pick the checkpoint with the lowest policy loss on the validation demos**, using the model's
own memory. The loss is slot 0, all frames. The validation demos are 20 fresh expert demos, never trained on.

1. **View rate β_v.**
   - Train with a deterministic memory (R0).
   - Anneal β_v: 0 for 2k steps, then 3·10⁻⁸ × 1.25 every 500 steps. Save a checkpoint every 2k steps.
   - Pick by the rule, then hold β_v fixed.
   - press_button: pb_r0h48sv_s0, ckpt 20000, β_v 7.4·10⁻⁵.
2. **Calibration.**
   - σ₀ is the largest isotropic noise on μ that raises the decoder loss by less than 1%.
   - λ₀ is the weight at which λ₀ · KL(σ₀) equals 1% of the action loss.
   - press_button: σ₀ = 0.3, λ₀ = 1.3·10⁻⁷.
3. **Memory rate λ (KL anneal in stairs).**
   - Start from the chosen checkpoint, now with a Gaussian memory.
   - For 5k steps, train with the decoder learning; then freeze it and train a small adapter instead. Settle for 1k
     steps.
   - Then run 24 stages of 1000 steps, with λ × 1.5 per stage, saving each stage.
   - Pick the stage by the rule.
   - press_button: the memory KL went from 160 to 0.3 nats; stage 09 was picked, at about 10 nats.

## 5. Step 3: carry the memory online (DMT)

The teacher re-reads the whole history at every step, which is too slow for control and cannot run on unbounded
episodes. A recurrent updater learns to carry the chosen stage's μ_t frame by frame:

  b_t = s · GRUCell([g(o_{t−2}), g(o_{t−1}), g(o_t), a_{t−1}], b_{t−1} / s)

- g is its own PatchMLP. The fixed per-dimension bound s is 1.5 × the largest |μ|, which keeps b bounded.
- Training is DMT (DAgger Memory Training):
  - the GRU is unrolled on its own outputs over 3 random episodes stitched back to back;
  - its state carries across the joins, so it learns to overwrite an old episode;
  - the loss is the MSE to μ_t;
  - 5k steps, batch 8, learning rate 1e-3.
- press_button: carry error 0.6% of the target variance. The decoder's loss with b is 0.00753, versus 0.00759 with
  the teacher's μ.

## 6. Step 4: the policy

The regression decoder trains the memory; it is **not** the policy. Run as a policy it hovers: its MSE averages
"wait" and "press now". The policy is XPolicyLab Diffusion Policy, unchanged:
- head camera 240×320 through ResNet-18, plus the 14 joint states;
- 3 observation steps, horizon 8, 6 actions executed;
- DDPM with 100 steps, AdamW 1e-4, EMA.

The memory enters as one extra low-dimensional observation, mem_t, normalised like the joint states. Training uses
all 50 demos with no validation split, for 100k update steps.

Two ways to feed it:
- **Version 1, frozen carried memory.** Cache b_t of the DMT updater on the 50 demos and train DP on it. At test time
  the GRU runs one step per frame.
- **Version 2, IMPRINT-style fine-tune.** Start from the chosen stage's encoder. Train it end to end with the DP loss.
  Keep an EMA copy (0.999) and use that copy at test time.
- **If version 2 scores below 50% in the simulator** (pre-declared): freeze its fine-tuned encoder, run DMT on it, and
  evaluate the same DP head fed the carried b_t. This gives the fine-tuned memory a constant-cost online form.

The only change to DP's data loader is that a batch is 8 episodes × 16 windows instead of 128 windows drawn freely.
The encoder has to see whole episodes. All arms use the same loader.

## 7. Checks that the memory works (used on every task)

- **Swap test** (needs no labels). Compare the policy loss with the own memory against:
  - another episode's memory at the same t or at a random t;
  - the own memory from one decision cycle earlier;
  - the dataset-mean memory.

  Report it over all frames and at the "decision" frames, where the hidden state decides the next move. If the memory
  is used and generalises, every swap must hurt on **held-out** demos.
- **Privileged-memory diagnostic** (labels, diagnosis only). Replace m_t with an embedding of the true task state.
  If even this is ignored, the decoder setup is wrong (for example H too short, §3.4), not the memory.
- **Probes** (labels, diagnosis only). Linear probes and 5-nearest-neighbour classifiers, fitted on the 50 training
  demos and scored on the held-out demos. Compare against the same probe on the current frame alone.

## 8. Evidence so far (press_button)

**Task.** Press the left button n1 times and the middle button n2 times, then press confirm. Nothing in a frame tells
which press the arm is on, and the arm covers the cards while pressing. The published Mem-0 policy scores 2%.

**Final test.** 20 fresh demos, seeds 5000–5019, scored once. The table gives the slot-0 loss of the stage 09
teacher, over all frames / at decision frames:

| memory | own | other episode, same t | other episode, random t | own, 49 frames earlier | mean |
|---|---|---|---|---|---|
| loss | 0.0226 / **0.059** | 0.0525 / 0.142 | 0.0839 / 0.146 | 0.0509 / 0.151 | 0.0620 / 0.151 |

(MSE of the 48 standardised future actions, averaged over the 14 action dimensions and the horizon, then over frames.)

- **The memory is used and generalises.** Every swap is 2.4–2.6× worse at decision frames, and the memory from one
  press earlier is as bad as the mean memory, so it tracks progress. Before the two rules in §3.4, no variant showed
  any gap on held-out demos.
- **The count is not cleanly readable.**
  - Linear probes, majority-class baseline in brackets:
    - presses left on the middle button: 0.51 (0.22);
    - presses done on the left button: 0.52 (0.22);
    - card n1: 0.32 (0.09).
  - In a t-SNE of the carried b_t on the test demos, the 5-nearest-neighbour accuracy of "presses left" is
    0.47, the same as the current frame alone (0.47; majority 0.27).
  - So the memory separates the buttons and tracks progress in a way the decoder can use, but not as a clean
    counter ([figure](../figures/press_button/tsne_carried_b.png), [numbers](../figures/press_button/tsne_carried_b.json)).
- **Closed loop: pending.**
  - DP version 2 (dp_imprint_s0) is training. It finishes 2026-12-08 at about 17:30.
  - Then come 30 simulator seeds under the official protocol: seeds from 100000, step limit 1500.
  - Then the pre-declared DMT fallback.

## 9. Open risks

- **The fine-tune has no rate terms.** In version 2, the encoder is trained only by the DP loss, with no β_v and no λ.
  It could drift back towards fingerprinting the 50 demos. The EMA slows this but does not prevent it. Version 1,
  with its frozen memory, does not have this risk.
- **Weak count.** If closed-loop success is limited by the count, the swap test shows the memory helps but the
  probes say it is only about half right. The next step would be to find what the memory encodes instead (for
  example time since the last press) before changing the objective.
- **Cost.** One DP step with the memory encoder over the history takes about 0.75 s on a 3060 Ti. An episode that
  reaches the 1500-step limit takes about 19 minutes.

## 10. Code

| step | script | output |
|---|---|---|
| DINO caches | `scripts/pb_testset.py`, existing caches `data/rmbench/pb50_dino`, `pbtest_dino`, `pbfinal_dino` | |
| 1–2 memory, view anneal, calibration, KL anneal | `scripts/pb_mem.py train / calib` (`--horizon 48 --view-bottleneck 32 --shared-view`), model `src/rmbench_mem/pb_model.py` | `outputs/pb_mem/<run>/` |
| stage pick, swap test | `scripts/pb_diag.py` | `select_stage.json`, `stage_*.diag_*.json` |
| privileged diagnostic | `scripts/pb_oracle.py` | `outputs/pb_mem/oracle_*/` |
| 3 DMT | `scripts/pb_dmt.py --run <run> --stage <k>` | `dmt_<k>/updater.pt` |
| probes, t-SNE | `scripts/pb_probe.py`, `scripts/pb_tsne.py` | `probe_*.json`, `figures/press_button/` |
| 4 DP + memory | `scripts/dp_cache.py`, `scripts/dp_mem_train.py --arm none / carried / imprint`, `scripts/dp_mem_eval.py`, `scripts/dp_export_encoder.py` | `outputs/pb_dp/<run>/` |
| chains | `scripts/pb_chain3.sh` (memory), `scripts/dp_chain.sh` (DP eval + fallback) | `outputs/pb_mem/chain3.log`, `outputs/pb_dp/chain.log` |

# RMBench press_button: carried-belief memory

Started 2026-12-07, after observe_and_pickup was paused ([RMBENCH_PAUSE.md](RMBENCH_PAUSE.md)).

## 1. The task

Two number cards sit on the table: left n1 in 1–9 and right n2 in 1..(10 − n1). The robot presses the left button n1
times, then the middle button n2 times, then the right (confirm) button once. Success means exactly n1 and n2
registered presses and the confirm pressed (`envs/press_button.py`). The step limit is 1500 `take_action` calls.
Mem-0 scores **2 %** on 100 episodes (HF card `qiuly/Mem-0-mn-RMBench`, per-task model trained on the 50 demos).

Why it is a memory task:
- The cards, buttons and camera are at fixed positions. Only the two digits change, so there are 45 possible
  (n1, n2) pairs.
- After every press the button resets and the arm returns to the same pose. In episode 2, the frames at the top of
  presses 1 to 5 differ by at most 0.0016 rad in the joints. Nothing in the frame tells which press this is.
- The arm covers the left card while pressing the left button, and covers both cards while pressing the middle
  button (figures/press_button/). So the number must be remembered as well as the count.

## 2. Data

- **Training:** the 50 released `demo_clean` demos (seeds 0–49). Episodes are 283–629 frames long (median 528, 26,302
  frames in total). They cover 28 of the 45 pairs.
  - n1 = 1–9 appear in 7, 5, 4, 5, 9, 6, 4, 4 and 6 demos.
  - n2 = 1–9 appear in 19, 5, 6, 7, 7, 1, 3, 1 and 1 demos.
- **Replay check:** the first 12 demos were replayed under the eval rules and all 12 are good; then the check was
  stopped (user).
- **Labels (probes only, never training):** from the released language annotations.
  - Each press is three segments (approach, down, up).
  - The sim registers the press 7 steps into the down segment (99 of 105 presses; the other 6 at 6 steps).
- **Validation:** 20 fresh demos from the stock collector, seeds 4000–4019 (`scripts/pb_testset.py`; files still
  named `pbtest_*`). Never trained on. Every choice (view rate, memory stage) is made here.
- **Final test:** 20 more fresh demos, seeds 5000–5019 (`pb_testset.py --glob 'pbF_s5*' --name pbfinal`). Scored once,
  after all choices are fixed. The sim eval (seeds ≥ 100000) is the other untouched score.
- **Caches:** `data/rmbench/pb50_dino`, `pbtest_dino`, `pbfinal_dino`. DINOv2 ViT-S/14 at 224 px, all 4 cameras.

## 3. Method

- **H_t:** o_0..o_t (4 cameras + proprio) and a_0..a_{t−1}.
- **Frame encoder (PatchMLP):** every 2×2-pooled DINO patch (8×8 grid per camera) goes to 16 numbers. The grid is
  flattened in place, without pooling, so the digits survive. Proprio is appended, then an MLP.
- **M_t:** a Gaussian q(m_t | H_t) = N(μ_t, σ_t²) from a causal transformer over [f(o_0), a_0, f(o_1), …].
- **F:** future actions given the observations in between. Slot j of a causal decoder reads m_t and o_t..o_{t+j} and
  predicts a_{t+j..t+j+15}. Slot 0 is the policy.
- **Objective:** max I(M_t; F | O_{t+1:}) − λ·I(M_t; H_t), with KL(q ‖ N(0,I)) as the bound.
  - λ is annealed in stairs: R0 deterministic, then calibration, then 16 stages × 1500 steps with λ doubling.
  - The decoder is frozen after 5k steps; an adapter is used.
- **DMT:** a GRU cell b_t = s·GRUCell([g(o_{t−2}), g(o_{t−1}), g(o_t), a_{t−1}], b_{t−1}/s), trained to match μ_t of a
  chosen stage over 3 stitched episodes.
- **Probes:** linear probes on μ_t and b_t, fitted on the 50 demos and scored on the 20 test demos. Targets:
  - r: presses left on the current button (3 → 2 → 1 → 0);
  - c1, c2: presses done so far;
  - n1, n2: the card numbers.

  Scores are split by phase and reported at the decision frames (the end of each press's "up" segment).
- **Eval:** `scripts/pb_eval.py` runs the official protocol.
  - Seeds from 100000; the expert check comes first; step limit 1500.
  - Arms: dmt (carried b), frozen (b after the first frame, a memoryless control), teacher (μ over the full
    history).

## 4. What failed: the decoder memorises the 50 demos

With 50 demos, a decoder that sees full frames can identify the (episode, time) from o_t alone and recall the demo's
next actions. It then needs no memory, M carries nothing useful, and the KL anneal would delete it.

Diagnostic (`scripts/pb_diag.py`): the policy loss (slot 0, MSE of the 16 standardised future actions, mean over
action dims and horizon, then over frames) with the run's own memory and with swapped memories. If the memory is used,
swapping it must hurt. "decision" = the ±2 frames around the end of each press (where the count decides the next
move); "rest" = all other frames.

| run | decoder view | set | own (decision) | other episode, same t | mean memory | own (rest) |
|---|---|---|---|---|---|---|
| pb_r0_s0 | full frames | validation | 0.0154 | 0.0154 | 0.0154 | 0.00091 |
| pb_r0n_s0 | frames + noise σ 0.5 | training | 0.0003 | 0.0003 | 0.0003 | 0.00031 |
| pb_r0n_s0 | frames + noise σ 0.5 | validation | 0.0142 | 0.0141 | 0.0142 | 0.00097 |

On the training demos the decision frames are predicted perfectly with any memory; on validation they are 50× worse,
again with any memory. Input noise does not stop it. (A proprio-only decoder, pb_r0p_s0, was tried and dropped: the
decoder must see the observations, which tell it e.g. that a press already happened.)

Fingerprint test (`scripts/pb_fingerprint.py`, [fingerprint.json](../outputs/pb_probe/fingerprint.json)): a 2-layer
MLP on one frame (k PCA components per camera + proprio) predicts the count c during presses, which is not in a single
frame. Accuracy, train / validation:

| frame view | count c | card n1 |
|---|---|---|
| PCA 128 / camera | 1.00 / 0.72 | 1.00 / 1.00 |
| PCA 64 / camera | 1.00 / 0.68 | 1.00 / 0.99 |
| PCA 16 / camera + noise 1.0 | 0.59 / 0.50 | 0.96 / 0.82 |
| PCA 4 / camera | 0.56 / 0.44 | 0.72 / 0.52 |

A rich frame lets a net memorise the count on 50 demos; a low-rate view cannot, but still reads the cards.

## 5. Fix: rate-limit the decoder's view too

The memory is rate-limited (min I(M; H), KL bound). The same tool is applied to the decoder's per-frame view: each
frame is encoded to a 32-d Gaussian code e_t ~ q(e | o_t), with the penalty β_v · KL(q(e | o_t) ‖ N(0, I)), an upper
bound on I(E; O). The decoder reads e_t in place of the full frame. It still sees every observation, but cannot store
enough bits per frame to fingerprint an episode.

This is task-agnostic: it needs no labels, no knowledge of which features matter, and the same two knobs (view rate,
memory rate) exist for every task. It is the same failure as on observe_and_pickup (the current frame identifies the
episode, so the heads memorise; [RMBENCH_PAUSE.md](RMBENCH_PAUSE.md)).

Both rates are chosen by one label-free rule: **the lowest policy loss (slot 0, all frames, own memory) on the
validation demos.** Labels are used only by the probes; the final test set and the sim eval are scored once.

1. **View rate.** R0 (deterministic memory, 26k steps) with β_v annealed: 0 for 2k steps, then 3·10⁻⁸ × 1.25 every
   500 steps. A checkpoint every 2k steps; pick the best on validation; its β_v is then held fixed.
2. **Memory rate.** Calibration from that checkpoint, then the KL anneal with smaller steps than before: λ × 1.5 every
   1000 steps, 24 stages. Pick the stage with the lowest validation policy loss.
3. **DMT** (GRU, 3 stitched episodes) on that stage; probes on b.
4. **Sim eval**, official protocol, 50 seeds each: dmt (carried b), frozen (b₀, memoryless), teacher (μ over the
   full history).

Chain: `scripts/pb_chain2.sh` (log `outputs/pb_mem/chain2.log`). The final-test collectors are paused (SIGSTOP)
during training because RT rendering on the same GPU slowed training 40×; they resume at the sim phase.

### 5.1 Result of the pre-declared chain (2026-12-08) and an oracle check

- The view rate picked by the rule was ckpt_10000 of pb_r0v_s0 (β_v 8.5·10⁻⁷, ~90 nats per frame). Calibration there
  tolerated σ = 1.5 on the memory, and through the anneal (pb_klv_s0) the training-set policy loss with the own memory
  equalled the loss with another episode's: the memory was unused. The chain was stopped before DMT and the sim eval.
- Validation decision loss never moved with the memory at any view rate
  ([select_view.json](../outputs/pb_mem/pb_r0v_s0/select_view.json)).

**Oracle diagnostic** (`scripts/pb_oracle.py`; labels used only here). Same decoder, but m_t = an embedding of the
true task state (r, n1, n2, c1, c2, phase). "count swap" = r, c1, c2 taken from another frame of the same episode and
phase. Validation (seeds 4000–4019), slot-0 loss, all frames / decision frames:

| horizon H | view β_v | own | count swap | other episode, random t | mean memory |
|---|---|---|---|---|---|
| 16 | 8.5·10⁻⁷ | 0.0020 / 0.0133 | 0.0020 / 0.0132 | 0.0257 / 0.0138 | 0.0218 / 0.0138 |
| 16 | 4·10⁻⁵ | 0.0029 / 0.0154 | 0.0029 / 0.0152 | 0.0759 / 0.0631 | 0.0635 / 0.0163 |
| 16 | 10⁻³ | 0.0093 / 0.0086 | 0.0121 / 0.0150 | 0.4548 / 0.2871 | 0.1165 / 0.0592 |
| **48** | 8.5·10⁻⁷ | **0.0041 / 0.0025** | 0.0131 / 0.0025 | 0.1093 / 0.2998 | 0.0655 / **0.2535** |

(Loss = MSE of the H standardised future actions, mean over the 14 dims and H, then over frames. Files:
outputs/pb_mem/oracle_v16, oracle_v48, oracle_b4e5, oracle_b1e3.)

With H = 16 even a perfect count is ignored at the decision frames: after a non-final press the arm holds still for
27 frames, after the final press it moves, and most of that difference lies beyond 16 steps, so the decoder does as
well by fingerprinting the training frame. With H = 48 (≈ one press cycle, 49 frames) the true count is used and
generalises (decision loss 0.0025 vs 0.25 with the mean memory). General rule: **the decoder's horizon must span the
time over which the hidden state changes the actions.** The policy still executes 8 actions per chunk.

**Learned memory at H = 48** (pb_r0h48v_s0, β_v annealed as before): validation decision loss own 0.070 vs mean
memory 0.073 at the end; linear probes on μ (fit on the 50 demos, scored on validation) are at chance for r (left
0.21, middle 0.25; majority 0.23). The decoder now wants the count, but the teacher does not learn one that
generalises. Two single changes are being tested (2026-12-08): the teacher without its absolute time embedding (no
clock, so (episode, t) codes are harder; pb_r0h48nt_s0), and the teacher reading the decoder's rate-limited frame codes
(every per-frame input rate-limited; pb_r0h48sv_s0).

### 5.2 Every per-frame input rate-limited: the memory learns a count that generalises (2026-12-08)

Validation, slot-0 loss over all frames / at the decision frames, H = 48, view β_v annealed. "own" = the run's
memory; "rand t" = another episode's memory at a random time; "49 earlier" = the own memory one press earlier;
"mean" = the dataset-mean memory.

| run | ckpt | own | rand t | 49 earlier (dec.) | mean |
|---|---|---|---|---|---|
| pb_r0h48v_s0 (teacher reads full frames) | 20000 | 0.0260 / 0.074 | 0.0267 / 0.075 | 0.076 | 0.0266 / 0.077 |
| pb_r0h48nt_s0 (+ no time embedding) | 22000 | 0.0281 / 0.095 | 0.0284 / 0.094 | 0.095 | 0.0281 / 0.096 |
| **pb_r0h48sv_s0 (teacher reads the rate-limited view)** | 20000 | **0.0233 / 0.056** | 0.0977 / 0.201 | 0.164 | 0.0633 / 0.176 |

Only when the teacher's frame input goes through the same rate-limited code as the decoder's does the memory matter
on held-out demos (and swapping in the memory from one press earlier hurts: it tracks progress). It also has the
lowest validation policy loss of all H = 48 checkpoints, so the label-free rule picks it (ckpt_20000, β_v 7.4·10⁻⁵).
The same principle as §5: no per-frame input may carry enough to fingerprint one of 50 demos.

Linear probes on μ (fit on the 50 demos, accuracy on validation; majority baseline in brackets) at ckpt_20000:
c1 during the left presses 0.70 (0.17), r during the middle presses 0.44 (0.23), c2 overall 0.84 (0.61); n1 0.33
(0.17). Far from perfect, but no earlier memory was above chance. Calibration at this checkpoint tolerates σ 0.3 (it
was 1.5 when the memory was unused).

Next (`scripts/pb_chain3.sh`, log outputs/pb_mem/chain3.log): memory KL anneal (pb_klh48sv_s0, λ × 1.5 every 1000
steps, 24 stages), stage pick by the same validation rule, probes, DMT, then the final test set and the sim eval
(dmt and frozen arms 30 seeds each, teacher 20; ~0.4 s per sim step).

### 5.3 Anneal, DMT and the final test set (2026-12-08)

- **Anneal** (pb_klh48sv_s0): KL of the memory 160 → 0.3 nats over 24 stages. The memory stays necessary on the
  training demos throughout: the slot-0 loss with another episode's memory is 4–9× the own one.
- **Stage pick** (validation rule): stage 09, KL ≈ 10 nats
  ([select_stage.json](../outputs/pb_mem/pb_klh48sv_s0/select_stage.json)).
- **DMT** (GRU, 3 stitched episodes, 5000 steps, 2.4 h): it carries μ with relative MSE 0.6 % of the target variance.
  Training-set policy loss with carried b is 0.00753, with the teacher μ 0.00759
  ([eval.json](../outputs/pb_mem/pb_klh48sv_s0/dmt_09/eval.json)).
- **Final test** (20 fresh demos, seeds 5000–5019, scored once). Slot-0 loss over all frames / at the decision
  frames, stage 09 teacher μ:

| memory | own | other episode, same t | other episode, random t | own 49 frames earlier | mean |
|---|---|---|---|---|---|
| final test | 0.0226 / 0.059 | 0.0525 / 0.142 | 0.0839 / 0.146 | 0.0509 / 0.151 | 0.0620 / 0.151 |

  Linear probes, fitted on the 50 demos and scored on the final test (majority baseline in brackets):

  | probe | μ (teacher) | b (carried, DMT) |
  |---|---|---|
  | r, middle presses | 0.51 (0.22) | 0.50 |
  | c1, left presses | 0.52 (0.22) | 0.45 |
  | c2, all frames | 0.82 (0.59) | 0.82 |
  | n1, all frames | 0.32 (0.09) | 0.33 |

  Files: [probe_final.json](../outputs/pb_mem/pb_klh48sv_s0/probe_final.json),
  [probe_dmt_09_final.json](../outputs/pb_mem/pb_klh48sv_s0/probe_dmt_09_final.json).
  The final test reproduces validation. The memory is used and carried, but a linear readout of the count is only
  about half right.

### 5.4 Policy: Diffusion Policy with the memory (2026-12-08)

The regression decoder is only the training signal for the memory; it is not the policy. (Run as a policy it scored
0/20 in the sim with the teacher memory: it hovers over the left button, averaging "wait" and "press now";
[video](../outputs/pb_mem/eval_debug/sv/dmt_seed100000_n1-3.mp4).)

The policy is XPolicyLab's Diffusion Policy as shipped (`submodules/rmbench/XPolicyLab/policy/DP`: head camera
240×320 via ResNet-18, agent_pos = 14 joint states, 3 obs steps, horizon 8, 6 actions executed, DDPM 100 steps,
AdamW 1e-4, EMA) with one extra low-dim observation `mem`, trained on all 50 demos (no validation split), 100k update
steps (user). `scripts/dp_mem_train.py`, eval `scripts/dp_mem_eval.py` (official protocol via pb_eval.run_eval).

| arm | mem | status |
|---|---|---|
| dp_imprint_s0 | μ_t of the memory encoder (stage 09 teacher, shared rate-limited view), fine-tuned end to end with the DP loss; EMA 0.999 copy used at eval (IMPRINT style) | training 2026-12-08 (~9.3 h) |
| dp_carried_s0 | carried b_t of the frozen DMT updater, cached on the demos | queued |
| dp_none_s0 | none (DP as is) | queued |

Only change to DP's loader, shared by all arms: a batch is 8 episodes × 16 windows (the encoder runs over whole
episodes), not 128 windows drawn from all episodes.

## 6. Runs

Code: `src/rmbench_mem/pb_model.py`, `scripts/pb_mem.py`, `pb_dmt.py`, `pb_probe.py`, `pb_diag.py`,
`pb_frame_probe.py`, `pb_fingerprint.py`, `pb_eval.py`. Outputs are in `outputs/pb_mem/`.

| run | what | status |
|---|---|---|
| pb_r0_s0 | deterministic memory, full-frame decoder, 20k steps | done; decoder memorises (§4) |
| pb_kl_s0 | KL anneal from pb_r0_s0 | stopped (memory unused) |
| pb_r0p_s0 | proprio-only decoder | dropped (user: decoder must see observations) |
| pb_r0n_s0 | decoder input noise σ 0.5 | done; still memorises (§4) |
| pb_r0v_s0 | rate-limited decoder view, β_v annealed, 26k steps | done |
| pb_klv_s0 | memory KL anneal from the chosen pb_r0v_s0 checkpoint | done; memory unused, chain stopped (§5.1) |
| oracle_* | privileged-memory decoder, diagnostic | done (§5.1) |
| pb_r0h48v_s0 | as pb_r0v_s0 with H = 48 | done; no count on validation |
| pb_r0h48nt_s0 | H = 48, teacher without time embedding | done; no gain (§5.2) |
| pb_r0h48sv_s0 | H = 48, teacher reads the rate-limited view | done; memory generalises (§5.2), picked ckpt_20000 |
| pb_klh48sv_s0 | memory KL anneal from pb_r0h48sv_s0 ckpt_20000 | done; stage 09 + DMT (§5.3); sim eval §5.4 |

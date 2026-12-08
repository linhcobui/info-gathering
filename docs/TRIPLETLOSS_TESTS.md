# Tests for the SMT memory: finding them ($g$) and using them (VLM-judged triplet loss)

**Status (2026-11-19).**
- **Finding tests (§2): works on the shell game 0–4.** It was done with P_z→future as the memory model. Redoing it
  with **P_z→future + reward** (the new reference, user 2026-11-19) is not run yet.
- **Using them (§3–§6): proposal, nothing built or run.** It's a new stage-1 objective for the SMT memory of the SD3
  flow WM (smt-objectives skill; [ABLATIONS.md](ABLATIONS.md) §11).

This doc replaces `SAMPLING_TESTS.md` (deleted 2026-11-19). It's for SATOR (Notion
[Methodology](https://app.notion.com/p/41685424e8b280bb9e4bc18ae13077f4), steps 3–4).

## 0. The idea

1. **Find tests with a predictor.** $g$ predicts, from the recent window and the actions only, when the memory model
   (P_z→future + reward) will **often** predict the real future better than the window model P_ctx. These are moments
   where the past matters. $g$ has high recall and good precision on cup lifts (§2).
2. **Verify them with a VLM.** Is this a moment where something hidden acts on what we see (§2.4)?
3. **Pair them with the VLM.** For two tests: is the same action taken? If so, did it lead to the same observable
   outcome (positive pair) or a different one (negative pair)? How confident is the VLM? (§4)
4. **Train with a triplet loss.** The memory $z$ just before a test must be closer to a positive's memory than to a
   negative's, by a margin set by the VLM's confidence (§6).

## 1. Symbols

| Symbol | Meaning |
|---|---|
| $x_t$ | SD3-VAE latent of frame $t$ (16 × 8 × 8), 20 fps |
| $a_t$ | action taken at frame $t$; it produces $x_{t+1}$. Shell game: 3 lift bits, one per cup, `[0,0,0]` = rest |
| $q = (a_{t_q:\text{end}-1},\ x_{t_q+1:\text{end}})$ | a **test**: from the first frame $g$ flags to 16 frames after its last flag (§2.3) |
| $t_q$ | the frame just before the first flagged frame; the history ends here |
| $z_q$ | the SMT teacher memory at $t_q$, over frames $0..t_q$ of that episode only (one 512-d token) |
| $d(q, q')$ | $\lVert \hat z_q - \hat z_{q'} \rVert^2$, with $\hat z = z / \lVert z \rVert$: squared distance between two memories on the unit sphere. It runs from 0 to 4; two orthogonal memories are 2 apart |
| $\Delta$ | P_ctx's error minus the memory model's error on the **real** future (§2.1) |
| $\lambda$ | the threshold for a "large" $\Delta$ |
| $g$ | the predictor: from P_ctx's inputs only, the chance that $\Delta > \lambda$ |
| $(q_a, q_p, q_n)$ | a triplet: anchor, positive (same action, same outcome) and negative (same action, different outcome) |
| $c_+,\ c_-$ | the VLM's confidence, in $[0, 1]$, that a pair is positive or negative (§4.3) |
| $m$ | the triplet margin, set from the confidences (§6.2) |
| $\beta$ | the weight of the triplet loss in the stage-1 total |

## 2. Finding tests

### 2.1 The predictor $g$ (2026-11-18, with P_z→future)

**Label.** $\Delta[s, j]$ = P_ctx error − memory-model error at frame $s+j$ of the chunk that starts at $s$.
- The error is the 2-norm over the 1,024 SD3 latent numbers of (prediction − real frame).
- It's averaged over 4 noise draws, and both models use the **same draws**, so sampling noise cancels.
- Models: P_ctx = `sg04s_sd3fm_h8f16_s0`, memory model = `sg04s_sd3fm_psmt_s0`.
- Files: `outputs/error_classifier_sg/{ctx,future}_errors.npz` (`scripts/ctx_error_labels_sg.py`).

**$g$.**
- Inputs: exactly what P_ctx gets, i.e. 8 context latents, 7 context actions and the 16 target actions.
- Output: for each of the 16 target frames, the chance that $\Delta > \lambda$.
- Trained **without re-weighting positives**, so its output is how often $\Delta > \lambda$ in that kind of
  situation ("sometimes low, often high → fire anyway").
- Data: 800 training episodes with 1–4 swaps; trained on 640, scored on 160 (`scripts/train_error_classifier_sg.py`).
- A frame's score is the **max** over the 16 predictions covering it. The frame fires at or above a threshold.

**Results.** Per frame, on the 160 scoring episodes. The target is end-lift frames, 35 % of scored frames.

| $\lambda$ (percentile of $\Delta$) | Fire at | Lift-frame recall | Frame precision | Lifts caught (≥ 1 frame) | Swap frames fired |
|---|---|---|---|---|---|
| 90th ($\Delta > 1.88$) | 0.3 | 0.59 | 0.65 | 0.92 | 0.13 |
| **75th ($\Delta > 0.01$)** | **0.5** | **0.80** | **0.60** | **1.00** | **0.12** |
| label = P_ctx error alone, 50th | 0.5 | 0.63 | 0.43 | 0.81 | 0.66 |

We use `g_delta_p75_max_fire0.5_cal.pt`. Traces:
[traces_delta_p75_max_fire0.5_cal.png](../outputs/error_classifier_sg/traces_delta_p75_max_fire0.5_cal.png).

**Why $g$ is weak: the label** (2026-11-19). The data has 29,074 chunks (every start frame) × 16 target frames.

| Phase of the target frame | P_ctx error | Memory-model error | $\Delta$ mean | $\Delta$ sd | Share labelled 1 ($\Delta > 0.01$) |
|---|---|---|---|---|---|
| end lift | 1.65 | 1.04 | 0.61 | 1.54 | **0.33** |
| swap | 6.22 | 6.08 | 0.14 | 2.21 | 0.17 |

- Two thirds of lift predictions are labelled 0, and swap $\Delta$ is noise with sd 2.2. The 75th-percentile
  $\lambda$ (0.011) is just "the memory model is better at all".
- The label itself separates lifts from everything else with an AUROC of only 0.59 per prediction, and 0.66 per frame
  (mean over its 16 predictions). $g$ (0.72) already beats it.
- Better label-free versions of the same label, per frame (mean over predictions), lift vs rest / lift vs swap:
  - $\Delta$: 0.66 / 0.70;
  - $\log(\text{err}_\text{ctx} / \text{err}_\text{mem})$: 0.69 / 0.78;
  - $\Delta / (\text{err}_\text{ctx} + \text{err}_\text{mem})$: 0.68 / 0.78.
- Single-frame swap flags come from the **max** over 16 noisy predictions.

**To redo with P_z→future + reward** (`sg04s_sd3fm_preward_s0`, memory `smt_z/sg04s_smt_reward_unif0p1_s0`, already
cached):
- add it as a `--model` choice in `ctx_error_labels_sg.py`, recompute the labels on the same 800 episodes with the same
  noise draws, and retrain $g$;
- caveat: the label is only as good as the memory model on these episodes, which are its training episodes.

### 2.2 When does $g$ fire relative to the lift? (2026-11-19)

Measured on the 160 scoring episodes and their 353 end lifts (`scripts/g_fire_timing_sg.py`). Write $o$ for the
frame where the lift action is issued. The cup is still down at $o$; it rises over $o+1..o+4$, is up over $o+5..o+8$
and comes down over $o+9..o+12$.

**Frame level: $g$ fires right after the action, never before it.**
- Mean $g$ is 0.01 at $o-1$ and at $o$.
- It is 0.71 at $o+1$, peaks at $o+2$ (0.81; the peak for 186 of 353 lifts) and at $o+10$ (0.78; 128 lifts).
- It drops to 0.00 at $o+11$.
- So every lift is one contiguous run of fires, starting at $o+1$.

**Chunk level: $g$ knows a lift is coming from the actions.** The earliest chunk that predicts ≥ 0.5 for a frame of
the lift starts at $s = o-14$ for 156 of 353 lifts, and between $o-14$ and $o-4$ for all of them. That is the first
chunk whose 16 target actions include the lift action. So $g$ decides from the **action input**: the context window
of that chunk starts at $o-22$ and holds nothing about the lift.

### 2.3 The test window (rule: user, 2026-11-19; not conditioned on actions)

1. $g$ flags a frame when its per-frame score is ≥ 0.5. That score is the max over the 16 predictions of the frame.
2. **Each run of flagged frames is one test.**
3. The test **starts at the first flagged frame**.
4. It **ends 16 frames after the last flagged frame** (cut at the episode end).
5. The memory $z$ is read at the frame just before the test, $t_q$ = first flagged frame − 1.
6. Tests are drawn uniformly from the pool of runs.

On a lift, $g$ starts flagging on the first frame the cup rises. So $z$ is read with the cup still down, and the
outcome is never in the memory's input.

**Pool on the 160 scoring episodes** (`scripts/sample_triplet_tests_sg.py`; phases are privileged, for reporting
only). There are 686 runs. The phase is the one at the first flagged frame:

| Phase at first flag | Runs | Run length |
|---|---|---|
| end lift | 356 | median 10 frames; 354 runs ≥ 3 |
| swap | 226 | median 1; 142 single frames, 26 runs ≥ 3 |
| end lowering | 46 | all ≤ 2 |
| start lift | 36 | median 5 |
| start lowering | 22 | all ≤ 2 |

**Review sample** (5 tests, seed 0; `outputs/triplet_tests/review/`):

| Test | What's in it | Read |
|---|---|---|
| 1 | a 1-frame flag mid-swap; the test then runs into a right-cup lift (empty) | swap flag, rescued by the 16 frames |
| 2 | a 2-frame flag mid-swap; then the left cup is lifted (**ball**) | swap flag, rescued |
| 3 | middle cup lifted (empty). The ball was shown under the right cup 12 frames earlier, in the history | **good memory test** |
| 4 | a 1-frame flag mid-swap; three swaps, no lift | junk |
| 5 | left cup lifted (empty), then right (empty), then middle rising with the ball | **good** |

**Optional label-free filter: run length ≥ 3.** It keeps 416 of 686 runs: 354 end lifts (85 %), 36 start lifts and
26 swaps. It removes nearly all single-frame swap flags. The rule doesn't look at the actions.

**What this means for the pairs.** The outcome is set by the memory **plus everything in the test**: any swaps, and
lifts before the last one. So "same action" in Q1 has to mean the **same sequence of actions and visible events over
the whole test**. That's a test in the PSR sense: actions and the observations along the way. Positives are clean but
rarer (§5).

### 2.3b Next label: reward entropy (user, 2026-11-19; plan, not built)

Replace the latent-error $\Delta$ by the reward. The reward is one yes/no number per frame, so each model's reward
prediction is a probability $p$, and its entropy $H(p) = -p\log_2 p - (1-p)\log_2(1-p)$ is exact: no sampling, and no
collapsed samples.

$$
\text{label}(f) \;=\; H\big[p_\text{ctx}(r_f)\big] \;-\; H\big[p_z(r_f)\big]
$$

In words: the window-only model is unsure whether frame $f$ is rewarded, but the memory model is sure.

**Memory side, $p_z$.** The reward head of P_z→future + reward (`sg04s_smt_reward_unif0p1_s0`), one step ahead:
$p_z(r_f \mid z_{f-1}, x_{f-1}, a_{f-1})$.

**Window side, $p_\text{ctx}$.** The P_ctx flow WM has no reward head. Proposed: a small reward classifier on exactly
P_ctx's inputs, $p_\text{ctx}(r_f \mid x_{f-8..f-1}, a_{f-8..f-1})$, trained with BCE. That's a direct, calibrated
probability.

**What to expect:**
- **Swaps:** the reward is surely 0 for both, so the label is 0 there. The swap noise of $\Delta$ disappears.
- **The first rising frame of a lift ($f = o+1$):** the window model is unsure and the memory model sure, so the label
  is high.
- **Later frames:** the ball is already visible in both models' inputs, so the label is 0.
- **Lifts after a hidden start:** neither model can know, so the label is 0. That's correct, because memory can't
  help there.

**Caveat: "predicts reward very well" holds overall, not at the moment that matters.** The head is 0.99 accurate
across all frames, but most frames are trivial. At the reveal frame, where only $z$ can help, it's 0.80, against 0.66
for always guessing the majority and 0.73 with another episode's $z$. The separate-trunk variant
(`sg04s_smt_rewardsep_unif0p1_s0`) was at step 2k when checked.

**Result (2026-11-19), on the 800 label episodes** (41,074 frames, 1,750 reveal frames).
- Scripts: `scripts/train_window_reward_sg.py` (window classifier) and `scripts/reward_entropy_label_sg.py` (label).
- Output: `outputs/reward_entropy_sg/`.

*Window classifier $p_\text{ctx}$:*
- Same CNN + MLP as $g$, BCE with no re-weighting, 12 epochs.
- Trained on 5,656 episodes from 0–6,699 that are not label episodes; model chosen on 297 held-out episodes. It
  never saw the label episodes.
- Calibrated: ECE 0.0005, AUROC 0.999, BCE 0.023.
- At reveal frames it says the prior (mean $p$ 0.34, 0.79 bits), with accuracy 0.667 = the majority rate. At swaps
  its entropy is 0.0006 bits.

*Memory side $p_z$:* accuracy at reveal frames 0.78, overall 0.99.

*The label* is about 0 everywhere except the reveal frame:
- Max on non-reveal frames: 0.010 bits.
- Mean at reveal frames: 0.26 bits ($H_\text{ctx}$ 0.79 − $H_z$ 0.53).
- AUROC reveal vs rest: 0.82. It's capped because many reveals tie at 0.

| Flag threshold (bits) | Flagged frames | Precision (reveal frames) | Reveal recall | $p_z$ right on flagged reveals |
|---|---|---|---|---|
| 0.05 | 732 | 1.00 | 0.42 | 0.89 |
| **0.1** | **592** | **1.00** | **0.34** | **0.95** |
| 0.5 | 462 | 1.00 | 0.26 | 0.99 |

*Which reveals it finds.* By lift number, start shown / hidden, mean label:

| Lift | Start shown | Start hidden |
|---|---|---|
| 1st | 0.31 | 0.10 |
| 2nd | 0.17 | 0.06 |
| 3rd | 0.68 | 0.64 |

- The 3rd lift is answered by elimination from the two earlier lifts in the same episode: $H_z$ 0.01, $p_z$ always
  right.
- The 1st lift after swaps, the swap-tracking case, gets a weaker label: there the memory is right only 75 % of the
  time.
- At 0.1 bits the flagged tests are 263 first lifts, 111 second and 218 third.
- **Recall is limited by what the memory model is sure of.** The label finds where P_z→future + reward knows the
  answer, not everywhere it could be known.

*Test rule unchanged:* each run of flags + 16 frames, $z$ at the frame before the first flag.
- Every run is a single frame, the reveal frame $o+1$, so $z$ sits at $o$: the lift-action frame, which is $g$'s
  dip.
- Review sample, 5 tests at 0.1 bits, seed 0 (`outputs/triplet_tests/review_reward/`):
  - three 3rd lifts, labels 0.90 / 1.00 / 1.00;
  - two 1st lifts after 3–4 swaps, labels 0.20 / 0.11, where $p_z$ is only mildly sure of "empty".

**The dip in $g$ as the start (user).**
- At the lift-action frame $o$ and the frame before it, $g$ is below 0.1 for **all 353 end lifts** (median 0.005).
  Flags start at $o+1$.
- So "the dip just before a run of flags" = $o$ = the frame where $z$ is read. It lines up with the first-flag rule
  ($t_q$ = first flag − 1).
- But a dip also comes before 89 % of the swap runs. The dip says **where** a run starts, not **whether** it's a lift;
  the label has to do that.

### 2.3c Current test rule: find with the entropy, start at the dip in $g$ (user, 2026-11-19)

1. **Find:** each run of frames with entropy label > 0.1 bits (§2.3b).
2. **Start:** the dip in $g$ just before the run, i.e. the last frame before the first flag where $g$'s per-frame
   score is < 0.1 (searched up to 8 frames back). The test **starts at the dip**; $z$ is read at the frame before it.
3. **End:** 16 frames after the last flagged frame.

`scripts/entropy_tests_sg.py`. $g$'s per-frame score was recomputed on all 800 label episodes from the saved
checkpoint. Results:
- **592 tests, all at end lifts.** Every run has a dip; none was dropped.
- **The dip is exactly the lift-action frame $o$ for all 592** (privileged check): the cup is still down and the lift
  is being issued.
- The first flag is always the next frame.
- So a test = the lift-action frame, the reveal frame and 16 more frames (18 frames, fewer when the episode ends
  first), with $z$ read just before the action.

Pool: `outputs/reward_entropy_sg/tests.json`. Review sample (seed 0): `outputs/triplet_tests/review_entropy_dip/`
(orange = entropy label, grey = $g$).

### 2.4 VLM check: is the hidden state acting here? (proposal)

Each test gets one VLM question before any pairing (Q0):
- The VLM sees the test clip only.
- It's asked "does the action in this clip reveal something, or have an effect that depends on something, that
  could not be seen just before the action?"
- Confidence is the probability of "yes" from the answer logprobs (§4.3). Keep tests above $c_\text{min}$.

On the 160 episodes, Q0 has to remove the swap runs (226 of 686, or 26 after the run-length filter) and the start
reveal (§2.3).

## 3. Sampling tests

- Use training episodes **0–6,699** only. Episodes 6,700–7,199 are the monitor set, and the `lifts_seen` recall store
  is built from them.
- **Each test is independent** (user, 2026-11-19). Run §2.3 over all allowed episodes, pool every test into one set,
  and draw uniformly from it. There's no per-episode quota. The draw stays small (proposed: 2,000 tests).

## 4. The VLM pair judge

Qwen3.5-9B via vLLM (vllm-qwen skill).
- Each clip is the test's frames $t_q+1 .. \text{end}$ of the 512 px mp4 at **20 fps** (at 8 fps Qwen misses
  shell-game motion).
- The VLM sees **only the two test clips**, never the history before them. The outcome is in the clip, so it judges
  what happened, not what was remembered.
- Both clips go in one prompt, as "clip A" (anchor) and "clip B" (candidate).
- Prompts stay generic: no "cup", "ball" or "shell game" ([EVENT_MEMORY.md](EVENT_MEMORY.md) generality rules).

### 4.1 Questions (turns of one conversation, so the clips are encoded once)

| Step | Question (sketch) | Output |
|---|---|---|
| Q1 same actions and events | "Describe, in order, the actions and the visible events in clip A and in clip B, up to the final action. Are they the same sequence, on the same objects at the same places?" | yes / no; **no → stop** |
| Q2 consequence | "For each clip: what did the final action lead to that can be observed?" | short free text per clip (logged) |
| Q3 positive | "Can you confidently say the same action led to the **same** outcome in A and B?" | yes / no → $c_+$ |
| Q4 negative | "Can you confidently say the same action led to **different** outcomes in A and B?" | yes / no → $c_-$ |

Start from the staged "action / consequence" pattern in `scripts/vlm_annotate_vllm.py`.

### 4.2 Confidence and pair label

**Confidence (decided, user 2026-11-19)** = the probability of "yes" at the answer token, renormalised over
{yes, no}. vLLM gives it as logprobs. The shared `Engine` needs logprobs switched on (not built).

**Pair label:**

| $c_+$ | $c_-$ | Label |
|---|---|---|
| $\ge c_\text{min}$ | $< 0.5$ | positive, confidence $c_+$ |
| $< 0.5$ | $\ge c_\text{min}$ | negative, confidence $c_-$ |
| anything else | | skip (unsure, or contradicts itself) |

Proposed $c_\text{min} = 0.7$. Each pair is saved as one JSONL row under `outputs/triplet_tests/`:
`(episode_a, t_a, episode_b, t_b, same_action, outcome_a, outcome_b, c_plus, c_minus, label)`.

### 4.3 Pilot (2026-11-19): 100 anchors × 6 candidates = 600 pairs

Setup:
- Tests from §2.3c. Qwen3.5-9B with vLLM on the 4090, 3.4 s per pair.
- Script `scripts/triplet_vlm_pairs_sg.py`; output `outputs/triplet_tests/vlm_pilot/`.
- Turn 1 with thinking (JSON answer); turns 2–3 are one token with no thinking, read as P(yes) from the logprobs;
  $c_\text{min}$ 0.7.
- Scored against the true lift bits and reward (privileged, scoring only).

| | Result |
|---|---|
| Pairs with really the same actions over the whole test | 60 of 599 (10 %); the same *first* lift: 204 (34 %) |
| Q1 "same actions" | 62 yes; 82 % right (90 % share the first lift), finds 85 % of the true matches |
| Confidence on true positives (n 26) | same-outcome 0.86, different-outcome 0.01 |
| Confidence on true negatives (n 34) | same-outcome 0.03, different-outcome 0.85 |
| VLM positives | 29: 86 % right over the whole test, **100 % right on the first reveal** |
| VLM negatives | 27: 85 % right. All 4 wrong ones are Q1 mistakes, where the actions differ (3 of them in the first lift) |
| Triplets | **9, from 7 of 100 anchors, 8 of 9 correct** |

The judging is good, and the confidence separates the two classes almost perfectly. **Yield is the bottleneck:**
the 16 frames after the reveal often include the next lift, so only 10 % of random pairs match over the whole test.

### 4.4 Routing candidates by the clips' own frames (2026-11-19)

**Idea (user: "assign candidates to the right anchor").** Pick each anchor's candidates from the tests themselves
before asking the VLM.
- **Distance:** L2 between two tests' SD3 latent sequences over their common length.
- The shell game renders the same way every time, so the distances fall in bands.
- The bands were checked with privileged labels; the routing itself uses no labels and no action bits.

| Distance | Per anchor | What the pairs are |
|---|---|---|
| < 1 | 39 | identical clips: 100 % same actions and same outcome |
| 1–15 | 60 | same first lift and outcome; 90 % differ only where the next lift starts |
| 15–25 | 88 | the ball differs (41 %), or that plus the next lift's start (59 %) |
| > 30 | ~400 | different actions |

**Routing:** each anchor gets 2 candidates with distance < 1 and 4 with distance in [15, 25). The VLM judges all of
them exactly as in §4.1–4.2.
- Command: `scripts/triplet_vlm_pairs_sg.py route_latent`; chain `scripts/triplet_vlm_route_chain.sh`.
- Output: `outputs/triplet_tests/vlm_routed/`.
- All 592 tests are anchors: 3,548 pairs, about 3.4 h.

**First 300 pairs (50 anchors):**

| | Random candidates (§4.3, 100 anchors) | Routed (50 anchors) |
|---|---|---|
| Pairs with really the same actions | 10 % | 61 % (every routed pair shares the first lift) |
| Q1 precision / recall | 0.82 / 0.85 | **0.97 / 0.86** |
| VLM positives correct | 86 % (100 % on the first reveal) | **99 %** (n 101) |
| VLM negatives correct | 85 % | **95 %, 100 % on the first reveal** (n 61) |
| Confidence on true positives / negatives (same-outcome; different-outcome) | 0.86, 0.01 / 0.03, 0.85 | 0.90, 0.00 / 0.00, 0.88 |
| **Triplets** | **9 from 7 anchors** | **123 from 34 of 50 anchors, 94 % correct** |

Every "wrong" triplet is right about the first reveal. It counts as wrong only because the next lift starts
differently in the last frames of the clip.

## 5. From pairs to triplets

1. Each anchor test is asked against $K = 6$ candidates (decided), drawn uniformly from the other sampled tests.
2. Every labelled pair is kept.
3. **Triplets = every (positive, negative) combination of an anchor.** Each anchor's triplets are weighted by
   $1 / (\#\text{positives} \times \#\text{negatives})$, so every anchor counts once however many pairs it has.
4. Pairs are never chained ("A~B and B~C ⇒ A~C").

**Yield.** Q1 now asks for the same events over the whole test (§2.3): the lifted cups and any swaps. A random candidate passes well under 1 time in 10, so 6 candidates per anchor give few triplets.
Options:
- more candidates per anchor;
- or a cheap label-free prefilter before the VLM, e.g. candidates whose window latents are nearest the anchor's.

Pooling over candidates is still much better than the literal "anchor + 2 candidates" recipe.

**Hungarian matching instead of step 3?**
- It would match each anchor's positives to its negatives one-to-one, maximising the summed margin. That uses every
  pair at most once.
- The per-anchor weight does the same job, which is to stop anchors with many pairs from dominating. It keeps every
  combination, and needs no solver.
- Matching would matter only if each test were allowed into one triplet in total. Nothing here needs that.

**Cost (estimate, not measured).**
- A two-clip, up-to-4-turn conversation at 20 fps might take ~15–20 s, batched 25 in flight.
- 2,000 anchors × 6 = 12,000 pairs is then about 1–2 days on the 4090.
- Most pairs stop at Q1, so the real cost is lower. The clips are now about 17–26 frames instead of 16.

## 6. The objective

### 6.1 Triplet loss on the SMT memory

$$
L_\text{trip} \;=\; \sum_{(q_a, q_p, q_n)} w_a \, \max\!\big(0,\; d(q_a, q_p) - d(q_a, q_n) + m\big)
$$

- $w_a$ is the per-anchor weight from §5, normalised over the batch.
- In words: the anchor's memory must be closer to the positive's than to the negative's, by at least $m$. Once that
  holds, the triplet stops pushing.
- All three memories are live teacher outputs: the gradient reaches all three.

### 6.2 Margin from confidence

$$
m \;=\; m_\text{max} \cdot \min\!\big(c_{+}^{(a,p)},\ c_{-}^{(a,n)}\big)
$$

- A triplet is only as reliable as its weaker pair.
- Proposed $m_\text{max} = 1$: for example, positive 0.5 apart and negative 1.5 apart. Two random memories are about
  2 apart.

### 6.3 Where it enters stage 1

The base is **P_z→future + reward** (user, 2026-11-19), i.e. the `sg04s_smt_reward_unif0p1_s0` recipe: 20k steps ×
128 anchors, AdamW 3e-4, uniformity 0.1 from step 0, reward head with `--coef-reward 1`.

$$
L \;=\; L_\text{dec} + L_\text{reward} + L_\text{post} + 0.1\, L_\text{unif} + \beta\, L_\text{trip}
$$

| Term | What it is |
|---|---|
| $L_\text{dec}$ | the future head's MSE |
| $L_\text{reward}$ | the reward head's BCE |
| $L_\text{post}$ | posterior consistency, live on both sides |
| $L_\text{unif}$ | uniformity |
| $L_\text{trip}$ | the triplet loss, weight $\beta$ (proposed 1) |

- Each step adds 32 triplets from the pool. Each member's $z$ is the teacher over frames $0..t_q$ of its own episode:
  96 short passes (≤ 76 frames).
- New flags (not built): `scripts/train_smt_sd3.py --triplets <pool>.jsonl --coef-trip β --trip-margin m_max
  --trip-batch 32`.
- `SmtSD3` needs `teacher_memory(episode, t)` for arbitrary $(episode, t)$; `memory_all_frames` already does it for
  one episode.

Stage 2 is unchanged: `scripts/cache_smt_memory.py`, then `train_sd3fm.py --memory-key smt_z/<run>` (60k × 128).

### 6.4 Both-empty positives are neutral

Lifting cup $i$ and seeing nothing in both clips makes a positive pair, even if the ball is under a different other
cup in each. Write $S_j$ for "ball under cup $j$". The pair gives the triplet (anchor $S_j$, positive $S_k$,
negative $S_i$).

Lifting cup $k$ gives the mirror triplet (anchor $S_j$, positive $S_i$, negative $S_k$). The two ask for opposite
orderings of $d(S_j, S_k)$ and $d(S_j, S_i)$. Their summed loss is flat whenever the two distances are within $m$, so
the gradients cancel.

That holds as long as the pool is balanced over which cup is lifted. The useful work comes from:
- the **pushes**: every negative pair is ball vs nothing;
- the **pulls** of ball-revealed positives, which compress one hidden state across different swap orders. That's the
  minimality H4 says P_z→future lacks.

### 6.5 Runs (user go 2026-11-19; all done 2026-11-20)

| Run | What | Chain |
|---|---|---|
| `sg04s_smt_rewardtrip_unif0p1_s0` | stage 1: one causal decoder for future latents + reward (P_z→future + reward recipe, 20k × 128, uniformity 0.1) + triplet loss ($\beta$ 1, $m_\text{max}$ 1, 32 triplets per step, sampled by per-anchor weight; 10 % of anchor tests held out) | `scripts/ptrip_sg04s_chain.sh cuda:0` |
| `sg04s_sd3fm_prewardtrip_ft_posterior_s0` | fine-tune from it with the posterior (IMPRINT-style, 60k × 128, grad-accum 4) + evals v2 / lifts_seen / lifts_unseen | same chain |
| `sg04s_sd3fm_preward_ft_posterior_s0` | control: the same fine-tune from `sg04s_smt_reward_unif0p1_s0` (no triplet loss) | `scripts/smtft_reward_sg04s_chain.sh cuda:1` |

Trainer: `scripts/train_smt_sd3.py --triplets` (functions `trip_z`, `trip_loss`). Triplets from
`scripts/build_triplets_sg.py`; tests from episodes ≥ 6,700 are dropped.

**Triplets (full routed run, 3,548 judged pairs).** 1,195 triplets from 357 anchors (1,060 train / 135 held out from
36 held-out anchors); mean margin factor 0.88; 96 % correct by privileged labels. VLM pair labels: positives 99.7 %
right (1,137), negatives 97 % right on the whole test and 100 % on the first reveal (788).

**Does z order the triplets?** Share of triplets with $|z_a-z_p|^2 < |z_a-z_n|^2$ (unit-normalised teacher z at
$t_q$; "satisfied" = by the margin $c$), by `scripts/triplet_order_check_sg.py`:

| memory | train ordered / satisfied | held-out anchors ordered / satisfied |
|---|---|---|
| P_z→future + reward, stage 1 (no triplet) | 0.62 / 0.08 | 0.67 / 0.13 |
| + triplet, stage 1 | 1.00 / 1.00 | **0.84** / 0.49 |
| control after posterior fine-tune | 0.57 / 0.11 | 0.56 / 0.12 |
| + triplet after posterior fine-tune | 0.79 / 0.16 | 0.62 / 0.13 |

**WM results** (exact find; eval v2 seen 109 / unseen 58 episodes; real lifts seen 452 / unseen 87 items):

| model | probe MLP seen-4 / unseen-4 | eval v2 seen / unseen | real lifts seen / unseen |
|---|---|---|---|
| P_z→future + reward, frozen (`sg04s_sd3fm_preward_s0`) | 1.00 / 0.38 | 1.00 / **0.40** | 0.92 / 0.38 |
| control: + ft posterior | (same z) | 0.98 / 0.31 | 0.94 / 0.32 |
| + triplet + ft posterior | 1.00 / 0.36 | 1.00 / 0.24 | **1.00** / 0.38 |

Stage 1 with the triplet also raised the reward head's reveal accuracy on the monitor episodes (0.80 → 0.89 at 20k).

**Reading.** The triplet loss shapes z the way it should, also on held-out anchors (0.67 → 0.84 ordered), but this
does not reach unseen swap orders: the probe on unseen 4-swap orders stays at chance (0.36), and the WM's unseen
scores do not move beyond the CIs (± ~0.12 at n = 58). The posterior fine-tune erases most of the triplet structure
(held-out ordered 0.84 → 0.62) — the fine-tune does not carry the triplet loss. Seen real lifts go to 1.00.
**Frozen z (2026-11-20).** `sg04s_sd3fm_prewardtrip_s0`: the same recipe as `sg04s_sd3fm_preward_s0` (AdaLN memory, 60k × 128 windows) with the triplet memory frozen (`scripts/prewardtrip_frozen_sg04s_chain.sh`).

| frozen z from | eval v2 seen / unseen | real lifts seen / unseen |
|---|---|---|
| P_z→future + reward | 1.00 / 0.40 | 0.92 / 0.38 |
| + triplet | 1.00 / 0.47 | **0.99** / 0.40 |

Paired per-episode comparison on the same episodes (McNemar): unseen eval v2 11 wins vs 7 losses (p = 0.48), unseen real lifts 17 vs 15 (p = 0.86) — no evidence of a change; seen real lifts 34 vs 3 (p = 1e-7) — a real gain. So the triplet loss sharpens recall on trained orders (mostly later lifts), not generalisation to unseen orders.

**t-SNE** (`scripts/tsne_triplet_sg.py` → `figures/triplet_tests/tsne_triplet.png`): z at the frame before each real end lift (452 seen + 87 unseen), coloured by the true ball cup. The ball is not what organises z in any of the four memories (10-NN ball accuracy, chance 0.33: seen 0.40 / 0.54 / 0.36 / 0.42 for no-triplet / triplet / no-triplet ft / triplet ft; unseen from seen neighbours 0.39 / 0.39 / 0.44 / 0.37). The triplet loss makes the ball more local for seen orders (0.40 → 0.54) and not for unseen; the fine-tune undoes it.

**t-SNE at every static frame** (`scripts/tsne_triplet_static_sg.py` → `figures/triplet_tests/tsne_triplet_static.png`; 150 monitor episodes 6,700–7,199, seen orders, 3,412 frames identical to the previous frame, after the start lift's first motion): 10-NN ball accuracy with neighbours from other episodes only = 0.71 no triplet / 0.83 triplet (frozen); 0.74 / 0.82 after the posterior fine-tune. Large dots = early frames whose history is identical in ~25 episodes (deterministic render), stacked. Over all static frames the triplet gain survives the fine-tune.

## 7. Checks (privileged labels, evaluation only)

| Check | Uses | Target |
|---|---|---|
| Q0 / Q1 accuracy | lift bits, phase | ≥ 0.95 |
| Pair and triplet accuracy | `ball_slot` at each test's lifted cup | ≥ 0.9 of triplets correct; calibration curve against confidence |
| Leak check | ball visible in frames $0..t_q$ | 0 |
| Memory geometry | $d$ for same / different ball cup, seen vs unseen 4-swap eval v2; mean $d$ per pair of cups | gap present on unseen; between-cup distances about equal (§6.4) |

## 8. Experiment

| Arm | Stage 1 | Notes |
|---|---|---|
| P_z→future + reward (exists) | `sg04s_smt_reward_unif0p1_s0` | baseline: eval v2 1.00 seen / 0.40 unseen; real lifts 0.92 / 0.38 |
| **+ triplet (VLM)** | new | §6 |
| + triplet (privileged pairs) | new | same tests, pairs from `ball_slot` and lift bits, $m = m_\text{max}$. Upper reference: does the objective work, apart from VLM label quality? |

All arms use 20k stage-1 and 60k stage-2 steps. Scores follow the smt-objectives skill:
- the MLP probe on trained vs unseen 4-swap orders;
- eval v2 0–4 exact find, seen / unseen;
- real lifts, seen / unseen.

The number that matters is **unseen**.

## 9. Open decisions

1. **Q1 by VLM or from the actions?** In the shell game "same action" is exact and free from the lift bits.
   Proposal: VLM, with the action check logged beside it.
2. **Number of tests drawn:** 2,000? Plus, given the lower Q1 pass rate (§5): more candidates per anchor, or a
   label-free nearest-window prefilter?
3. **Margin:** $m_\text{max} = 1$?
4. **Privileged-pairs arm** alongside (§8)?

## 10. What we understand about the VLM triplets, and oracle controls (2026-11-20)

### 10.1 What the VLM pipeline gave us

**Labels are right.** Of the pairs used in the 1,195 training triplets (simulator truth, `scored_pairs.json`):

| | pairs used | right: same actions, same / different outcome over the test | right on the first reveal |
|---|---|---|---|
| positive | 655 | 0.997 | 0.997 |
| negative | 656 | 0.966 (the rest differ in a later action inside the +16 tail) | 1.000 |

The VLM almost never flips a label (2 of ~1,950 truly positive or negative routed pairs). It skips 30 % of true
negatives, which costs yield only. 97 % of pairs compare different action histories before $z$.

**But "same outcome" is not "same ball".** Against the true ball cup at $t_q$: negatives 100 % different (as
required); positives only 76 % same. Every miss is a both-empty pair: "cup 0 empty" in both leaves the ball under cup 1
or 2. 99 % of ball-shown positives share the ball, 63 % of both-empty ones. Across all 9,927 possible true positives
the rate is the same 76 %, so this is the definition, not the VLM. Weighted by sampling, 24 % of the pulls pull
together memories with the ball in different places.

**Yield is the bottleneck, not label quality.** Among the 550 training-episode tests: 150,847 pairs from different
episodes, 21,337 share the action sequence (9,927 truly positive, 11,410 truly negative). Routing sent ~3,500 pairs to
the VLM; we used 655 positives and 656 negatives (~7 % / 6 % of what exists).

**What the triplets did.** The triplet memory orders the triplets (held-out anchors 0.67 → 0.84) and organises $z$ by
the ball at every static frame of seen orders (10-NN ball accuracy 0.71 → 0.83, kept after the fine-tune, 0.82). The
frozen-$z$ WM gains on seen real lifts (0.92 → 0.99, paired p = 1e-7). Unseen swap orders do not move (probe 0.36,
eval v2 0.47 vs 0.40 and real lifts 0.40 vs 0.38, both n.s.). Every test comes from a trained swap order, so the
triplets can only group histories the model already knows.

**Why no three ball blobs** (`scripts/z_factors_knn_sg.py`, same static frames, 10-NN from other episodes; chance in brackets): without triplet $z$ is organised by where the ball STARTED (0.97 [0.39]), lifts done (0.90 [0.34]), phase (0.83) and time (0.82 [0.20]), the current ball only 0.71 [0.38]; linear ball readout 0.74. The memory seems to keep start + history and compute the current cup from them (a non-linear function), and uniformity (0.1) spreads $z$ over the sphere against tight blobs. The triplet loss moves it toward the current ball (0.83, linear 0.87) and away from start / time (0.93 / 0.75).

### 10.2 Oracle controls: tests we make ourselves (user, 2026-11-20)

Question: is the limit the VLM / test finding, or the objective itself? Replace the whole pipeline (g, entropy, VLM)
with the simulator:

- **Tests:** every real end lift $o$ in episodes 0–6,699 (14,740 tests; 33 % reveal the ball); window $o..o+17$ (cut
  at the episode end), $z$ at $t_q = o-1$, same as the VLM tests.
- **Same action / same reward:** identical action / per-frame reward (ball visible) sequence over the two tests' common
  length; tests from different episodes.
- **5,000 anchors**, 2 positives × 4 negatives each drawn uniformly from all that exist (median ~460 positives and
  ~900 negatives available per anchor), all 8 combinations, margin factor $c = 1$, weight 1/8.

| Control | positive | negative | triplets | positives with the same true ball |
|---|---|---|---|---|
| **1** `oracle` | same action, same reward | same action, different reward | 40,000 (5,000 anchors) | 0.85 |
| **2** `oracle1` | same action, same reward **= 1** (the lift shows the ball; anchors = ball-revealing lifts) | same action, different reward | 39,344 (4,918 anchors, all there are) | 1.00 |

Negatives are 100 % different true ball in both. Control 1's positives (0.85) beat the VLM's (0.76) because the
whole-window match also fixes the next lift's outcome more often.

Runs (`scripts/ptrip_oracle_sg04s_chain.sh MODE TAG cuda:0`, both on the 4090 at once; triplets from
`scripts/build_triplets_oracle_sg.py`, `outputs/triplet_tests/oracle_<mode>/`): stage 1 `sg04s_smt_rewardtrip_<tag>_s0`
with exactly the VLM-triplet settings (20k × 128, uniformity 0.1, reward 1, triplet weight 1, margin 1, 32 triplets per
step, 10 % of anchors held out) → z cached + probe → frozen-$z$ WM `sg04s_sd3fm_prewardtrip_<tag>_s0` (60k × 128) →
eval v2 / real lifts seen / unseen. Compare against the VLM triplet frozen WM `sg04s_sd3fm_prewardtrip_s0` and the
no-triplet `sg04s_sd3fm_preward_s0`.

Reading guide: if the oracle controls also leave unseen orders flat, the triplet objective on trained-order tests is
the limit, not the VLM. If control 2 beats control 1, the both-empty positives were hurting.

**Result (2026-11-20): both oracle controls break the memory.**

| frozen-$z$ WM | eval v2 seen / unseen | real lifts seen / unseen | probe: linear fit on training frames / MLP eval v2 0–4 | held-out triplets ordered / satisfied |
|---|---|---|---|---|
| no triplet | 1.00 / 0.40 | 0.92 / 0.38 | 0.78 / 0.78 | – |
| VLM triplet (1,195) | 1.00 / 0.47 | 0.99 / 0.40 | 0.79 / 0.77 | 0.84 / 0.49 |
| oracle control 1 (40,000) | 0.09 / 0.10 | 0.15 / 0.17 | 0.62 / 0.45 | 0.62 / 0.27 |
| oracle control 2 (39,344) | 0.09 / 0.10 | 0.17 / 0.14 | 0.57 / 0.45 | 0.74 / 0.43 |

Both WMs score exactly like the memoryless P_ctx (0.10 / 0.10) and identically to each other: they ignore $z$. Stage 1
did not collapse ($z$ spread 0.99, memory gain 0.0012–0.0016, reward reveal accuracy 0.78 / 0.75 vs 0.80), but the
ball became much less readable from $z$ and the triplet loss stayed far from satisfied on held-out anchors. Uniformity
rose from −3.86 to −3.04 / −3.19 (less spread). Likely: 40k triplets over every end lift with $c = 1$ is a much harder
constraint than 1k VLM triplets ($c$ 0.88, mostly memorisable), it fights uniformity and the future objective, and the
resulting $z$ is one the AdaLN WM does not use. Not separated yet: label source vs number of triplets vs margin.

t-SNE at every static frame (`scripts/tsne_triplet_static_sg.py --set oracle` → `figures/triplet_tests/tsne_triplet_static_oracle.png`): the oracle memories break into many tight islands, each mixing all three ball cups. 10-NN (other episodes) current ball / start / phase / lifts done / time: oracle 1 0.71 / 0.64 / 0.88 / 0.90 / 0.79, oracle 2 0.57 / 0.85 / 0.90 / 0.90 / 0.86 (no triplet 0.71 / 0.97 / 0.83 / 0.90 / 0.82; VLM triplet 0.83 / 0.93 / 0.79 / 0.88 / 0.75). The islands are stages of the episode, not ball positions.


### 10.3 Triplet vs align + uniformity vs NT-Xent (2026-11-20)

**Why the triplet is weaker at alignment.** On unit vectors $\lVert \hat z_a-\hat z_p\rVert^2 = 2-2\cos(a,p)$, so
$L = \max(0,\, 2\cos(a,n) - 2\cos(a,p) + m c)$: "a closer to p than to n, by $mc/2$ in cosine", with zero gradient once
met. The labels do carry the physical location (same action = which cup is lifted; reward = ball under it, so a
ball-shown positive pair is "ball under cup k" in both), but the loss gives that class no place in $z$:

1. **Hinge.** It stops pulling at the margin (VLM run: 100 % of training triplets satisfied); align keeps pulling until
   same-class points meet, so each class becomes a blob.
2. **Not transitive.** It orders sampled triples only; nothing makes them agree, so a class can split into several groups
   (the oracle "stage islands", §10.2). Pulling every same-class pair has one solution: one cluster per class.
3. **Chosen negatives vs a global push.** Its negatives have the same time structure as its positives (79 % of pairs at a
   different frame, median 6 frames = one swap; ~half at a different end lift; identical for negatives), so the push
   fights the stage axes the decoder uses. Uniformity pushes everything evenly and needs no labelled negatives.

With a very large margin the triplet becomes "pull this positive, push this negative"; align + uniformity is "pull every
positive, push everyone".

**NT-Xent / SupCon.** $L_a = -\cos(a,p)/\tau + \log\sum_{k\ne a} e^{\cos(a,k)/\tau}$: at large batch it is align +
uniformity (Wang & Isola 2020), with the push concentrated on close negatives by a small $\tau$; it never switches off.
Every unmarked item in the batch is a negative, so with partial labels it needs masking (all same-class items as
positives; "not cup k" items as negatives for class k only; unlabelled frames left out). Kept for later, for more
abstract and continuous environments where the state is not 3 classes (user, 2026-11-20).

**Run (user go 2026-11-20): align + uniformity with oracle-2 labels**, `sg04s_smt_rewardalign_oracle2_s0`
(`scripts/palign_oracle2_sg04s_chain.sh cuda:0`). Labels (`scripts/build_align_labels_sg.py`): every ball-revealing end
lift in episodes < 6,700, class = lifted cup at $t = o-1$ (4,918 labels, 1,642 / 1,622 / 1,654, 0 wrong). Stage 1 =
P_z→future + reward (as all runs above) + on 96 labelled frames per step: align = mean $\lVert\hat z_i-\hat z_j\rVert^2$
over same-class pairs (weight 1) + uniformity $\log \operatorname{mean} e^{-2\lVert\hat z_i-\hat z_j\rVert^2}$ over all
pairs of the labelled batch (weight 1); 10 % of labels held out (nearest-class-centroid accuracy, within / between
distances). Same frames, memory and labels as oracle control 2; only the loss changes. Then z cache, probe, frozen-$z$
WM, evals, and the static-frame t-SNE.

**Result (2026-11-20).** The loss form fixes the damage but not generalisation:

| frozen-$z$ WM | eval v2 seen / unseen | real lifts seen / unseen | probe: linear fit / MLP eval v2 0–4 / MLP unseen-4 | 10-NN current ball, static frames |
|---|---|---|---|---|
| no triplet | 1.00 / 0.40 | 0.92 / 0.38 | 0.78 / 0.78 / 0.38 | 0.71 |
| VLM triplet | 1.00 / 0.47 | 0.99 / 0.40 | 0.79 / 0.77 / 0.36 | 0.83 |
| oracle-2 labels, triplet | 0.09 / 0.10 | 0.17 / 0.14 | 0.57 / 0.45 / 0.41 | 0.57 |
| **oracle-2 labels, align + uniformity** | **1.00 / 0.41** | **1.00 / 0.33** | 0.80 / 0.80 / 0.43 | 0.75 |

Same labels: the triplet breaks the memory; align + uniformity keeps it healthy (stage-1 reveal accuracy 0.91,
uniformity −3.86, held-out nearest-centroid 0.75) and gives perfect seen real lifts, but unseen orders stay at the
no-triplet level. t-SNE (`figures/triplet_tests/tsne_triplet_static_align.png`): every strand is one colour, but there
are no global blobs (within-class squared distance 1.77 vs 2.11 between classes: the batch uniformity at weight 1
matches the pull). Conclusion: the loss form was not what blocked unseen orders; a carried small state is
([CARRIED_B.md](CARRIED_B.md): eval v2 unseen 0.86).

## 11. Extracting only "where the ball is now" (user, 2026-11-20)

Full write-up with results: [CARRIED_B.md](CARRIED_B.md).

**Requirement (user): blobs are required.** The memory must be organised by the current hidden state (ball now → three
clusters). Today's $z$ is organised by the ball's start + history (§10.1); the current ball is a subset of that.

**Why the current ball is special:** it is the only part of the past that the present frames do not show AND that
changes the future. Phase, a raised cup, time are visible now; the start cup, swap order, empty lifts add nothing once
the current ball is known. So it is the minimal sufficient statistic of the past for the future, given the present.

**Method: conditional bottleneck.** $b_t = h(z_t)$, small and continuous ($d$ dims, KL to $\mathcal N(0, I)$ weighted by
$\beta$), and a decoder that also sees the recent window and the future frames predicts every future reward. What the
frames show costs nothing; anything in $b$ costs $\beta$ nats; the cheapest $b$ that predicts the rewards is the current
ball cup.

**Step 1 (running, 3060 Ti):** frozen $z$ of P_z→future + reward; `scripts/ball_bottleneck_sg.py` (reward-only GRU
decoder over the rest of the episode, $h_0$ from $[b, \text{window of 8}]$; $d = 8$; $\beta \in$ {0.01, 0.03, 0.1, 0.3},
ramped up over the first 30 % of 20k steps; train episodes 0–6,699). Read-out on the same static frames as
`tsne_triplet_static.png`: 10-NN current ball and START ball (should fall to chance if $b$ is minimal), linear current
ball, reveal accuracy. Outputs `outputs/ball_bottleneck/<run>/`, figure `figures/ball_bottleneck/tsne_bottleneck.png`.

Limit: from frozen $z$ this can only give blobs on seen orders ($z$ is at chance on unseen ones). **Step 2** carries $b$
itself forward, $b_t = f(b_{t-1}, \text{new frames})$, so the update has to learn the swap rule (not run).

**Step 1 results (2026-11-20).** v1, own GRU reward decoder (`scripts/ball_bottleneck_sg.py`, β 0.01–0.3): b stayed
near-empty (0–0.56 nats, reveal accuracy 0.68–0.74 ≈ memoryless 0.66); the GRU never learned to follow swaps through
the future frames. v2, the frozen SMT decoder (`scripts/ball_bottleneck_smtdec_sg.py`, 8k × 48, $d$ = 8):

| | info in b (nats, $\tfrac12\mu^2$) | reveal acc (monitor end lifts) | 10-NN ball now / start, all static | same, before the ball is found |
|---|---|---|---|---|
| z (512-d) | – | 0.82 | 0.71 / 0.97 | 0.70 / 0.98 |
| b, β = 0.001 | 1.1 in 2 dims (= log 3) | **0.81** | 0.72 / 0.63 | **0.82 / 0.70** |
| b, β = 0.003 | 0.2 | 0.66 | 0.62 / 0.63 | 0.71 / 0.73 |
| b, β = 0.01 | 0 | 0.66 | 0.69 / 0.60 | 0.80 / 0.69 |

At β = 0.001, b keeps ~log 3 nats in 2 of 8 dims, predicts reveals as well as z, mostly drops the start cup, and forgets
the ball once it has been found (after the reveal, 10-NN 0.51: nothing left to predict). Raw b
(`figures/ball_bottleneck/b_raw_dims.png`): cup 0 is its own cluster, cups 1 and 2 overlap. Not three clean blobs yet.
Figures: `figures/ball_bottleneck/tsne_bottleneck.png` (top all static frames, bottom before the ball is found).

**Step 2a: posterior updater for b + WM conditioned on b (user, 2026-11-20; running, 3060 Ti).**
`scripts/ball_post_updater_sg.py`: b is the only state carried, $b_t = b_{t-1} + \text{MLP}([b_{t-1}, e(x_{t-2}),
e(x_{t-1}), e(x_t), a_{t-1}])$ (the 3 newest frames show motion without storing it), learned start vector; target
$b^*_t = \mu(h(z_t))$ of the β = 0.001 bottleneck; whole-episode BPTT, no teacher forcing, 6k × 64 episodes.
Read-out: 15-NN ball classifier fitted on $b^*$ of the monitor static frames, applied to the carried $b$ there and on the
real-lift stores (seen / unseen orders, last context frame). Then the carried $b$ is cached as `smt_z/bpost_b8_s0` and
conditions the frozen-memory WM `sg04s_sd3fm_pbpost_s0` (AdaLN, 8-d memory, 60k × 128) → evals
(`scripts/bpost_sg04s_chain.sh`). The question: does an update rule that can only carry b learn the swap rule and so
hold the ball on unseen orders, where $z$ (and so $b^*$) is at chance?

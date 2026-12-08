# $P_\text{txt}$: event-log memory for the SD3 flow world model (plan)

**Status (2026-11-11): plan for review. Nothing is built or launched.**

## 1. Question

Does a discrete event log, with its vocabulary discovered by a VLM from generic prompts, keep enough information
for a world model to predict what it can no longer see? Generalisation to unseen combinations is **not** tested
here; that axis belongs to the shell game (user, 2026-11-11). We want to give the baseline a fair chance: whether the log loses information
is something to measure, so the prompts should not force it to lose information.

Environment: **drawercube v3** (`data/drawercube_v3_train.zarr`). Cubes are loaded into a drawer, the drawer is
closed, there is a hidden period, and the drawer is reopened. The hidden variable is the drawer contents. This is
close to the **best case for an event log**: "a red cube went in" is easy to put into words. If the event log fails
here, it will fail on harder environments. If it succeeds here, we have learned that the bottleneck is fine for
set-like memory and needs a harder test, such as OGBar's continuous centre of mass or 5-cup swaps (section 9).

## 1a. Where this sits (user's taxonomy, 2026-11-11)

SD3-VAE world models that differ only in their memory $\hat z_t$:

| Model | Name | Memory $\hat z_t$ | Precedent |
|---|---|---|---|
| $P_\text{ctx}$ | Naive no-history WM | $\varnothing$ | done: `dcv3_sd3fm_h8f16_s0` |
| $P_{\text{ctx}=h_t}$ | Naive full-history WM | $h_t$ | |
| $P_\text{txt}$ | Language-conditioned WM | $[v_1, \ldots, v_{N_t}],\ v_i \in V$ | UniMem (Osterberg et al. 2026) |
| $P_\text{key-frames}$ | Key-frames-conditioned WM | $[x_1, \ldots, x_{N_t}]$ | EventVLA (Yang et al. 2026), MemER (Sridhar et al. 2025) |
| $P_\text{states}$ | Hidden-states-conditioned WM | $\hat z_t \in \mathbb{R}^{\lvert\mathcal S\rvert}$, $b_t = \operatorname{softmax}(\hat z_t)$, $b_t(s) = P(s_t = s \mid h_t)$ | POMDP (Kaelbling et al. 1998) |

**This document is $P_\text{txt}$ only.** $V$ is the vocabulary Qwen discovers; $v_i$ is the $i$-th event written
to the log. The compared model is $P_\text{ctx}$, already trained (it ran without temporal RoPE; noted, not rerun).

## 1b. Generality rules (user, 2026-11-11)

UniMem does not do this. For each task, the authors gave an LLM the task description, the event vocabulary and
the privileged signals (end-effector pose, gripper, a human tap key). The LLM then wrote a labelling script with
thresholds tuned to that task, for example "scooped = 40-frame window with roll std < 5°, z < 255 mm…". **We do none
of that.** Every part of the event pipeline must work unchanged on any task in any environment:

- **The same prompts for every environment.** They never mention the task, objects, agent, colours, containers,
  occlusion targets or what will be scored. No few-shot examples taken from the target environment.
- **Pixels only.** The annotator sees only the video, sampled at a fixed rate and resized to a fixed size. It gets
  no proprio, no simulator state, no event markers and no plan.
- **The vocabulary is never written or edited by hand.** We assign IDs mechanically and bin any continuous argument
  with one fixed generic rule. The human review checks only that the JSON is well formed; its content is not edited.
- **Settings are chosen without looking at the task.** Clip length, fps, number of discovery episodes, the
  student's window and the refractory period are fixed defaults, or are tuned only on held-out *training* data (out-of-fold),
  never on eval. They are never tuned on event timing, which needs task knowledge.
- **Discovery episodes are drawn uniformly at random** from training, never stratified by privileged variables.
- **Privileged information only scores things.** It is used in the G1/G2 scoring maps and the slot-reader metrics.

## 2. Review of the ChatGPT brief

**Keep:**
- Split before any annotation.
- Discover the vocabulary on training episodes only, and freeze it before evaluation.
- Generic prompts.
- Annotated vs distilled memory as separate conditions.
- Factorised one-hots for type and arguments.
- The interpretation rule: a weak student is not evidence of lossy codes.

**Change:**

| Brief says | Problem | This plan |
|---|---|---|
| "UniMem-inspired: $E(c_i) + T(t - t_i)$" | UniMem does not do this. Its events are **natural-language strings appended to the instruction**, from a **hand-written per-task vocabulary**. The writer is the policy's own MLP head, and it adds keyframes (arXiv 2608.22869). Learned code embeddings are entirely our design. | Cite UniMem only as the precedent for "discrete event log + keyframes, written by a head on the model's own features". State plainly that discovery and the code embeddings are ours. Order embedding instead of elapsed time (user, 2026-11-11). |
| Five conditions (recent only, VLM codes, student codes, keyframes, recurrent latent), held-out folds and cross-environment vocabulary, all at once | Most of the cost is wasted if the VLM cannot recognise the events or the codes cannot carry the contents. | This plan builds **$P_\text{txt}$ only**, with the log written by the student; Qwen-written logs are a small check, not a main result (user, 2026-11-11). $P_\text{ctx}$ is already done; the other models are in the user's taxonomy (section 1a). Gates first, from cheapest to most expensive: Qwen recognition (G1), then code sufficiency without a world model (G2), then the world models. |
| Annotate through "successive prefixes or rolling clips" | Not costed. Our measured Qwen3.5-9B speed was **~11 min per clip** (4-bit, thinking on, shared GPU). A 900-frame episode is about 13 clips, so 4,500 episodes is about 58k calls. | G1 measures throughput in a faster setup (bf16 + vLLM on a free 4090, thinking on vs off). If annotating every episode is too slow, the VLM annotates a subset and the student labels the rest. The student is needed for inference anyway. |
| `occurrence_id` across overlapping windows, plus consolidation | Complicated, and the merge rules are ad hoc. | Use **non-overlapping** causal clips, and give the VLM the event log so far in the prompt. The VLM itself decides whether something is new. No merge rule, so repeated events survive. |
| `available_at` = the VLM's estimate of the earliest time | — | **Kept** (user, 2026-11-11): write time = the VLM's `available_at`, clamped to the clip it reported from. G1 measures its error against the privileged log (the ep-7 preview was 2–3 s early). |
| No upper bound for the channel | It cannot separate "codes are insufficient" from "the world model can't read memory tokens". | **Later, not in this round** (user, 2026-11-11): an oracle log, possibly with Claude as the oracle annotator. |
| "Unseen combinations" | Generalisation is tested on the shell game, not on drawercube (user, 2026-11-11). | **Dropped.** No composition split; standard episode splits only. |
| Memory read "same as the recurrent-latent interface" | The current network has no global pathway: temporal attention runs per patch position. | **Memory tokens join each frame's spatial attention** (section 6). |

## 3. Splits (made first, before anything else)

No composition split (generalisation is tested on the shell game).

- **Train:** episodes 0–4,499 (the same as the existing drawercube world-model runs).
- **Eval:** 4,500–4,999 (500 episodes). Nothing is tuned on it.

No validation split (user, 2026-11-11). The Qwen gate scores training episodes against the privileged log; the
student's write threshold is tuned on its out-of-fold training predictions; world models have no model selection
(fixed 150k steps, final EMA weights).

The VLM never sees eval episodes during vocabulary discovery. Privileged arrays (`content`, `events`
in `episodes.jsonl`, `cube_pos`) are used for scoring only.

## 4. Qwen: vocabulary discovery and annotation

**Model:** Qwen3.5-9B (pixi env `vlm`). It watches the **512 px mp4s at 8 fps**, while the world model and the
student see 64 px. The annotator therefore has a resolution advantage; this is stated as part of the setup.

**4a. Vocabulary discovery.** 30 training episodes, drawn uniformly at random. The prompt is the brief's generic
discovery prompt, with one change: its hint "affect what can be inferred after something becomes unobservable"
points at the answer, so it becomes "information that may matter for predicting later observations".
- Run on each episode separately, then merge in one consolidation call.
- You check the schema for format only (section 1b); the content is not edited.
- IDs are assigned to event types and argument values mechanically.
- Any continuous argument is binned by one fixed generic rule (quantiles over training annotations, 8 bins), and
  that rule is part of the bottleneck being tested.

**4b. Causal annotation.** Clips are non-overlapping and fed in order. Clip length and fps are fixed generic
defaults, the same for any environment: 4 s at 8 fps (the fps that worked in the drawer test).
Each call gets:
- the frozen schema
- the event log so far
- the new clip, labelled with its time range

The output is JSON: `[{type, args, status: supported | uncertain | unrepresentable, evidence: [t0, t1], available_at}]`,
or `[]`.
- Only `supported` events go into memory, with write time = `available_at` (the earliest time the event can be
  identified), clamped to the clip's time range.
- The other statuses are counted for coverage.

## 5. Gates

| Gate | What | Pass |
|---|---|---|
| **G1 Qwen** (50 training eps) | Discovery on 30 random training eps, then causal annotation of 50 other random training eps. We hand-map the schema to the privileged event log once, for scoring only. Measured: recall and precision of state-changing events (each cube in or out, close, open); argument accuracy (colour); duplicate and missed writes; write delay; seconds per call, with thinking on vs off. | Load-event recall ≥ 0.9 and colour accuracy ≥ 0.9, at a speed that annotates the needed episodes in ≤ 2 GPU-days. If it fails, we may change only the generic knobs (clip length, fps, thinking on or off, model size), and must keep them the same for every environment. We never add task words to the prompt. Otherwise, stop $P_\text{txt}$ and report the failure as a result. |
| **G2 sufficiency without a world model** | A small classifier reads the event-code sequence of an episode up to `first_open` and predicts the true contents (the multiset of colours). It is trained on train eps with VLM codes and tested on eval. Reference: the same classifier on privileged codes. | Tells us whether the codes *contain* the answer before any world model is trained. If they don't, world models won't fix that. |
| **G3 student** | Section 7, scored out-of-fold on training eps against Qwen's codes and privileged events. | Reported, no pass bar. A weak student means $P_\text{txt}$ is limited by recognition, not by the codes. |

## 6. $P_\text{txt}$ (one backbone, one interface)

The backbone is the current SD3 flow world model (docs/SD3FM_WM.md) **with temporal RoPE** (the new default).
Unchanged: $C = 8$ recent frames, $H = 16$, x-prediction, diffusion forcing, the 16-step sampler. It trains on
episodes 0–4,499 for **150k steps at batch 128** (the step rule), seed 0 for screening and 3 seeds for the final
table.

**Memory interface (variable-length log).** Built and tested: `src/world_model/models/sd3fm/event_memory.py`
(`EventMemoryWM`), tests `tests/test_sd3fm_event_memory.py`.
- **Which events a window sees.** A window ends its context at frame t. Its memory is the log *as of t*: every
  event written at or before t. No new writes happen inside the 16 target frames (they are not observed), so one
  memory set serves the whole window.
- **One token per event, no time.** Token $m_i = E_{\text{type}}(c_i) + \sum_k E_k(\text{arg}_{ik}) +
  E_{\text{order}}(i)$, where $i = 0, 1, \dots$ is the event's position in the log. The order is the only temporal
  information; there is no elapsed-time embedding (user, 2026-11-11). Events with the same `available_at` keep the
  VLM's listing order. Argument value 0 means "absent".
- **Pad and mask.** Logs are padded to the longest log in the batch and a mask hides the pads (privileged logs:
  mean 8.5, max 14 events per episode; the VLM writes more, e.g. 15 for a 10-event episode, so expect up to ~30).
  A window before the first write has an all-padded memory; attention still has the frame's own tokens.
- **Where the tokens go: spatial attention, as keys and values only.** In every block, each frame's 17 tokens
  attend to themselves and to the N memory tokens, using that block's own pre-norm and QKV weights. Memory tokens
  have no queries, are not updated across blocks, take no part in temporal attention, and no output is read from
  them. The only new parameters are the embeddings.
- **No truncation.** The whole log is kept; the longest log is reported.

**Tests (all pass):** with no memory, or an all-padded log, the output equals the submodule's `WorldModel` exactly;
padded slots (even holding garbage codes) change nothing; changing one row's code changes only that row; swapping
the order of two events changes the output (order is information); temporal causality is kept (changing frames
15–23 leaves frames 0–14 unchanged); on a synthetic task where the future frames are one of 4 patterns picked by a
code that never appears in the frames, 400 steps of training bring the flow loss to 0.0041 with the log vs 0.0178
with registers only (the latter can only predict the average pattern).

**Cost at the real size** (width 256, depth 4, batch 128, bf16, uncompiled, 4090): 98 ms/step without memory,
111 ms with 16 memory slots, 123 ms with 30 (+25 %); peak memory 6.4 → 8.1 GiB. Parameters 5.52 M (embeddings
only add ~10k).

**Why not the alternatives:**
- *Pooling the log into one vector* (sum or mean): fixed size, but it throws away order, and a mean
  throws away counts. That would be a second bottleneck on top of the codes, which is what we're testing.
- *A count per event type*: needs the vocabulary to be about counts, which is task knowledge.
- *A separate cross-attention layer*: adds parameters beyond the embeddings. Joining spatial attention reuses the
  backbone's own weights.

**Risk: the memory signal is sparse.** Only windows whose targets include the reopening need the log. That is
about 16 of ~920 windows per episode (~1.7 %). The world model can lower its loss on the other 98 % while ignoring
memory, so it may learn to ignore it. Up-weighting reveal windows would use the privileged `first_open` mark and
break the generality rules, so we don't. A null
result could therefore mean "never learned to read memory" rather than "codes are insufficient". Diagnostic: check
attention mass on memory tokens at the reveal, and the loss gap between $P_\text{ctx}$ and $P_\text{txt}$ on reveal windows during training.

**Who writes the log.**
- **Training and the main result:** the student (section 7), because it is what runs at inference (Qwen is too
  slow to run live).
- **Qwen-written logs:** used as the student's labels, plus a small check of $P_\text{txt}$ with Qwen's own log on
  about 50 eval episodes (what the codes give before the student's errors). Not a main result (user, 2026-11-11).

$E$ are learned embeddings; $E_{\text{order}}$ is indexed by the event's position in the log.

An oracle log (the ceiling of this interface) is **left for later**; Claude may serve as the oracle annotator.

**Training $P_\text{txt}$ on student logs without optimism:** a 2-fold student, where each half of the training set is labelled by the
student trained on the other half. A second student, trained on everything, labels eval.

## 7. Student writer

**Current design (user, 2026-11-12; supersedes the sketch further down).** Script
`scripts/event_memory_student.py`; first test run trains on Qwen's logs of the 50 G1 training episodes and is
evaluated on 50 held-out episodes (seeded draw from 4,500–4,999, `episodes.json` key `eval`; Qwen also annotated them
into `annotate_eval/` so the student can be compared with its teacher).

- **Input at frame $t$ (20 Hz, consecutive frames):** SD3 latents $x_{t-7}, \dots, x_t$ (each $16\times8\times8$) and actions
  $a_{t-7}, \dots, a_t$ (5 numbers each), each standardised with means and spreads of the training frames, flattened
  to $8\cdot1024 + 8\cdot5 = 8{,}232$ numbers. Frames before the episode start are padded (copy of the first latent,
  action = training mean). The window covers 0.35 s.
- **Network:** MLP, 3 hidden layers of 512, GELU.
- **Output:** one softmax over null and every (type, argument values) combination of the frozen schema: 16 event
  classes for the red schema, so one argmax decides both when and what.
- **Targets, from Qwen's log only** (type, arguments, `available_at` $=\tau$ seconds; no privileged data):
  - *raised cosine* (main): class $c$ gets $y_c(t) = \tfrac12\bigl(1+\cos\frac{\pi(t-\tau)}{W}\bigr)$ for
    $|t-\tau|\le W$, $W = 0.5$ s (10 frames);
  - *box* (ablation): $y_c(t) = 1$ on the 3 frames nearest $\tau$.
  - Overlaps: each class is capped at 1; if a frame's event classes sum above 1 they are scaled to sum to 1; null gets
    the remainder. Only Qwen's own times are used, so overlapping Qwen events just share a frame's target.
- **Loss:** soft-target cross-entropy $-\sum_c w_c\, y_c(t) \log p_c(t)$, with $w_c = 1$ for event classes and
  $w_\text{null} = 0.02$.
- **Firing:** class $c$ fires at frame $t$ when $c = \arg\max_k p_k(t)$, i.e. it beats null and every other class.
- **Memory write (UniMem rule):** a fired class is written only if it differs from the last written event. Null frames
  write nothing and do not reset the rule: grab, grab, grab → grab; grab, null, grab → grab; grab, place, grab →
  grab, place, grab. Qwen's log is passed through the same rule before comparison (it removes 35 of its 1,134
  training entries).

**Results (2026-11-12).** Truth = privileged events, scored like Qwen (±4 s; recall / precision); contents = exact
drawer contents at first reopening; held-out = 50 episodes from 4,500–4,999. "val vs Qwen" = F1 against Qwen's log on
the 48 Qwen-labelled episodes outside 0–499 that no student trained on (class level, ±2 s), the selection criterion
(no truth, no test episodes).

| Student | Train eps × steps (batch 512) | Final loss | Events / ep (held-out) | Held-out contents | in | out | open | close | val F1 vs Qwen |
|---|---|---|---|---|---|---|---|---|---|
| Qwen itself (500 eps 0–499) | — | — | 21 | 0.83 | 0.93 / 0.95 | 0.78 / 0.84 | 0.87 / 0.38 | 0.69 / 0.90 | — |
| cos (test run) | 50 × 10k | 0.040 | 35 | 0.76 | 0.98 / 0.86 | 0.70 / 0.65 | 0.76 / 0.20 | 0.70 / 0.64 | — (trained on them) |
| box (test run) | 50 × 10k | 0.004 | 18 | 0.50 | 0.60 / 0.90 | 0.44 / 0.94 | 0.70 / 0.26 | 0.58 / 0.72 | — |
| cos_500 | 500 × 10k | 0.079 | 51 | 0.54 | 0.99 / 0.68 | 0.73 / 0.53 | 0.62 / 0.11 | 0.77 / 0.47 | 0.410 |
| box_500 | 500 × 10k | 0.039 | 50 | 0.52 | 0.99 / 0.65 | 0.79 / 0.51 | 0.60 / 0.12 | 0.92 / 0.48 | 0.416 |
| cos_500_100k | 500 × 100k | 0.037 | 43 | 0.60 | 0.98 / 0.73 | 0.73 / 0.51 | 0.84 / 0.18 | 0.82 / 0.59 | 0.432 |
| **box_500_100k** (selected) | 500 × 100k | 0.010 | 34 | 0.54 | 0.86 / 0.78 | 0.62 / 0.64 | 0.82 / 0.23 | 0.76 / 0.66 | **0.437** |

The 500-episode students over-write: 34–51 events per episode against Qwen's 21. Cause: argmax **flicker**. In
box_500_100k, 54 % of written events come from a class that wins the argmax for only 1–2 frames (cos test student
28 %), and the write rule only drops *consecutive* repeats, so A, B, A flicker writes three events. Open question for
the user: a minimum run length before writing (not applied; it changes the user's firing rule).

**Merge rules (user go, 2026-11-12).** Tested offline on saved predictions (`scripts/event_memory_student_rules.py`; k = frames a
class must win in a row before it is written, G = no re-write of a class that last won < G frames ago). Raised-cosine
student `cos_500_100k`, held-out truth / val F1 vs Qwen:

| Rule | Events / ep | val F1 vs Qwen | Held-out contents | in | out | close |
|---|---|---|---|---|---|---|
| k 1, G 0 (original) | 43 | 0.43 | 0.60 | 0.98 / 0.73 | 0.73 / 0.51 | 0.82 / 0.59 |
| k 1, G 10 | 37 | 0.49 | 0.80 | 0.98 / 0.87 | 0.67 / 0.56 | 0.81 / 0.67 |
| k 2, G 10 | 32 | 0.50 | 0.82 | 0.98 / 0.92 | 0.70 / 0.63 | 0.77 / 0.75 |
| **k 2, G 40** (adopted, best val F1) | 28 | **0.52** | 0.78 | 0.96 / 0.93 | 0.68 / 0.64 | 0.76 / 0.83 |

The box student does not benefit (≤ 0.62; k ≥ 3 deletes its real events, which win only a few frames). Implemented as
`write_events` in `scripts/event_memory_student.py` (`label --min-run 2 --gap 40`, the defaults).

The older sketch, kept for reference:

$$u_t = g_\phi(x_{t-15:t},\ a_{t-16:t-1},\ \text{log}_{<t})$$

- $g_\phi$ is a small causal transformer over 16 recent SD3 latents and actions, plus cross-attention to the log
  so far. It never sees frames after t.
- **Heads:** write vs no-write (BCE, class-balanced) and one softmax per field (type and each argument). The
  cross-entropies are summed at write frames.
- **Write target:** the VLM's `available_at` frame, with a ±0.5 s tolerance band. At inference the student writes at
  the first frame where $p^{\text{write}}$ exceeds a threshold tuned on out-of-fold training predictions. After a
  write, a refractory period of one clip length applies. This is a generic rule that does not
  look at the codes, so repeats of the same code survive if they are farther apart than the refractory period.

## 8. Metrics (eval split)

**Primary: reveal windows.** Windows whose 16 targets include `first_open` and whose 8 context frames start after
the drawer closed, so the loading is not visible. On each, we draw 100 samples per episode with a fixed noise
seed and the 16-step sampler. The slot reader reads the colours in the imagined reveal frame:
- **Multiset accuracy:** P(imagined colours in the drawer = truth). Where in the drawer each cube sits is **not**
  scored (user, 2026-11-11): if the log doesn't say where, that is the VLM's limitation, not the world model's.
- Model $\hat H(Y \mid c)$ vs the data's $H(Y \mid \text{table})$, as in today's entropy run.
- Results are binned by **hidden-period length** (the delay, 50–400 steps).

**Secondary:**
- Latent MSE on reveal windows vs all windows, so that memory doesn't cost ordinary prediction.
- Writer errors (student vs Qwen, and both vs the privileged log): omissions, wrong codes, duplicates, write delay, VLM coverage (uncertain and
  unrepresentable counts).

**Interpretation:** $P_\text{ctx}$ vs $P_\text{txt}$ says whether the event log helps; $P_\text{txt}$ vs the truth
(multiset accuracy 1, entropy matching the data) says how far it falls short; the 50-episode Qwen-log check says how
much of the shortfall is the student. A weak $P_\text{txt}$ alone doesn't prove the codes are lossy: the world model
may not have learned to read memory (see the sparse-signal risk). The oracle log, later, gives the ceiling.

## 9. Order of work and cost

| Step | Work | GPU |
|---|---|---|
| 0 | Split script | none |
| 1 | **G1 Qwen**: discovery (30 eps), your schema review, causal annotation of 50 training eps, scoring, throughput | ~1 day on the 4090 |
| 2 | **G2** code-sufficiency classifier | minutes |
| 3 | VLM-annotate a **subset** of train (thinking on; user 2026-11-11) + 50 eval eps for the Qwen-log check. Measured (HF bf16, free 4090, 4 s clips, 1,500 thinking tokens): 9.8 s/clip at 256 px batch 4, 5.3 s at batch 8 → ~1,000 eps ≈ 13k clips ≈ 1–1.5 days; vLLM would be faster (not installed). The student labels the rest of train and all of eval | 1–2 GPU-days |
| 4 | Student (2-fold + full) | hours |
| 5 | $P_\text{txt}$ on student logs, 150k steps; then the 50-episode Qwen-log check ($P_\text{ctx}$ already done; oracle log later) | ~6–12 h on a 4090 slot |
| 6 | If drawercube says "sufficient": repeat on OGBar (continuous CoM) or 5-cup shell game, where words should struggle | later |

## 9b. First Qwen output (2026-11-11, preview, not G1)

Discovery prompt (generic, section 4a) on one whole training episode (ep 7, 256 px, 8 fps, 380 frames, 14k prompt
tokens, thinking on, cut at 6,000 thinking tokens, 172 s): `logs/qwen_discover_ep7.json`. Truth: two yellow cubes
loaded, drawer closed, purple and red moved and purple stacked on red, drawer opened, both yellows unloaded, closed.
Qwen listed exactly that sequence (yellow in, yellow in, close, purple moved, red moved, "red under purple", open,
yellow out, yellow out, close), with times about 2–3 s early. Errors: it called the close "insert drawer front (white
object)", and its schema has no formal argument fields (colour/destination only appear in the occurrence list).

## 10. Decisions for you

1. **The scoring map (G1 only):** to score Qwen, one person has to map its discovered event types onto the
   privileged event log once. Is it acceptable that a human writes this map, given that it never feeds back into
   the vocabulary or prompts?
2. ~~Slot positions~~ **Decided (user, 2026-11-11):** not scored; only the multiset of colours.
3. ~~Annotator resolution~~ **Decided (user, 2026-11-11): VLM at 512 px**; world model and student at 64 px.
4. ~~Other memory types~~ **Decided (user, 2026-11-11):** this plan is $P_\text{txt}$ only; see the taxonomy in section 1a.

# Shell game datasets for the world-model memory benchmark

**Status (2026-11-05, latest): every shell-game eval is now scored as the majority of K = 16 imagined rollouts
per question** (section 5; v2, fit3 and inference alike). The DreamerV3 0–3 checkpoint is re-scored that way in
section 8, with a seed-stability check. K = 1 (rollout 0) stays in every CSV as a secondary column.

**Status (2026-11-05, later): two more evals, fit3 and inference (sections 6, 7).** `data/shellgame_fit3.zarr` (162
episodes, eval-v2 layout) and `data/shellgame_infer.zarr` (480 B + 240 A episodes, layout `infer`), both
`complete: true` after every check; scored with `scripts/eval_shellgame.py --fit3` / `--infer`.

**Status (2026-11-05): the eval is now v2.** `data/shellgame_eval_v2.zarr` (1,831 episodes, 203,420 context frames +
65,916 branch frames, 0.11 GB, `complete: true`, by `scripts/generate_shellgame_eval_v2.py` with
`configs/shellgame/eval_v2.yaml`) replaces `data/shellgame_eval.zarr`, which is kept but **superseded** (sections 3, 5).

**Status (2026-11-04): generated, all checks passed, both stores `complete: true`.** `data/shellgame_train.zarr` (7,200 episodes, 415,440 frames, 0.18 GB) and `data/shellgame_eval.zarr` (1,984 episodes, 263,392 frames, 0.11 GB), by `scripts/generate_shellgame.py`. One deviation: the replay check allows +-1 on under 1% of pixels, because EGL rendering with the scene's 16x multisampling differs by that much run to run on this GPU. Training and eval stores for the long-context and generalisation axes of the
[proposal](https://claude.ai/artifact/KmQnRV6VqcNkUK3L539Rgx). Data is (o, a) only for training; labels are stored for scoring.

## 1. Episode

Three identical cups, one ball. Every episode is a fixed sequence of phases, with no random timing anywhere:

| Phase | Frames | Action per frame | What happens |
|---|---|---|---|
| settle | 2 | `[0,0,0]` | Cups stand down over the ball (closed start). |
| start lift | 4 up + 4 shown | the start action | The lifted cups rise and stay up. |
| start lower | 4 | `[0,0,0]` | They come back down. |
| swaps | 6 per swap, back to back | `[0,0,0]` | n swaps of slot pairs; no gaps, no slack. |
| end lift k (k = 1..L) | 4 up + 4 shown | one-hot of the lifted slot | One cup rises and stays up. |
| end lower k | 4 | `[0,0,0]` | It comes back down. |
| tail | 2 | `[0,0,0]` | |

- **Action** is 3 bits, one per slot, left to right: `[0,0,0]` no-op, `[1,0,0]` lift left, …, `[1,1,1]` lift all.
- **Start action** is one of 4: `[1,1,1]`, `[1,0,0]`, `[0,1,0]`, `[0,0,1]`. A single lift may or may not cover the ball.
- **Swaps** are given as slot pairs (0↔1, 0↔2, 1↔2), any pair, repeats allowed. 3^n sequences of length n.
- **End lifts** are 1, 2 or 3 single-cup lifts of different slots, in order: 3 + 6 + 6 = 15 sequences.
- The lift action lands on the first frame of the rise, while the cup is still down, as in memtest4.
- Frame counts and geometry come from the config; the values above are the defaults. Render settings (224 px, camera,
  colours, cup mesh) are those of [configs/data/memtest0.yaml](../configs/data/memtest0.yaml).

## 2. Training store: every combination, 0–3 swaps

3 ball slots × 4 start actions × 3^n swap sequences × 15 end sequences = 180 × 3^n episodes.

| n | 0 | 1 | 2 | 3 | total |
|---|---|---|---|---|---|
| episodes | 180 | 540 | 1,620 | 4,860 | **7,200** |

Every combination appears exactly once. Episode order is shuffled with a fixed seed.

## 2b. Training store with 0–5 swaps (second DreamerV3 run)

`data/shellgame_train05.zarr`, config [configs/shellgame/train05.yaml](../configs/shellgame/train05.yaml), same
generator (`scripts/generate_shellgame.py --split train --config configs/shellgame/train05.yaml`), master seed 0.
Generated 2026-11-05, every check passed, `complete: true`: 7,200 episodes, 500,028 frames, 0.22 GB (0.43 KB/frame).

- **Space:** every (ball 3 × start action 4 × swap sequence of n = 0..5 × end sequence 15) = 180 × 364 = 65,520.
- **7,200 drawn uniformly without replacement** from the whole space (as many episodes as §2), store order = draw
  order. So n is in proportion to 3^n (67% with 5 swaps; §2 has 67.5% with 3). Everything else is §2's: phases,
  actions, render settings, layout (`swap_pairs` padded to 5), labels incl. `lifts/`, Zstd level 22.
- Longest episode 16 + 6·5 + 12·3 = **82 frames** (1,939 episodes); shortest 28.

  | n | 0 | 1 | 2 | 3 | 4 | 5 | total |
  |---|---|---|---|---|---|---|---|
  | episodes | 20 | 70 | 208 | 523 | 1,576 | 4,803 | **7,200** |
  | expected (7,200 × 180·3^n / 65,520) | 19.8 | 59.3 | 178.0 | 534.1 | 1,602.2 | 4,806.6 | |

- Checks (in the generator): 7,200 distinct tuples of the space, equal to the seeded draw; every marginal (n, start
  action, end sequence, ball start) within 4 sd of its expected count under sampling without replacement (max
  |z| = 2.41); labels rebuild; ball pixels at all 23,082 lifts; replay within the renderer's ±1 noise. The 64 px
  detector is right on 15,882 / 15,882 end lifts.

## 3. Eval store v2: three single-cup branches per episode, 0–30 swaps

`data/shellgame_eval_v2.zarr`, config [configs/shellgame/eval_v2.yaml](../configs/shellgame/eval_v2.yaml), generator
[scripts/generate_shellgame_eval_v2.py](../scripts/generate_shellgame_eval_v2.py) (master seed 1).

- **Episodes are unique (ball_start, swap sequence) pairs**: 3 × 3^n per swap count n. All of them when there are
  at most 64, else 64 drawn without replacement with the seed:

  | n | 0 | 1 | 2 | 3 … 30 | total |
  |---|---|---|---|---|---|
  | episodes | 3 | 9 | 27 | 64 each | **1,831** |

- **The start lift is noise**: per episode, drawn at random (seeded, separate stream) between `[1,1,1]` and the
  one-hot of the ball's start slot, so it always shows the ball (923 lift-all, 908 single).
- **Real context** = settle + start lift + start lower + all swaps: 14 + 6n frames, ending on the last swap frame
  (the last start-lower frame for n = 0). In every training episode the first end lift starts on exactly the next
  frame (checked on all 7,200), with no idle frames.
- **Three branches from that point, one per cup**: action `[1,0,0]` / `[0,1,0]` / `[0,0,1]` for 8 frames, then
  `[0,0,0]` for 4 (4 rise + 4 shown + 4 lower: a training end lift). Exactly one branch has the ball (the final
  ball slot). The real frames of all three branches are stored, so every question has a ground-truth render.
- Contexts with n ≤ 3 are those of training episodes (fit); n = 4–30 are unseen lengths.
- Checks (all passed, in the generator): per-n counts; pairs unique within n and complete for n ≤ 2; start
  actions; every stored array rebuilds from `build_episode`; exactly one `ball_here` per episode, = `final_slot`;
  the context ends where specified and matches the training layout; 224 px ball pixels in the lifted cup's columns
  iff `ball_here`, none elsewhere, none while every cup is down; the scoring detector at 64 px (the Dreamer loader's
  PIL BOX resize) is right on **5,493 / 5,493** real-branch questions (ball branches ≥ 52 mean pixels, empty
  ones 0); replay of 20 episodes within the renderer's ±1 noise.

**Superseded: eval store v1** (`data/shellgame_eval.zarr`, `configs/shellgame/eval.yaml`, kept, do not score on it).
64 distinct (ball, start, sequence, end-lift sequence) episodes per n = 0..30 (1,984), start shows the ball, with
logged end lifts 1–3; scored at the logged lifts. Replaced by v2 (user decision, 2026-11-05).

## 4. Store layout (zarr v2, flattened, as `Memtest4Recorder`)

**Compression: lossless, the smallest available.** `rgb` uses numcodecs `Zstd(level=22)` on whole 512-frame chunks
(pilot, 224 px: 0.45 KB per frame train-like and 0.44 eval-like, against 1.35 for `Zstd(level=19)`, 12.5 for
`Blosc(cname="zstd", clevel=9, shuffle=Blosc.BITSHUFFLE)` and 62 for the old lz4 default; its 128 MB window spans a whole
chunk, so repeated frames are nearly free). Decoding runs at about 26,000 frames/s per process. Every chunk is read
back and compared bit for bit with the rendered frames when written. Measured: train 0.44 KB/frame (0.18 GB), eval 0.43 KB/frame (0.11 GB).

Per frame: `rgb (T,224,224,3) uint8`, `action (T,3) uint8`, `phase (T,) uint8`, `ball_slot (T,) uint8`.

Per episode: `episode_ends`, `ball_start`, `start_action (E,3)`, `n_swaps`, `swap_pairs (E, max_n, 2)` padded with −1,
`end_lifts (E,3)` padded with −1, `start_shown (E,)` (1 if the start reveals the ball's slot).

Per scored lift, in group `lifts/`: `episode`, `k` (1..3), `slot`, `onset_frame`, `ball_here`.

**Eval v2 layout** (`attrs['layout'] = 'eval_v2'`). Per context frame: `rgb (T,224,224,3)`, `action (T,3)`, `phase`,
`ball_slot`. Per episode: `episode_ends` (context only), `context_len`, `ball_start`, `start_action (E,3)`,
`n_swaps`, `swap_pairs (E,30,2)` padded with −1, `final_slot`, `start_shown` (all 1). Group `branches/`, axes
(episode, cup slot 0..2, branch frame 0..11): `rgb (E,3,12,224,224,3)` (chunks of 8 episodes), `action (E,3,12,3)`,
`phase`, `ball_slot (E,3,12)`, `ball_here (E,3)`, `slot (E,3)`. Same compressor (Zstd level 22) and render settings.
Measured 0.40 KB/frame, 0.11 GB.

Labels (`ball_slot`, `ball_start`, `swap_pairs`, `lifts/*`) are for scoring only; training loaders read `rgb` and `action`.
Attributes: the full config, master seed, git commit, and the phase name → id map.

## 5. Scoring (eval v2), and the standard for every shell-game eval

`scripts/eval_shellgame.py --v2` (`info_gathering.shellgame_score.ShellgameEvalV2`). The same rules apply to fit3
and inference (sections 6–8).

- The frozen model observes the real context, then from that one state imagines the three branches separately
  (the branch actions above). DreamerV3 uses **sampled** latents: the posterior at the last context frame is one
  sample per episode, and each branch rolls the prior forward with a sampled categorical latent per step; frames
  are the decoder's mean. Say which mode beside every number.
- **K = 16 rollouts per question (the standard).** From that same posterior state each branch is imagined
  K = 16 times, independently (the prior is sampled afresh at every step of every rollout). The detector (next
  bullet) looks at each rollout; **p̂ = fraction of the 16 rollouts in which it sees a ball**.
- **Answer = majority: "ball" iff p̂ ≥ 1/2. A tie (8 of 16) counts as ball** (`majority_vote`: 2 · count ≥ K).
  Why ≥ rather than >: inference B used ≥ 1/2 from the start, and one rule must hold everywhere; a model whose
  rollouts split evenly between two cups then says "ball" at both and fails exact find, so a tie is not rewarded.
- Detector: a frozen ball-colour detector (`min(R, G) − B > 0.15`, mean ≥ 10 pixels at 64 px) in the lifted
  cup's image region on the branch's fully shown frames (branch frames 4–7) of each decoded rollout.
- Each branch is a question, "is the ball under this cup?", 3 per episode, 5,493 in all.
- **Primary: F1 on "yes"** on the majority answers, pooled over every question. Reference: always-yes F1 = 0.5.
- **Secondary: exact find rate**, per episode: the ball's branch is "ball" and neither other branch is.
  Reference: 1/3 = a memoryless model that commits to one random cup (all its rollouts agree). A memoryless model
  whose rollouts put the ball under a random cup each time (p̂ ≈ 1/3 at every cup) almost never reaches a
  majority: exact find ≈ 0.10, F1 ≈ 0.18 (P(Binomial(16, 1/3) ≥ 8) = 0.127).
- **K = 1 (secondary, the old score)**: rollout 0 alone, kept as the `k1_*` columns of every summary CSV (and
  `sample0_ball` per question). Not a headline.
- **Imagination seed** (record it): `torch.manual_seed(0)` right after the model is loaded, before the first
  rollout; then batches of 16 episodes (`--batch-size 64` // 4) in context-length order. `--seed s` gives a side
  run (folder suffix `_seed<s>`). Compare models only under the same K, seed protocol and store.
- Per question in `per_question.csv`: `K`, `n_ball` (rollouts showing a ball), `p_hat`, `majority_ball`,
  `sample0_ball`, pixel counts, `real_ball`, `sample0_mse`; so a calibration / Brier view is possible later.
- Per-question accuracy (always-no = 2/3) in the CSV only.
- 95% CIs: percentile bootstrap over episodes (an episode's 3 questions stay together), 2,000 resamples, seed 0,
  for every n and for buckets 0–3, 4–10, 11–20, 21–30 (headline 4–30). They resample episodes, not rollouts.
- Sanity row: the same scorer on the real branch frames gives F1 1.0 and exact find 1.0.
- `--K 1` gives the old one-rollout score as the primary column (folder `<eval>_k1`). Outputs:
  `<run>/eval_shellgame/v2_all_k16/` (`f1_by_swaps.csv`, `buckets.csv`, `per_question.csv`,
  `f1_exact_by_swaps.{png,pdf}`, `summary.json`, `examples.mp4`); wandb `k16/eval_v2/*`. Episodes per batch:
  16 (768 rollouts), peak 3.5 GB allocated on the RTX 3060 Ti.

**Superseded (v1):** F1 on "yes" at the logged end lifts of `data/shellgame_eval.zarr`, first lift (primary) and all
lifts, imagining from the frame before the first end-lift onset (`eval_shellgame.py` without `--v2`).

## 6. fit3: eval v2 on every 3-swap training prefix (long-context axis, in distribution)

`data/shellgame_fit3.zarr`, config [configs/shellgame/fit3.yaml](../configs/shellgame/fit3.yaml), generator
[scripts/generate_shellgame_eval_v2.py](../scripts/generate_shellgame_eval_v2.py) `--config configs/shellgame/fit3.yaml`
(the eval-v2 generator, split `fit3`; `shellgame.fit3_episodes`). Layout `eval_v2` (section 4) with `swap_pairs`
padded to 3, so `ShellgameEvalV2` reads it unchanged. 162 episodes, 5,184 context + 5,832 branch frames, 4.7 MB.

- **Episodes:** every (ball_start, 3-swap sequence) pair (81), each twice: start `[1,1,1]`, then the one-hot of the
  ball's start slot (both show the ball). All are training-episode prefixes. Order: pair index, then start.
- **Protocol and metrics: eval v2's** (sections 3, 5): context to the last swap frame (32 frames); three single-cup
  branches, majority of K = 16 sampled rollouts each; F1 on "yes" pooled over the 3 questions per episode, exact find per episode,
  per-question accuracy; 95% bootstrap over episodes (2,000, seed 0). Also split by start type (81 each).
- **Checks** (all passed): 162 episodes, each pair exactly twice (once per start), all 81 pairs; labels rebuild from
  `build_episode`; context ends at 14 + 6·3 on a swap frame and the training store's first end lift starts on the
  next frame; 224 px ball pixels iff `ball_here`; detector at 64 px right on **486 / 486** real-branch questions;
  replay within ±1.

## 7. Inference: the ball is never shown at the start

`data/shellgame_infer.zarr`, config [configs/shellgame/infer.yaml](../configs/shellgame/infer.yaml), generator
[scripts/generate_shellgame_infer.py](../scripts/generate_shellgame_infer.py) (`shellgame.build_infer_episode`,
`build_infer_a_episode`, `ShellgameInferRecorder`). 39,984 frames, 19 MB (0.47 KB/frame), Zstd level 22.

**Common context:** settle, a **start lift of ONE cup that does not hold the ball** (one-hot, shown empty), start
lower, n swaps, n = 0..3. That cup is tracked through the swaps: `elim_slot`. The ball is under one of the two other
slots, uniformly over the episode list (as in training, where every such episode exists).

**Variant A** ("one empty lift"): context ends on the last swap frame (14 + 6n frames, as eval v2). Three
single-cup branches (as eval v2). Ideal belief: 0 at `elim_slot`, 1/2 at each other slot. Episodes: every
(ball_start, elim_start ≠ ball_start, swap sequence) = 3 × 2 × 3^n: **6, 18, 54, 162 (240)**.

**Variant B** ("empty start lift + one real end lift"): the context continues with **one real end lift** of
`end_slot ≠ elim_slot` (12 frames: one-hot for 8, `[0,0,0]` for 4; exactly a training end lift) and ends on its last
frame (26 + 6n frames). In every training episode with ≥ 2 end lifts the second one starts on exactly the next frame
(checked on all 5,760). Two branches: the slots not just lifted (`elim_slot` and the remaining one; training never
re-lifts a cup within one end sequence). Case **inferred** (`case` 0): the end lift was empty, so the ball is under
the remaining slot. Case **seen** (1): the end lift showed the ball, so neither branch has it. Episodes: every A
episode × the 2 end slots ≠ `elim_slot`: **12, 36, 108, 324 (480)**, exactly half inferred per n (6/6, 18/18,
54/54, 162/162). Every B branch (with its end lift) is a training episode's `(end_slot, slot)` end sequence.

**Layout** (`attrs['layout'] = 'infer'`). A's contexts are prefixes of B's, so only B's context frames are stored
and A is derived by cutting: A episode a uses B episode `a/episode[a]` = 2a (B episodes 2a and 2a + 1 share it)
for its first `a/context_len[a]` = 14 + 6n frames.
- Root, per context frame (B): `rgb`, `action`, `phase`, `ball_slot`. Per B episode: `episode_ends`, `context_len`
  (26 + 6n), `a_context_len` (14 + 6n), `a_episode`, `ball_start`, `start_action (E,3)`, `n_swaps`,
  `swap_pairs (E,3,2)`, `elim_start_slot`, `elim_slot`, `final_slot`, `end_slot`, `end_ball`, `case`
  (0 inferred, 1 seen), `start_shown` (all 0).
- `branches/` (B), axes (episode, branch 0..1, frame 0..11): `rgb (480,2,12,224,224,3)`, `action`, `phase`,
  `ball_slot`, `ball_here (E,2)`, `slot (E,2)` (the two slots ≠ `end_slot`, ascending).
- `a/`: `episode`, `context_len`, `ball_start`, `start_action`, `n_swaps`, `swap_pairs`, `elim_start_slot`,
  `elim_slot`, `final_slot`, `start_shown`; `a/branches/` as eval v2's (240, 3, 12, …), slot j = branch j.

**Checks** (all passed, in the generator): counts per n and variant; A and B unique and complete; `a/episode` = 2a
and B 2a, 2a + 1 extend A a; start action = one-hot of `elim_start_slot` ≠ `ball_start` everywhere,
`start_shown` 0; every stored array rebuilds from `build_episode`; A's context = the prefix of B's (poses too);
`elim_slot`, `final_slot` = the start slots tracked through the swaps, `elim_slot` never holds the ball, `end_slot`
≠ `elim_slot`, `end_ball` = (`end_slot` = `final_slot`), `case` seen iff `end_ball`; B `ball_here`: inferred → the
remaining slot only, seen → none; branch actions and phases = a training end lift; A context ends on the last swap
frame, B on `end_lower`, with B frames 14 + 6n … 25 + 6n = the real end lift; against the training store (second end
lift starts at first onset + 12 with the same 12 actions); 224 px: **no ball pixels in any of the 14,064 frames
before the end lift** (the start lift is empty), ball pixels in the lifted cup's columns iff the ball is there, none
elsewhere, empty branches have none in any frame; **detector at 64 px right on every real question: A 720 / 720,
B 960 / 960, B's real end lift 480 / 480**; replay of 20 B episodes + 10 A branch sets within ±1.

## 8. Scoring fit3 and inference; DreamerV3 re-scored with the K = 16 standard

`scripts/eval_shellgame.py --fit3` and `--infer` (`info_gathering.shellgame_score`: `summarize_fit3`,
`ShellgameInfer`, `score_infer_a`, `score_infer_b`, `summarize_infer_a`, `summarize_infer_b`). Both use section 5's
standard (K = 16 rollouts per question, majority answer, imagination seed 0) and read eval v2's `v2_all_k16/` for
their reference columns, so run `--v2` first. Outputs under `<run>/eval_shellgame/fit3_k16/` and `infer_k16/`;
figures `figures/shellgame/dreamerv3_fit3`, `dreamerv3_infer_a`, `dreamerv3_infer_b` (.png, .pdf); wandb keys
`k16/fit3/*`, `k16/infer/*`.

- **fit3:** section 5's scorer; `by_start.csv` (all starts, lift all, single cup; majority columns, `k1_*`, `real_*`),
  `per_question.csv`. Headline: exact find over all 162, majority of 16.
- **Inference A:** each branch rolled out K = 16 times; **p̂** = fraction of the 16 rollouts in which the detector
  sees a ball (no vote: A is scored on p̂ itself). Per n and pooled: mean p̂ at the eliminated slot, at the ball's
  slot and at the other candidate; **Brier score vs the ideal belief** = mean over the 3 branches of (p̂ − q)²,
  q = (0, 1/2, 1/2) on (eliminated, ball, other), averaged over episodes. References: ideal belief 0; uniform 1/3 →
  1/18 ≈ 0.056; always the ball's true slot (= the real future frames) → (0 + 2 · 1/4) / 3 = 1/6 ≈ 0.167.
  `a_by_n.csv`.
- **Inference B:** the same K = 16 rollouts per branch; **majority vote** (ball iff p̂ ≥ 1/2, the headline) and
  **K = 1** = rollout 0 (secondary). Exact find per episode = both branches right (inferred: the remaining slot
  shows the ball and `elim_slot` none; seen: neither shows one; a model that never draws a ball scores 1.0 on seen
  and 0 on inferred). F1 on "yes" (only inferred cases have a yes; NaN on seen-only subsets) and per-question
  accuracy. By case (all, inferred, seen) × n (each, pooled 0–3) × vote, plus the real-frame row.
  `b_by_n_case.csv`; `per_question.csv` holds both variants (p̂, `n_ball`, majority and rollout-0 verdicts, real
  verdict, role). The B figure's control line is eval v2's 0–3 exact find under the same vote.
- 95% CIs: percentile bootstrap over episodes, 2,000 resamples, seed 0. Imagination: sampled latents, decoder mode;
  `torch.manual_seed(0)` after loading the model, then A, then B, in context-length order, 16 episodes per batch.

### DreamerV3 seed 0, step 85,000, 64 px, sampled latents: K = 16 standard vs the old K = 1 (re-scored 2026-11-05)

New = all three evals on one device (RTX 3060 Ti, GPU 1) with imagination seed 0, majority of K = 16; its rollout-0
column is the K = 1 score of the same run. Old = the first K = 1 runs (`v2_all/`, `fit3/`, `infer/`, RTX 4090,
`torch.manual_seed(0)` before loading; the infer K = 16 numbers there are the same protocol on the other GPU). Old
folders are kept untouched. Metrics: F1 on "yes" pooled over questions; exact find per episode; [95% CI] =
percentile bootstrap over episodes (2,000). N = episodes.

| Eval v2 bucket (N) | F1, majority of 16 | F1, K = 1 (rollout 0) | F1, old K = 1 (4090) | exact find, majority of 16 | exact find, K = 1 (rollout 0) | exact find, old K = 1 (4090) |
|---|---|---|---|---|---|---|
| 0–3 (103) | **0.927** [0.886, 0.960] | 0.599 [0.517, 0.674] | 0.705 [0.623, 0.774] | **0.864** [0.796, 0.923] | 0.408 [0.311, 0.505] | 0.553 [0.456, 0.641] |
| 4–10 (448) | **0.828** [0.796, 0.855] | 0.609 [0.569, 0.642] | 0.578 [0.539, 0.616] | **0.714** [0.670, 0.752] | 0.415 [0.368, 0.458] | 0.384 [0.339, 0.429] |
| 11–20 (640) | **0.744** [0.713, 0.774] | 0.567 [0.535, 0.601] | 0.535 [0.500, 0.566] | **0.605** [0.567, 0.644] | 0.381 [0.345, 0.419] | 0.322 [0.287, 0.358] |
| 21–30 (640) | **0.686** [0.652, 0.719] | 0.541 [0.507, 0.575] | 0.540 [0.505, 0.573] | **0.537** [0.500, 0.577] | 0.355 [0.319, 0.392] | 0.356 [0.319, 0.394] |
| **4–30, headline (1,728)** | **0.746** [0.728, 0.764] | 0.569 [0.549, 0.590] | 0.548 [0.529, 0.568] | **0.608** [0.586, 0.630] | 0.380 [0.356, 0.405] | 0.351 [0.329, 0.373] |
| 0–30 (1,831) | 0.758 [0.740, 0.774] | 0.571 [0.551, 0.589] | 0.557 [0.537, 0.577] | 0.623 [0.600, 0.644] | 0.382 [0.359, 0.404] | 0.362 [0.340, 0.384] |

| fit3 (N) | F1, majority of 16 | F1, K = 1 (rollout 0) | F1, old K = 1 | exact find, majority of 16 | exact find, K = 1 (rollout 0) | exact find, old K = 1 |
|---|---|---|---|---|---|---|
| **all starts (162)** | **0.917** [0.883, 0.948] | 0.662 [0.604, 0.720] | 0.667 [0.608, 0.720] | **0.846** [0.790, 0.901] | 0.481 [0.407, 0.556] | 0.481 [0.407, 0.556] |
| lift all (81) | 0.921 [0.872, 0.962] | 0.667 [0.587, 0.743] | 0.654 [0.575, 0.726] | 0.852 [0.765, 0.926] | 0.481 [0.370, 0.593] | 0.432 [0.321, 0.543] |
| single cup (81) | 0.913 [0.859, 0.955] | 0.658 [0.575, 0.738] | 0.679 [0.591, 0.761] | 0.840 [0.753, 0.914] | 0.481 [0.383, 0.580] | 0.531 [0.420, 0.642] |

| Inference A, pooled 0–3 (240) | mean p̂ eliminated | mean p̂ ball | mean p̂ other | Brier vs ideal [95% CI] |
|---|---|---|---|---|
| new (3060 Ti, seed 0) | 0.131 | 0.317 | 0.319 | **0.0465** [0.0434, 0.0494] |
| old (4090, seed 0) | 0.127 | 0.331 | 0.319 | 0.0448 [0.0421, 0.0477] |

| Inference B, pooled 0–3, exact find | inferred (240) | seen (240) | all (480) |
|---|---|---|---|
| **majority of 16 (new, headline)** | **0.779** [0.725, 0.829] | 1.000 [1.000, 1.000] | 0.890 [0.860, 0.917] |
| K = 1, rollout 0 (new) | 0.408 [0.346, 0.471] | 0.867 [0.821, 0.908] | 0.638 [0.594, 0.681] |
| majority of 16 (old, 4090) | 0.808 [0.754, 0.854] | 1.000 [1.000, 1.000] | 0.904 [0.877, 0.929] |
| K = 1, rollout 0 (old, 4090) | 0.512 [0.450, 0.575] | 0.867 [0.821, 0.908] | 0.690 [0.650, 0.731] |

The detector on the real branch frames scores 1.0 everywhere. Per-n rows: `f1_by_swaps.csv`, `a_by_n.csv`,
`b_by_n_case.csv`. Under the majority answer the remaining eval-v2 misses are mostly "no cup reaches a majority"
(27–42% of unseen-length episodes), not a ball under the wrong cup (≤ 3%); figure `dreamerv3_eval_v2_failure_modes`.

### Rollout noise and the seed-stability check

The episode-bootstrap CIs resample episodes but not the sampled latents. With K = 1, re-scoring the same checkpoint
with another imagination seed or on another GPU (fp16 arithmetic changes the categorical samples, so a new GPU acts
like a new seed) moves the numbers by about ±0.05, and by up to 0.15 on the 103-episode 0–3 bucket. Earlier
K = 1 re-scores (pooled; RTX 3060 Ti unless noted; seeds set before loading the model). The inference columns use
the current batching (16 episodes) and are reproduced exactly by the new seed-0 and seed-1 runs; the fit3 columns
used 64 episodes per batch, so their samples differ from the new runs':

| run | fit3 exact find | fit3 F1 | A Brier | B inferred, K = 1 | B inferred, majority of 16 | B seen, K = 1 |
|---|---|---|---|---|---|---|
| 4090, seed 0 (old logged run) | 0.481 | 0.667 | 0.0448 | 0.512 | 0.808 | 0.867 |
| 3060 Ti, seed 0 | 0.506 | 0.684 | 0.0465 | 0.408 | 0.779 | 0.867 |
| 3060 Ti, seed 1 | 0.463 | 0.660 | 0.0431 | 0.458 | 0.775 | 0.892 |
| 3060 Ti, seed 2 | 0.574 | 0.743 | 0.0463 | 0.504 | 0.812 | 0.900 |

(The fit3 rows above are K = 1 runs before the standard; with the standard, fit3's K = 1 column is 0.481 / 0.662 at
seed 0.)

**Stability check of the K = 16 standard** (eval v2, all 1,831 episodes, RTX 3060 Ti, imagination seeds 0, 1, 2;
`v2_all_k16`, `v2_all_k16_seed1`, `v2_all_k16_seed2`; range = max − min over the 3 seeds; the K = 1 columns are
rollout 0 of the same runs):

| bucket (N) | F1, majority of 16 (seeds 0 / 1 / 2) | range | F1, K = 1 | range | exact find, majority of 16 | range | exact find, K = 1 | range |
|---|---|---|---|---|---|---|---|---|
| 0–3 (103) | 0.927 / 0.949 / 0.960 | 0.033 | 0.599 / 0.656 / 0.703 | 0.104 | 0.864 / 0.903 / 0.922 | 0.058 | 0.408 / 0.485 / 0.534 | 0.126 |
| 4–10 (448) | 0.828 / 0.843 / 0.828 | 0.015 | 0.609 / 0.585 / 0.594 | 0.024 | 0.714 / 0.730 / 0.714 | 0.016 | 0.415 / 0.395 / 0.406 | 0.020 |
| 11–20 (640) | 0.744 / 0.742 / 0.739 | 0.006 | 0.567 / 0.561 / 0.559 | 0.008 | 0.605 / 0.597 / 0.597 | 0.008 | 0.381 / 0.372 / 0.362 | 0.019 |
| 21–30 (640) | 0.686 / 0.677 / 0.695 | 0.018 | 0.541 / 0.526 / 0.528 | 0.016 | 0.537 / 0.536 / 0.547 | 0.011 | 0.355 / 0.347 / 0.347 | 0.008 |
| **4–30 (1,728)** | 0.746 / 0.746 / 0.748 | **0.001** | 0.569 / 0.554 / 0.557 | 0.015 | 0.608 / 0.609 / 0.609 | **0.001** | 0.380 / 0.369 / 0.368 | 0.012 |
| 0–30 (1,831) | 0.758 / 0.760 / 0.762 | 0.004 | 0.571 / 0.560 / 0.565 | 0.011 | 0.623 / 0.625 / 0.626 | 0.004 | 0.382 / 0.375 / 0.377 | 0.007 |

Also seed 1 for the small evals (`fit3_k16_seed1`, `infer_k16_seed1`): fit3 exact find 0.846 → 0.901, F1 0.917 →
0.948 (K = 1: 0.481 → 0.580); A Brier 0.0465 → 0.0431; B inferred majority 0.779 → 0.775 (K = 1: 0.408 → 0.458),
B seen majority 1.000 → 1.000.

- The headline (4–30) moves by 0.001 with K = 16 against about 0.012–0.015 with K = 1 at the same seeds, and every
  bucket of ≥ 448 episodes moves by ≤ 0.02. Of the 5,493 questions, 616 change their majority verdict between
  seeds 0 and 1 against 1,844 for rollout 0.
- **The small sets still move**: the 0–3 bucket (103 episodes) by up to 0.06 and fit3 (162) by 0.055 in exact
  find, about the half-width of their bootstrap CIs. K does not remove the noise of the **single posterior sample**
  at the last context frame (one per episode, shared by all 16 rollouts), which a new seed redraws; it matters most
  where the model's p̂ sits near 1/2. Treat differences under about 0.06 on these two sets as noise, or average
  over imagination seeds.
- Majority of 16 sits far above K = 1 (0.61 vs 0.38 exact find on 4–30): the model usually puts more mass on the
  right cup than on the others, but a single rollout often draws a ball elsewhere or none. Keep that in mind when
  comparing with numbers scored at K = 1.

Scoring runs on GPU 1 (`CUDA_VISIBLE_DEVICES=1`, peak 3.5 GB allocated; the decoder runs in chunks of 128
rollouts, `RENDER_CHUNK`). Wall time on the 3060 Ti, including model loading: about 1–1.5 minutes for eval v2 and under
30 s each for fit3 and inference.

**The 0–5 DreamerV3 run (in progress on GPU 0 when the standard changed).** `scripts/dreamerv3_shellgame_chain.sh`
was not edited. Its final step calls `eval_shellgame.py --v2 --out $LOGDIR/eval_shellgame/v2_all`, which now
defaults to K = 16 with the majority answer on GPU 0; that folder's `summary.json` records K, seed and device. For
results comparable with the 0–3 run, score it on GPU 1 with the official seed (all three evals, in this order):

    R=logdir/world_model/dreamerv3_shellgame05/2026-11-05_12-29-11_seed0
    for e in --v2 --fit3 --infer; do
      CUDA_VISIBLE_DEVICES=1 ~/.pixi/bin/pixi run python scripts/eval_shellgame.py $e \
        --checkpoint $R/checkpoints/wm_latest.pt --figure-name dreamerv3_05
    done

(`--v2` writes `$R/eval_shellgame/v2_all_k16/`, which fit3 and infer read, then `fit3_k16/` and `infer_k16/`;
`--figure-name dreamerv3_05` writes `figures/shellgame/dreamerv3_05_*` so the 0–3 run's `dreamerv3_*` figures stay;
wandb `k16/*` in the 0–5 run's own wandb run, read from its checkpoint.)

---

## Subagent brief

You are generating the two stores above. Read this whole doc, then
[src/info_gathering/memtest4.py](../src/info_gathering/memtest4.py),
[src/info_gathering/choreography.py](../src/info_gathering/choreography.py),
[src/info_gathering/rendering.py](../src/info_gathering/rendering.py) and
[scripts/build_all_orders_data.py](../scripts/build_all_orders_data.py) for the conventions to copy.

**Write**
1. `src/info_gathering/shellgame.py`: `build_episode(cfg, ball_start, start_action, swap_pairs, end_lifts)` returns
   per-frame poses, actions, phases and labels, fully determined by its arguments (no rng). Reuse `hold`,
   `vertical_move`, `swap_arc`. Keep memtest4's check that the tracked `ball_slot` matches the ball's resting position.
   Add a recorder for the layout in §4.
2. `scripts/generate_shellgame.py --split train|eval --out … [--limit N]`: enumerates (train) or samples (eval) the
   episode list, renders with EGL, writes the store, runs the checks below.
3. `configs/shellgame/train.yaml`, `configs/shellgame/eval.yaml`: render settings copied from memtest0.yaml plus the
   frame counts in §1. Not under `configs/data/`, which `.gitignore` hides.
4. `tests/test_shellgame.py`: counts per n, uniqueness, `start_shown` logic, `ball_here` against a hand-worked example.

**Order of work**
1. Write the code and tests; `pixi run pytest -q tests` must pass.
2. **Pilot:** 100 training episodes to `data/shellgame_pilot.zarr`. Measure bytes per frame on disk and extrapolate
   both stores. The disk has about 46 GB free: if the two stores together would exceed 30 GB, stop and report.
3. Render preview MP4s to `data/videos_shellgame/`: one training episode per n (0–3) for each start type, and eval
   episodes at n = 0, 5, 10, 20, 30. Look at frames from them: the ball must be visible under a raised cup only when
   `ball_here` says so.
4. Generate `data/shellgame_train.zarr` and `data/shellgame_eval.zarr`, in the background, master seeds 0 and 1.

**Checks (in the script, failing loudly)**
- Train: 7,200 episodes; every (ball, start, sequence, end) tuple exactly once; per-n counts as in §2.
- Eval: 64 per n for n = 0..30; distinct within each n; `start_shown` is 1 for every episode.
- At each lift's shown frames, ball pixels (the ball colour, inside the lifted slot's image region) are present if and
  only if `ball_here` is 1. Check every lift in both stores.
- Replay: rebuild 20 random episodes from the stored metadata and compare `rgb` bit for bit.

**Rules**
- Run with `MUJOCO_GL=egl pixi run python …`. zarr stays < 3.
- Do not delete, overwrite or append to any existing store; write new paths only. Do not commit or push.
- Do not cache DINO embeddings yet.

**Report back:** files written, test output, pilot size and the extrapolation, the check results, the total frames and
size of each store, and links to every preview video.

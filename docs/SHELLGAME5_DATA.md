# Shell game with 5 cups: training and eval stores

**Status (2026-11-06): generated, every check passed, all five stores `complete: true`.** Four training stores with a
fixed swap count k = 3, 6, 9, 12 (5,000 episodes each) and one eval store (1,911 episodes, 0–30 swaps, five
branches per episode). Same benchmark rules as the 3-cup stores ([SHELLGAME_DATA.md](SHELLGAME_DATA.md),
`.claude/skills/memory-benchmark/SKILL.md`): 224 px render, 64 px for Dreamer through the PIL BOX cache, frameskip 1,
one lift bit per cup, whole-episode windows padded + masked, the same scorer. Only what differs from 3 cups is
written here.

## 1. Scene and episode

| | 3 cups | 5 cups |
|---|---|---|
| cups, slots | 3, x = −0.12, 0, 0.12 m | 5, x = −0.20, −0.10, 0, 0.10, 0.20 m (`cup_spacing` 0.10) |
| camera `head_on` | pos (0, −0.45, 0.35) | pos (0, −0.585, 0.455): same axes, fovy 45, moved back to fit 5 cups |
| swap arcs (`arc_height_front` / `_back`) | 0.06 m | 0.12 m: the rightward cup arcs away from the camera, the leftward one toward it |
| action | 3 bits | **5 bits**, one per slot, left to right; all ones = lift all |
| swaps | 3 slot pairs | any of the C(5, 2) = **10** slot pairs (a < b); 6 frames whatever the distance (an 0↔4 swap is as fast as 0↔1) |
| start actions | lift all or one cup (4) | lift all or one cup (6) |
| end sequences | 1–3 distinct single lifts: 15 | 1–3 distinct single lifts: 5 + 20 + 60 = **85** |
| ball at 224 px (lifted, shown) | ≈ 627 px | ≈ 370 px |
| ball at 64 px | ≈ 52–54 px | ≈ 33 px (see section 5) |

Everything else is the 3-cup scene: frame counts (settle 2, lift 4 up / 4 shown / 4 down, swap 6, tail 2), 20 fps,
colours, cup mesh, Zstd level 22. Episode length **16 + 6 n + 12 L** frames (n swaps, L end lifts). The `n_cups`
config key drives `scene_builder`, `rendering`, `choreography.slot_positions` and every function in
`info_gathering.shellgame` (default 3: the 3-cup path is unchanged, checked array for array, see section 6).

Swap clearance: the cup rim is 0.085 m wide (mesh radius 0.0423). With 6 frames per swap and the smoothstep timing,
the moving cup's centre comes within 0.070 m of a standing cup's on the first / last frame of a long swap (0↔3, 0↔4,
1↔4; 0.088 m for 1↔3), so the rims overlap by up to 1.5 cm for one frame. One of the two is always clearly in front
(±y arcs), so in the renders it reads as ordinary occlusion; at 896 px no seam is visible (the 3-cup store has the same
geometry, 0.064 m on 0↔2). Nothing leaves the frame: a scan of every stored frame finds no cup-red pixel on the image
border (section 7).

## 2. Training stores: exactly k swaps, 5,000 episodes each

`scripts/generate_shellgame.py --split train_k --config configs/shellgame5/train_k<k>.yaml`
(`shellgame.fixed_swap_episode_list`), master seed 0, streams `np.random.default_rng([0, k, s])`.

- **(ball start, swap sequence)**: k = 3: every one of the 5 × 10³ = 5,000 pairs once (each ball start 1,000
  times). k = 6, 9, 12: 5,000 distinct pairs drawn uniformly without replacement from 5 × 10^k.
- **Start** (exact, a balanced assignment in a seeded order): 1,667 lift all, 1,667 single lift of the ball's cup,
  1,666 single lift of an empty cup (2/3 reveal the ball's start); the empty cup is the ball's slot + an offset
  1–4 (mod 5), the offsets balanced (416–417 each).
- **End**: 1–3 single-cup lifts of distinct cups, balanced over the 85 sequences (58 or 59 episodes each), so
  L = 1 / 2 / 3 in 295 / 1,180 / 3,525 episodes.
- Episode order: a seeded permutation.

| Store | k | Episodes | Frames | Episode length (frames) | pad_to | Size (Zstd 22) | Config |
|---|---|---|---|---|---|---|---|
| `data/shellgame5_train_k3.zarr` | 3 | 5,000 | 328,760 | 46–70 | 70 | 217 MB (0.68 KB/frame) | `configs/shellgame5/train_k3.yaml` |
| `data/shellgame5_train_k6.zarr` | 6 | 5,000 | 418,760 | 64–88 | 88 | 287 MB (0.71 KB/frame) | `configs/shellgame5/train_k6.yaml` |
| `data/shellgame5_train_k9.zarr` | 9 | 5,000 | 508,760 | 82–106 | 106 | 349 MB (0.71 KB/frame) | `configs/shellgame5/train_k9.yaml` |
| `data/shellgame5_train_k12.zarr` | 12 | 5,000 | 598,760 | 100–124 | 124 | 410 MB (0.71 KB/frame) | `configs/shellgame5/train_k12.yaml` |
| total | | 20,000 | 1,855,040 | | | 1.26 GB | |

Checks (in the generator, all passed on all four; `attrs.checks`): 5,000 episodes, the planned list in order, every
episode exactly k swaps, (ball, sequence) distinct (k = 3: all 5,000 present, 1,000 per ball start); start types
exactly 1,667 / 1,667 / 1,666, empty-cup offsets 417 / 417 / 416 / 416, all 85 end sequences 58–59 times; every
stored array and `lifts/` rebuilds from `build_episode`; at all 18,230 lifts per store (13,230 end + 5,000 start)
ball pixels (224 px) in the lifted slot's columns iff the ball is there (present ≥ 366 px), none elsewhere, none while
every cup is down; replay of 20 episodes within the renderer's ±1 multisampling noise (max differing pixels 0.14%).

## 3. Eval store: 0–30 swaps, five branches

`scripts/generate_shellgame_eval_v2.py --config configs/shellgame5/eval.yaml` (split `eval_v2`, `n_cups: 5`), master
seed 1. The 5-cup analogue of eval v2 (SHELLGAME_DATA.md section 3):

- Episodes are unique (ball start, swap sequence) pairs per swap count n: all of them when there are ≤ 64 (n = 0: 5,
  n = 1: 50), else 64 drawn without replacement: **5 + 50 + 29 × 64 = 1,911**.
- The start always shows the ball: lift all or the ball's cup, **exactly half each within every n**
  (`start_split: balanced`; odd n = 0 gives lift all 3, single 2): 956 lift all, 955 single.
- Real context = settle + start lift + start lower + every swap = 14 + 6 n frames, ending on the last swap frame;
  in every 5-cup training episode the first end lift starts on the next frame (checked on all 20,000).
- **Five branches, one per cup**: the one-hot of the slot for 8 frames, zeros for 4 (a training end lift); exactly
  one has the ball (`final_slot`). The real frames of all five are stored: 9,555 questions.

`data/shellgame5_eval.zarr`: 1,911 episodes, 205,230 context frames (14–194 per episode) + 114,660 branch frames,
**166 MB** (0.54 KB/frame), `complete: true`. Checks (all passed): counts 5, 50, 64 × 29; pairs unique within n and
complete for n ≤ 1; start all ones or the ball's one-hot, exactly half per n (956 / 955); every array rebuilds; one
`ball_here` per episode, at `final_slot`; branch actions / phases; context ends on the last swap frame, and in all
four training stores every first end lift starts on the next frame with the branch's 12 actions; 224 px ball pixels
in the lifted cup's columns iff `ball_here` (9,555 branches), none while cups are down; detector at 64 px 9,555 / 9,555
(section 5); replay of 20 episodes (context + 5 branches) within ±1.

**Overlap with the training stores** (`attrs.checks.train_overlap`; also each training store's
`attrs.checks.eval_overlap`): how many eval episodes' (ball start, swap sequence) occur in each training store, and how
many with the same start action as well.

| Training store | eval episodes whose (ball start, swap sequence) is in it | … with the same start action too |
|---|---|---|
| train_k3 | **64**: all 64 eval episodes with n = 3 (k3 holds every 3-swap pair) | 24 |
| train_k6 | 0 (expected 64 × 5,000 / 5 × 10⁶ = 0.06) | 0 |
| train_k9 | 0 | 0 |
| train_k12 | 0 | 0 |

A training store has only one swap count, so eval episodes with n ≠ k never occur in it: every eval context is unseen
except the 64 three-swap ones for a k3 model.

## 4. Layout and caches

Layouts are those of the 3-cup stores (SHELLGAME_DATA.md section 4) with the action width 5:

- Training: `rgb (T,224,224,3)`, `action (T,5)`, `phase`, `ball_slot`; per episode `episode_ends`, `ball_start`,
  `start_action (E,5)`, `n_swaps` (all = k), `swap_pairs (E,k,2)`, `end_lifts (E,3)` padded with −1, `start_shown`;
  `lifts/`. Attrs: `n_cups: 5`, `swaps`, `detector_slot_cols`, the config, checks, `complete: true`.
- Eval: layout `eval_v2`; `action (T,5)`, `start_action (E,5)`, `swap_pairs (E,30,2)`; `branches/rgb (E,5,12,224,224,3)`
  (chunks of 8 episodes), `branches/action (E,5,12,5)`, `phase`, `ball_slot (E,5,12)`, `ball_here (E,5)`,
  `slot (E,5)`. Attrs: `n_cups: 5`, `start_split`, `detector_slot_cols`, `n_questions: 9555`.
- 64 px caches (`info_gathering.dataset.build_cache`, PIL BOX, as for 3 cups), in `data/cache/`.

| Cache (64 px, rgb Blosc-LZ4 as for 3 cups) | Size |
|---|---|
| `data/cache/shellgame5_train_k3_64px.zarr` | 849 MB |
| `data/cache/shellgame5_train_k6_64px.zarr` | 1.1 GB |
| `data/cache/shellgame5_train_k9_64px.zarr` | 1.4 GB |
| `data/cache/shellgame5_train_k12_64px.zarr` | 1.6 GB |
| `data/cache/shellgame5_eval_64px.zarr` (context frames; branches are resized on load) | 682 MB |

All five stores + caches: 7.3 GB.

**Loader** (`dataset_shellgame.ShellgameEpisodes`): `action_dim` = the store's `n_cups` (5). pad_to = longest
episode = 16 + 6 k + 36: **k3 70, k6 88, k9 106, k12 124**. Checked on all four stores: a DataLoader batch of 16 is `image (16, T, 64, 64, 3)` uint8,
`action (16, T, 5)`, `prev_action (16, T, 5)`, `mask (16, T)` with T = pad_to, mask sums = episode lengths, padded
actions zero, cache frames equal to the PIL BOX resize of the stored 224 px frames, actions equal to the store's.

## 5. Scoring

`scripts/eval_shellgame.py --v2 --zarr data/shellgame5_eval.zarr --checkpoint <5-action checkpoint>`: SHELLGAME_DATA.md
section 5's standard with five questions per episode. Everything follows the store's attrs: the model is built with
`action_dim = n_cups`, the detector's column bands come from `attrs.detector_slot_cols`, the references are those of
5 questions.

- Per episode: observe the real context, then imagine each of the 5 single-cup branches K = 16 times from that one
  state; p̂ = fraction of rollouts in which the detector sees a ball in the lifted cup's region; answer ball iff
  p̂ ≥ 1/2. Imagination seed 0, 16 episodes per batch (16 × 5 × 16 = 1,280 rollouts).
- **F1 on "yes"**, pooled over all 9,555 questions (always yes = 2/6 = **1/3**); **exact find** per episode (the ball's
  cup yes and none of the other 4; one random ball = **1/5**); accuracy per question (always no = 4/5), CSV only.
  95% percentile bootstrap over episodes (all 5 questions together), 2,000 resamples, seed 0; per n and buckets
  0–3, 4–10, 11–20, 21–30, 4–30, 0–30. `per_question.csv` as for 3 cups (p̂, label, n_swaps, slot, episode, …).
- The figure shades the trained swap count (read off the checkpoint's `shellgame5_train_k<k>.zarr`, or
  `--trained-swaps lo-hi`).
- Detector: unchanged rule (min(R, G) − B > 0.15, mean ≥ 10 pixels over the 4 shown frames at 64 px, rows 0.25–0.75 of
  the image), column bands = the boundaries halfway between slots projected through the 5-cup camera:
  [0, 0.2524), [0.2524, 0.4175), [0.4175, 0.5825), [0.5825, 0.7476), [0.7476, 1] of the width
(64 px: columns 0–15, 16–26, 27–36, 37–47, 48–63; rows 16–47).
- **Memory**: the scorer now decodes and scores 128 rollouts at a time (`shellgame_score.imagine_detect`) and keeps
  only rollout 0's frames, so peak memory no longer grows with 5 × K; the counts are identical to decoding everything
  (tested). Measured with an **untrained** (random-init, no training step) 5-action r2dreamer size12M
checkpoint over all 1,911 episodes on the RTX 3060 Ti: **peak 2.74 GB allocated**; the process held **3.2 GB** on the
GPU (nvidia-smi) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which `eval_shellgame.py` now sets by default
(4.7 GB without it; the scores are identical either way). The peak comes from observing 16 contexts of up to 194
frames (2.37 GB) and one 128-rollout decoder chunk (2.61 GB), not from the 1,280 rollouts.

**Detector on the real branches** (`eval_shellgame.py --v2 --zarr data/shellgame5_eval.zarr
--detector-only`): **9,555 / 9,555 questions correct**, F1 1.0, exact find 1.0; ball branches ≥ 31 ball pixels (mean
over the 4 shown frames; mean 31.8), empty branches 0. The threshold (10 px) is unchanged: 31 px is 3× above it.

## 6. Code changes and the 3-cup path

- `shellgame.py`: `n_cups_of(cfg)`, `slot_pairs(n)`, `start_actions(n)`, `end_sequences(n)`, `one_hot(s, n)`,
  `pair_count`, `decode_pair_index`, `uniform_int` (exact uniform draws above int64: 5 × 10^30 pairs at n = 30),
  `fixed_swap_episode_list`, `start_type`, `slot_column_fracs`; `build_episode`, `build_eval_v2_episode`,
  `eval_v2_episodes(..., n_cups, start_split)`, `slot_columns` and both recorders take n from the config. The module
  constants (`SLOT_PAIRS`, `START_ACTIONS`, `END_SEQUENCES`, `NOOP`) stay the 3-cup values.
- `generate_shellgame.py`: split `train_k`; checks generalised to n cups. `generate_shellgame_eval_v2.py`: n cups,
  `start_split`, `train_reference` list, `train_configs` overlap.
- `dataset_shellgame.py`: `action_dim` from the store. `shellgame_score.py`: n branches, store column bands,
  `v2_reference(n)`, chunked `imagine_detect`. `eval_shellgame.py --v2`: n cups throughout, `--trained-swaps`.
- **3-cup identity**: before/after snapshot of the 3-cup train, train05, eval v1, eval v2, fit3 and inference episode
  lists plus 95 built episodes (every array, dtype and label) is identical; the 53 existing shell-game tests pass; the
  3-cup detector still scores 5,493 / 5,493 on eval v2 (min 52 px). New tests: `tests/test_shellgame5.py` (18).

## 7. Render checks

`scripts/render_shellgame5_checks.py` reads the stored frames and writes to `figures/shellgame5/` (5.5 MB):
for each training store three episodes (lift all; single lift of the ball's cup; single lift of an empty cup;
with a 0↔4 swap where one exists; 1–3 end lifts) and three eval episodes (n = 0, 4, 30; context, then the five real
branches side by side):

- `train_k3_ep0014`, `train_k3_ep0066`, `train_k3_ep0012`; `train_k6_ep0019`, `_ep0048`, `_ep0034`;
  `train_k9_ep0011`, `_ep0000`, `_ep0016`; `train_k12_ep0001`, `_ep0044`, `_ep0177`;
  `eval_ep0000_n00`, `eval_ep0183_n04`, `eval_ep1847_n30` — each as `.mp4` (224 px, 10 fps, phase / action bits /
  ball slot under every frame) and `.png` (key frames at 224 px over the 64 px loader frame, nearest-upscaled).
- `border_scan.json`: cup-red pixels on the 1-pixel image border in **0 of 2,174,930** stored frames (all training,
  eval context and branch frames). With all five cups lifted they span rows 46–97 and columns 10–213 of 224.

Looked at: labels follow the swaps (e.g. k12 ep 177: ball 1 → 2 through 12 swaps; eval ep 1847: final slot 1 and only
branch 1 shows the ball), the ball is visible exactly when its cup is up (start lifts and end lifts), empty single
start lifts show no ball, lifted cups are fully in frame, swaps read as one cup passing in front of the others.

## 8. Commands

    export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
    for k in 3 6 9 12; do
      pixi run python scripts/generate_shellgame.py --split train_k --config configs/shellgame5/train_k$k.yaml \
        --out data/shellgame5_train_k$k.zarr --workers 6 &
    done; wait
    pixi run python scripts/generate_shellgame_eval_v2.py --config configs/shellgame5/eval.yaml --out data/shellgame5_eval.zarr
    # 64 px caches (also built on first use by the loader)
    for s in train_k3 train_k6 train_k9 train_k12 eval; do pixi run preprocess-frames --zarr data/shellgame5_$s.zarr --size 64; done
    pixi run python scripts/eval_shellgame.py --v2 --zarr data/shellgame5_eval.zarr --detector-only
    pixi run python scripts/render_shellgame5_checks.py          # figures/shellgame5/

Wall time on this box (EGL on the 4090, 32 cores): the four training stores in parallel took 14–22 min (each
~400 frames/s, limited by Zstd-22 compression with 6 workers each; rendering alone runs ~2,300 frames/s), then the
eval 3.6 min + 40 s of checks; each 64 px cache ~15 s.

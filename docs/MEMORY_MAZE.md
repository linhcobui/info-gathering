# Memory Maze: infrastructure, benchmark, how to beat it (2026-12-03)

Part of the funding-deadline push (Thu 2026-12-10); sibling plan: [ROBOCASA_MEMORY_DEMO.md](ROBOCASA_MEMORY_DEMO.md).

## 1. The benchmark (Pasukonis, Lillicrap, Hafner, ICLR 2023)

A 3D maze seen only through a 64x64 first-person camera. Each episode draws a new random maze with K coloured
objects; a border around the image shows the colour of the object to find next. +1 for touching it, then a new
colour is prompted. To score well an agent must remember the layout and where each object was.

| Size | Objects K | Steps per episode (4 Hz) |
|---|---|---|
| 9x9 | 3 | 1000 |
| 11x11 | 4 | 2000 |
| 13x13 | 5 | 3000 |
| 15x15 | 6 | 4000 |

Actions: 6 discrete (noop, forward, left, right, forward+left, forward+right).

Two tracks:

1. **Online RL.** Score = return per episode (number of objects reached).
2. **Offline probing.** A sequence model is trained on a fixed dataset of 30k episodes x 1000 steps, made by a
   scripted planner that drives to random points under action noise. A frozen-representation MLP probe then reads
   out:
   - **Walls:** the maze layout. Score = tile accuracy (%).
   - **Objects:** agent-centric object positions. Score = squared distance summed over x and y, averaged over the
     objects.

   Scores are averaged over the **second half** of each held-out episode (steps 500-1000).
   Probe: 4 layers x 1024 units, LayerNorm + ELU. Input = representation + agent position + heading.

### Leaderboard: online return

Score = mean return per episode at the stated number of environment steps.

| Agent | 9x9 | 11x11 | 13x13 | 15x15 |
|---|---|---|---|---|
| Oracle (sees the shortest path) | 34.8 | 58.0 | 74.5 | 87.7 |
| Human | 26.4 | 44.3 | 55.5 | 67.7 |
| IMPALA (100M) | 23.4 | 28.2 | 27.5 | 17.7 |
| Dreamer (100M) | 28.2 | 20.4 | 11.6 | 4.1 |
| Dreamer TBTT (100M) | 33.2 | 31.4 | 21.4 | 5.6 |
| Dreamer TBTT + probe loss (privileged, 100M) | 33.9 | 44.5 | 37.3 | 14.7 |
| TWISTER | 28.2 | 33.5 | 29.7 | 23.1 |
| R2I (400M, ICLR 2024) | 33.7 | 52.3 | 60.1 | 42.0 |
| R2I + TT-MBRL (400M, arXiv 2611.09625, best) | 33.8 | 52.4 | 63.0 | 54.1 |

### Leaderboard: offline probing (paper, Table 4; models trained 1M gradient steps)

| Model | 9x9 Walls (%) ↑ | 15x15 Walls (%) ↑ | 9x9 Objects (MSE) ↓ | 15x15 Objects (MSE) ↓ |
|---|---|---|---|---|
| Constant (training mean) | 80.8 | 78.3 | 23.9 | 64.8 |
| VAE (no memory) | 84.1 | 78.7 | 17.2 | 56.2 |
| RSSM | 89.0 | 80.0 | 8.3 | 39.5 |
| VAE+GRU (TBTT) | 90.0 | 80.2 | 7.8 | 34.9 |
| **RSSM (TBTT)**: best label-free | **94.0** | **80.5** | **6.2** | **33.8** |
| Supervised oracle (probe gradients into the model) | 99.7 | 88.5 | 0.3 | 9.2 |

Few papers report this track. Video world models that use Memory Maze report revisit PSNR instead:

- Po et al. 2025 (arXiv 2505.20171): state-space video world model, retrieval PSNR ~30.8.
- RAD (arXiv 2511.12940): PSNR ~15.5 on 15x15.

## 2. How to beat them (recommendation)

- **Online RL is out of reach this week.** The best online agents use 100-400M environment steps. We generate data
  at ~0.4 episodes/s, so 100M steps would take about 3 days of CPU for data alone, before any RL.
- **Offline probing, 9x9 (headline number).** Train our label-free memory on the store, freeze it, and run the
  paper's probe:
  - Targets: RSSM-TBTT's **94.0 %** walls and **6.2** objects MSE. Ceiling: supervised oracle, 99.7 % and 0.3.
  - The gap from 94.0 to 99.7 is what a better memory can win. This is exactly what our representation (SMT z /
    carried b) is built for.
  - Add 15x15 if there is time: everyone is near the constant baseline there (80.5 % vs 78.3 %), so a real gain
    would stand out.
- **Imagination at revisit (the figure competitors do not show).**
  - Setup: the context ends; feed the true actions of a path that returns to a place seen ≥ Δ steps ago.
  - Score: SD3-FM imagined frames against the real frames, plus the probe reading walls and objects out of the
    imagined frames.
  - Compare P_ctx, P_key-frames, ours and P_ctx=h_t, as on the other envs.
  - Δ is plentiful: in the test store, 54 % of cell revisits come more than 100 steps after the previous visit.
    Median gap 116 steps, 90th percentile 403.
- **Fairness caveat.** The official 30M-step datasets are ~100 GB each and do not fit our disk (41 GB free). We
  therefore use our own store with the same kind of policy, so the paper's numbers are a reference, not a
  same-data comparison. Same-data baselines must be re-run:
  - Constant and VAE rows: free with `memmaze_probe.py`.
  - RSSM-TBTT: our Dreamer TBTT setup, at equal steps.

## 3. Infrastructure (built 2026-12-03, no training)

- **Install:** `memory-maze==1.0.3` and `gym==0.26.2` are in the default pixi env (memory_maze's `__init__` needs gym).
- **Generator:** [scripts/generate_memmaze.py](../scripts/generate_memmaze.py).
  - Policy: re-implements the paper's data policy (their script is not released). BFS to random free cells, steering
    to cell centres, uniform random action with p 0.15.
  - Store: flattened zarr in our usual format. Frame t is the state **before** action[t]; this differs from the
    official NPZ, where `action[t]` is the *last* action. 1001 frames per episode.
  - Model inputs: `rgb` and `action`.
  - Privileged keys: reward, agent pos/dir, targets_pos/vec, target_pos/vec/colour, `episode/maze_layout`
    (`[y, x]`, 1 = free, bottom-left at [0, 0]).
  - Rendering: `MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1`, or osmesa, which runs at the same speed. Plain EGL on the
    busy 4090 fails with "framebuffer not complete".
- **Measured** (24 test episodes, 9x9):
  - Speed: 0.42-0.48 episodes/s with 12-24 workers while the 4090 trains.
  - Disk: 2.8 MB per episode (rgb compresses to 23 % with zstd-9) + 2.0 MB per episode for the SD3 cache.
  - Policy behaviour: covers 85 % of free cells per episode on average (minimum 66 %). Every frame lies on a free
    cell of the stored layout.
  - Actions: forward 37 %, turns 16 % each, forward-turns 13-14 %, noop 3 %.
- **SD3 cache:** `scripts/cache_sd3_latents.py` works unchanged, at 650 frames/s on the 3060 Ti. Reconstruction MSE
  is 0.004 (0-1 pixels); walls, objects and the colour border survive
  ([figures/memmaze/sd3_recon_ep3.png](../figures/memmaze/sd3_recon_ep3.png)).
- **Probe benchmark:** [scripts/memmaze_probe.py](../scripts/memmaze_probe.py). It uses the paper's probe, targets
  and second-half scoring. Representations:
  - `const`: probe sees only position and heading;
  - `frame`: the SD3 latent of the current frame, i.e. the paper's VAE (no memory) row;
  - `zarr:<path>:<key>`: any cached per-frame representation.
- **Official offline dataset** (checked 2026-12-07): Google Drive folder `1RcnkTZVwEHnAQeEuw7X8Y1RPSmrFLDFB`
  (~100 GB per size). 9x9 = `memory-maze-9x9/eval.zip` (id `18YPeLnu_TkVx7r4mZjeQ9gSMPEI-jtiP`, 1k eps) +
  `train-part0..9.zip` (~2.9k eps each), so it can be fetched part by part (list with
  `gdown.download_folder(url, skip_download=True)`). One npz per episode, 1001 frames, same privileged keys as our
  store; their `action[t]` is the action *before* frame t (shift by one when converting).
- **Walls-probe explainer** (2026-12-07): [scripts/memmaze_walls_explainer.py](../scripts/memmaze_walls_explainer.py) ->
  [figures/memmaze/walls_probe_explainer.png](../figures/memmaze/walls_probe_explainer.png). Over 300 random 9x9 mazes
  27.4 % of the 81 tiles are walls (~22 per maze); guessing each tile's majority class scores 80.4 % (paper's Constant
  row 80.8 %), so the usable walls range is ~81 -> 100 %. Our policy has stood on 50 / 62 / 89 % of free tiles by step
  250 / 500 / 1000.
- **Planned stores** (await go):

  | Store | Episodes | Seed | Disk (incl. SD3 cache) | Time |
  |---|---|---|---|---|
  | `data/memmaze9_train.zarr` | 3,000 | 0 | ~14 GB | ~2 h |
  | `data/memmaze9_eval.zarr` | 500, unseen mazes | 1 | ~2.4 GB | ~20 min |

## 4. DreamerV3 baseline on the official 9x9 data (launched 2026-12-07, user go)

Goal: reproduce the paper's offline-probing row RSSM (TBTT) = walls 94.0 %, objects 6.2 on 9x9, with our DreamerV3.

- **Download:** [scripts/download_memmaze_official.sh](../scripts/download_memmaze_official.sh) (gdown, 4 files in
  parallel, `<zip>.done` markers) + [scripts/download_memmaze_retry.sh](../scripts/download_memmaze_retry.sh) (re-runs
  every 30 min, 24 passes). Google Drive's "too many users" quota blocks some parts for hours; eval.zip (3.5 GB) and
  train-part0 (10.1 GB) arrived first. Zips in `data/memmaze9_official_zips/`.
- **Convert:** [scripts/convert_memmaze_official.py](../scripts/convert_memmaze_official.py) reads npz straight from
  the zips into our zarr layout (action/reward shifted by one: official `action[t]` led to `image[t]`; ours is taken at
  frame t; rgb chunked 64 frames). Round trip against our own generator store is exact. Official npz: maze_layout is
  per frame `(1001, 9, 9)`, 1 = free (same as ours); extra keys `terminal`, `reset` are dropped. ~0.2 s per episode.
  Stores: `data/memmaze9_off_eval.zarr` (1k eps), `data/memmaze9_off_train.zarr` (29k eps).
- **Train:** [configs/dreamer/train_memmaze9_tbptt48.yaml](../configs/dreamer/train_memmaze9_tbptt48.yaml): r2dreamer
  size12M (deter 2048 = paper's state size), rep_loss dreamer (decoder), 32 streams x 48 steps = paper batch, carried
  state (TBTT), 1M steps (paper), checkpoints every 50k (probe 150k = house equal-steps rule, and 1M). Loader
  [src/memmaze/streams.py](../src/memmaze/streams.py): trains on all 29k, monitors on 32 official eval episodes.
  Speed on the 4090: 13.7 steps/s with 64-frame rgb chunks (3.3 with whole-episode chunks: loader-bound) -> 1M in ~20 h.
- **Probe:** [scripts/memmaze_dreamer_reps.py](../scripts/memmaze_dreamer_reps.py) caches h_t (deter, fp16) over whole
  episodes into a self-contained probe store (8 episodes per batch: 32 x 1001 frames overflow int32 indexing in the
  CNN); then `memmaze_probe.py --rep key:deter`. Smoke-tested end to end on a 40-episode store.
- **Hugging Face clone (2026-12-07):** bucket `alex4727/stateful_datasets_public`, folder `memory-maze/memory-maze-9x9`
  (and `-15x15`): same 30k file names as the official zips, arrays identical on 2 checked episodes (adds a `latent`
  key, dropped), but uncompressed npz (16.7 MB/episode, 485 GB for 9x9). Download URL
  `https://huggingface.co/buckets/alex4727/stateful_datasets_public/resolve/memory-maze/memory-maze-9x9/{train,eval}/<name>`.
  Anonymous downloads are throttled to ~12 MB/s total (~0.7 episodes/s). The converter streams it with `--hf train`
  (no npz kept on disk) and skips episodes already converted from the Drive zips. Train store = official part0 + part2
  (Drive) + 23,200 episodes from HF; eval store = the official eval.zip (the paper's 1k eval episodes). Other folders
  there (`det-memory-maze-9x9_allow/avoid_v1`, `deterministic_memory_maze_9x9`, `train_ssd_101`) are someone's own
  derived sets (seeded re-generations / a grid-world replay without images / latents), not the official data.
- **Chain:** [scripts/memmaze9_chain.sh](../scripts/memmaze9_chain.sh) = convert eval -> convert train (waits for each
  part) -> train. Logs in `logs/memmaze/`.

### 4b. Switch to our own equivalent training set (user, 2026-12-07)

The HF/Drive download was stopped (user: "make our own equivalent dataset"). Eval stays the official 1k eval episodes
(`data/memmaze9_off_eval.zarr`). The partial official train store (`data/memmaze9_off_train.zarr`, 6,200 episodes) is
kept as the policy reference.

The official data policy is not public (pydreamer's MazeDijkstraPolicy is the MiniWorld 3-action one), so our
BFS-to-random-cell policy in [scripts/generate_memmaze.py](../scripts/generate_memmaze.py) was calibrated by sweeping
its thresholds against statistics of 400 official episodes (low-res sweep script in the session scratchpad; full-res
check on 48 episodes):

| Statistic | Official | Ours, old default (0.6 / 0.15 / noise 0.15 incl. noop) | Ours, calibrated (turn 1.3 / fwd 0.065 / noise 0.02 no noop) |
|---|---|---|---|
| noop / fwd / left / right | 0 / 18.2 / 7.1 / 6.3 % | 2.5 / 37.7 / 16.0 / 16.3 % | 0 / 20.0 / 6.0 / 6.3 % |
| fwd-left / fwd-right | 34.6 / 33.7 % | 13.7 / 13.8 % | 33.8 / 34.0 % |
| free cells visited by step 250 / 500 / 1000 | 60 / 79 / 92 % | 49 / 70 / 88 % | 54 / 75 / 90 % |
| speed (cells per step) / stationary steps | 0.214 / 5.7 % | 0.162 / 9.3 % | 0.206 / 4.5 % |
| same action as previous step | 0.44 | 0.47 | 0.58 |
| heading change per step (rad) | 0.223 | 0.175 | 0.220 |
| reward per episode | 1.83 | 2.16 | 2.42 |
| gap between visits to a cell: median / 90th pct (steps) | 88 / 322 | 130 / 422 | 113 / 380 |

Remaining differences: the official policy explores a little faster early and comes back to cells sooner (it
alternates fwd-left / fwd-right more), so our revisit gaps are ~25 % longer (slightly harder memory).
Generation: `--noise 0.02 --noise-no-noop --turn-thr 1.3 --fwd-thr 0.065 --rgb-chunk 64`, seed 0, 29,000 episodes ->
`data/memmaze9_train.zarr` (~81 GB). EGL on the 3060 Ti with per-episode retry (sporadic "framebuffer not complete"
errors); OSMesa was 0.19 episodes/s, EGL 0.25-0.27 with 24-30 workers while other users' jobs load the CPUs (~30 h).

Generation notes (2026-12-08): rgb compression is zstd-5 (3.5 MB/episode, 0.13 s to write). zstd-9 (2.9 MB) took
3.9 s per episode in the single writer, capped generation at 0.25 episodes/s and let finished episodes pile up in RAM
until the OOM killer stopped the run; the generator now keeps at most 2x workers episodes in flight. Each OSMesa worker
holds ~2 GB. The generator runs at nice 19 and resumes with `--resume` (episodes are deterministic per seed).

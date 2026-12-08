---
name: drawercube
description: What the drawercube environment ("cube-drawer", "block drawers", tray-cube, v3red) is — 0–4 cubes, some loaded into ONE wood drawer that closes, a hidden period of 50–400 steps, then the drawer reopens and the same cubes must be there; the current all-red v3red store (the only one left on disk; v1 two-drawer and v3 multicolour stores DELETED), episode structure, labels, frame/action alignment, splits, SD3 caches (raw and frameskip-5), the temporal-recall score (xi, slot reader, references), every model's recall result (P_ctx, P_ctx=h_t, P_txt, P_key-frames, P_txt+ft, P_key-frames+ft, P_z→future+reward, DreamerV3), the SMT sufficiency runs and the pitfalls. Use when working on, explaining, generating, training on or evaluating anything about drawercube / the drawer / cubes in a drawer.
---

# Drawercube: cubes hidden in a drawer

The third memory environment, after the shell game and OGBar. Data spec: [docs/DRAWERCUBE_DATA.md](../../../docs/DRAWERCUBE_DATA.md)
(§0a v3, §0b v3red). Ablation plan and results: [docs/ABLATIONS.md](../../../docs/ABLATIONS.md) (§3b, §5, §10). Code:
`src/drawercube/env.py` (`TrayCubeEnv`), `src/drawercube/play.py` (scripted episodes), `src/drawercube/slot_reader.py`,
`src/drawercube/streams.py` (Dreamer TBPTT streams), `scripts/generate_drawercube.py`, configs in `configs/drawercube/`.
The world models themselves: skill **sd3fm**.

## What is on disk now (checked 2026-12-08)

Only the **all-red v3red** data exists:

| Path | What |
|---|---|
| `data/drawercube_v3red_train.zarr` | 5,000 episodes, 4,726,174 frames (mean 945 per episode, 342–1,884), 5.5 GB |
| `data/drawercube_v3red_train_512px/ep<i:05d>.mp4` | 512 px H.264 video per episode (20 fps, CRF 18; mp4 frame t = `rgb[t]`), 8.2 GB; for the VLM (Qwen) |
| `data/cache/drawercube_v3red_train_sd3_64px.zarr` | SD3 VAE latents of every frame (16 × 8 × 8), 8.8 GB; also holds `smt_z/dcv3red_k5_smt_unif0p1_s0` |
| `data/cache/drawercube_v3red_k5_sd3_64px.zarr` | frameskip-5 copy for SMT stage 1 (`scripts/build_drawercube_k5_cache.py`), 2.7 GB; extra keys `raw_index`, `open_window`, `loss_weight_open10/30`, `smt_z/…` |

**DELETED** (results measured on them stay valid, but nothing can be re-run on them):
- v1 two-drawer store `data/drawercube_train.zarr` + its SD3 cache: DELETED 2026-11-21 (shared disk full).
- v3 multicolour store `data/drawercube_v3_train.zarr`, its mp4s and SD3 cache, and the `dcv3_sd3fm_h8f16_s0`
  checkpoints: DELETED 2026-11-22 (only that run's logs remain).
- The small test stores (`drawercube_test`, `drawercube_v2_test32`, `drawercube_v3_test*`) are not on this disk.

Disk: ~25 GB free on 2026-12-08 (shared 1.8 TB box). Don't make another full cache casually.

## What it tests

Object permanence of a **set**: cubes go into the drawer, the drawer closes (a closed drawer with cubes renders
pixel-identical to an empty one: 0 pixels differ by more than 3 levels), time passes with the arm doing other things,
then the drawer is pulled out and the **same cubes in the same slots** must reappear. The hidden variable is the drawer
contents: which of the 4 slots hold a cube (in v3red; in multicolour v3 also which colour).

Counts are random on purpose (user, 2026-11-07): with a fixed set, "the drawer holds whatever is missing from the table"
would need no memory.

## Env versions (history)

`TrayCubeEnv(version=...)`, config key `env_version`. Each older version still reproduces its own store bit-exactly.

| Version | Scene | Store |
|---|---|---|
| v1 (2026-11-07) | two blue drawers under covers, 2 × 4 slots, 1–4 cubes red/blue/orange/green, OGBench camera | 5,000 eps; DELETED 2026-11-21 |
| v2 (2026-11-10) | two drawers (green, wood), front-left low camera, U handles | never generated in full |
| v3 (2026-11-10) | **one wood drawer**, colours red/yellow/purple/green with replacement | 5,000 eps (2026-11-11); DELETED 2026-11-22 |
| **v3red** (2026-11-11) | v3 with every cube red (`cube_color: 0`), `configs/drawercube/train_v3red.yaml` | **current, the only store** |

v3red is **paired** with v3: red episode i has the same seed, attempt, cube counts, positions, actions, proprio and
cube poses as v3 episode i; only `rgb`, the mp4s, `colors` and `content` differ. All later work uses v3red.

## Scene (v3 / v3red)

- OGBench cube scene (UR5e + Robotiq 2F-85), extended without editing the submodule. One wood drawer centred at
  x = 0.44, overlay 6.2 cm front, solid block at the back, U pull handle; matte dark-blue ground 12 m × 12 m.
- Camera: azimuth 165°, elevation −30°, 0.56 m from (0.50, −0.10, 0.07) — the least arm occlusion that still keeps the
  start zone and the open drawer in frame; the arm hides 10.5 % of cube pixels.
- 4 fixed slots in the drawer. Start / unload zone x 0.36–0.58, y −0.28 to −0.20.
- Natural physics: cube friction 1.5 so cubes don't shift when the drawer slides; no welding.

## Episode (scripted play, real physics, privileged-state oracle)

1. Draw the **loaded count m ~ U{0..4} first, then the total n ~ U{m..4}**, both from `default_rng([plan_seed, 1])`,
   which does not change when a failed attempt is retried (otherwise full drawers, which fail more, become rare).
2. start: n cubes at random spots in the zone (≥ 7 cm apart).
3. load: m randomly chosen cubes into random distinct slots → close.
4. hidden: T ~ N(200, 50) steps clipped to 50–400; the activity depends on the n − m cubes left outside:
   0 → random arm moves, 1 → repeated pick-and-place, ≥ 2 → move/stack play.
5. open (`first_open`) → unload every cube onto the table → close → end.

Expected P(m) = 20 % each; cubes outside 0 / 1 / ≥ 2 ≈ 46 / 26 / 29 %. Phase ids in `phase`: 0 start, 1 load,
2 close, 3 hidden, 4 after, 5 end.

## Store layout (`data/drawercube_v3red_train.zarr`)

- `rgb` (N, 64, 64, 3) uint8 = the exact 8 × 8 box mean of the 512 px render. `action` (N, 5): Δx, Δy, Δz, Δyaw,
  gripper in [−1, 1]. `proprio` (N, 5) (off in all current runs).
- **Frame t is observed before action t**; action[t] produces frame t+1; an episode's last frame has action 0.
- Labels (never model inputs): `cube_pos` (N, 4, 3), `drawer_slide` (N, 1) (closed stop 0.120), **`content` (N, 1, 4)
  per slot, −1 empty**, `phase`, per episode `n_cubes`, `n_loaded`, `n_outside`, `colors`, `hidden_steps`,
  `episode_seeds`, and `episodes.jsonl` with frame marks `start`, `loaded`, `closed`, `hidden_end`, `first_open`, `end`.
  There is **no pull-start mark**: the pull onset is the last frame before `drawer_slide` leaves its closed value
  (≈ `hidden_end` + 46).
- Frameskip: all SD3 world models use k = 1 (20 Hz). The k5 cache (model step j = raw frame 5j, action = the 5 raw
  actions concatenated, 25-d) is only for SMT stage 1.

## Splits

Train = episodes 0–4,499, held-out = **4,500–4,999** (user, 2026-11-08). No separate eval store. "Seen" recall
evaluations use training episodes 0–249 and 250–499. The P_txt event students were trained on episodes 0–499.

## The temporal-recall score (axis 1, built 2026-11-12)

- **xi** (correlation horizon) = t_open − t_close, frames at 20 Hz. t_close = first frame at or after `loaded` with
  `drawer_slide` ≥ 0.115; t_open = first frame at or after `hidden_end` with slide < 0.115. Held-out median 314
  (5–95 %: 213–404).
- `scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/<run>`: context = the real frames ending at
  t_open − 1 (drawer shut, gripper on the handle) plus the model's memory, imagine up to `first_open` with the **real
  recorded actions** (the pull doesn't depend on the contents, so nothing leaks), 4 noise draws, read the 4 slots.
  Handles every SD3 variant (8-frame, whole past, event log, recurrent student, `--memory-key`). `--first/--last/--out`
  for the seen splits; `--control 16` = context ends 16 frames before `first_open` (contents in view, positive control).
  Output `figures/drawercube_recall/recall_v3red_<run>.csv`; plots `scripts/plot_drawercube_recall.py`,
  `scripts/plot_recall_main_v3red.py`, `scripts/plot_exp1_recall.py` (model sets in `scripts/exp_models.py`; skill
  experiment-writeup). Count accuracy: `scripts/drawercube_recall_summary.py`.
- **Slot reader** `src/drawercube/slot_reader.py` (`SlotReader`, nearest class mean on a 3 × 3 patch per slot, plus an
  UNREADABLE class from margin / distance thresholds), fitted by `scripts/drawercube_slot_reader.py` on VAE frames of
  training episodes 0–999 → `figures/drawercube_slot_reader/reader_v3red.json`. Raw frames 100 %; through the SD3 VAE
  readable slots are 99.9 % right, but ~14 % of real drawers have an UNREADABLE slot (colour bleed between slots 4–7 px
  apart inside one 8 × 8 latent cell), so the **ceiling is 0.856** whole drawer on held-out.
- Scores per episode, averaged over draws then episodes: whole drawer (all 4 slots right), per slot, count. UNREADABLE
  counts as wrong. **Cube count is the fair score for P_txt** (its vocabulary has no slot positions).
- References must **condition on the cubes visible outside**: an empty table means a full drawer is likely
  (P(m | 0 outside) ∝ 1/(5 − m): m = 4 44 %, 3 22 %, 2 15 %, 1 11 %, 0 9 %). Held-out: always empty 0.20, prior draw
  0.21, best memoryless guess given the cubes outside 0.36 (count 0.43).

## Results (held-out v3red 4,500–4,999, 500 eps × 4 draws)

Whole drawer / per slot / UNREADABLE share are the means of the recall CSVs; count from docs/ABLATIONS.md.

| Model (run) | Whole drawer | Per slot | UNREADABLE | Count |
|---|---|---|---|---|
| P_ctx (`dcv3red_sd3fm_h8f16_s0`) | 0.27 | 0.63 | 0.04 | 0.30 |
| P_ctx=h_t (`dcv3red_sd3fm_full_c32_s0`, whole past) | **0.86** | 0.97 | 0.04 | 0.86 |
| P_txt (`dcv3red_sd3fm_ptxt_s0`) | 0.42 | 0.74 | 0.07 | 0.55 |
| P_txt* (`…_ptxt_cont50k_s0`, +50k steps, control) | 0.42 | 0.74 | 0.06 | 0.56 |
| P_txt+ft, event clock (`…_ptxt_fu_ft50k_s0`) | 0.55 | 0.83 | 0.06 | 0.64 |
| P_txt+ft, per-frame (`…_ptxt_fu_frame_ft50k_s0`) | 0.81 | 0.94 | 0.04 | 0.82 |
| P_key-frames (`dcv3red_sd3fm_pkeyframes_s0`) | 0.76 | 0.93 | 0.04 | 0.77 |
| P_key-frames* (`…_pkeyframes_cont50k_s0`, control) | 0.76 | 0.93 | 0.05 | – |
| P_key-frames+ft, per-frame (`…_pkeyframes_fu_frame_ft50k_s0`) | 0.84 | 0.96 | 0.03 | – |
| P_z→future+reward (`dcv3red_sd3fm_preward_s0`; no reward here, see below) | 0.21 | 0.61 | **0.19** | – |
| DreamerV3 + SD3 decoder (`dreamerv3_dcv3red_tbptt256`) | 0.21 | 0.60 | 0.05 | 0.28 |
| Ceiling (reader on the real VAE frame) / positive control P_ctx | 0.86 / 0.88 | 0.96 / 0.97 | | 0.86 |

- All are flat in xi. Seen episodes 0–249 / 250–499 (ceiling 0.90 / 0.83): P_ctx 0.28 / 0.24, P_ctx=h_t 0.91 / 0.82,
  P_txt 0.45 / 0.42, P_key-frames 0.82 / 0.74, P_txt+ft per-frame 0.85 / 0.83, P_key-frames+ft 0.86 / 0.79,
  P_z→future+reward 0.24 / 0.26 (CSVs in `figures/drawercube_recall/seen{,_b}/`).
- P_ctx scores above the prior only through the "empty table → full drawer" cue. P_txt's loss is mostly UNREADABLE
  smears for 1–3 cubes; its log alone implies the right count 0.82 of the time.
- **P_z→future+reward on the cube-drawer** (2026-11-24/25, `scripts/dc_preward_chain.sh`): the store has no reward
  array, so the SMT stage 1 `dcv3red_k5_smt_unif0p1_s0` ran with `--coef-reward 0` (future head only, k5, uniformity
  0.1, 20k steps, batch 32); its z was expanded to raw frames (`scripts/expand_k5_memory.py`) and read by a WM trained
  from scratch with P_ctx's recipe (200k × 128, RoPE on). Below P_ctx, with many UNREADABLE smears. Its SMT z holds only
  part of the contents (slot probe 0.78, exact 0.41; see below).
- **Dreamer** (2026-11-30, `configs/dreamer/train_drawercube_v3red_tbptt256.yaml`; size12M, 8 streams × 256-step
  sequential TBPTT with carried state, 150k steps, 3060 Ti, ~17 h; run dir
  `logdir/world_model/dreamerv3_dcv3red_tbptt256/2026-11-30_14-14-48_seed0`). Gradient horizon 256 < median xi.
  Recall via `scripts/drawercube_recall_eval_dreamer.py`: its own 64 px decoder caps the reader at 0.54 (recall 0.12),
  so a new decoder maps the frozen Dreamer state to SD3 latents (`scripts/dreamer_sd3_decoder_dc.py`,
  `outputs/dreamer_sd3dec/dcv3red_s150k`): recall 0.21, ceiling 0.88, m ≥ 1 0.15 (P_ctx 0.18).
- Qualitative talk images: `figures/qualitative_checks/drawer3/final_4702/` (episode 4702; Dreamer's draw is from
  episode 4529); rollout videos `figures/drawercube_recall/videos/`.
- Presentation names (user, `--pres`): P_ctx = No memory, P_ctx=h_t = History of observations, P_txt = VLM event
  annotation, P_key-frames = VLM events + keyframes.

## SMT sufficiency runs (2026-11-28/29; SMT stage 1 only, no world model trained on them)

Goal (user): make the cube-drawer SMT memory z **future-sufficient** with the OGBar A4 recipe (FramePool decoder input,
decoder width 128 × 2 layers, z → 8 tokens), a 20-step decoder window (`dec_chunk 20` at k5 = 100 raw frames), and
up-weighted drawer-opening frames (user asked for this explicitly on this env). Runs `logdir/smt_sd3/dcv3red_k5_smt_a4k20_w{0,30}_s0`
(`scripts/dc_suff_chain.sh`; w10 never ran), weight keys from `scripts/add_open_weight_dc.py`. Evaluated on **training
episodes** (fit first): `scripts/probe_suff_dc.py` (probe slot occupancy from z at `hidden_end`, 2,000 eps) and
`scripts/imagine_open_dc.py` (the SMT future head imagines the `first_open` frame from z, then the slot reader); CSVs
in `figures/drawercube_suff/`.
- Both reach linear-probe exact contents 1.00 (w30 from 6k steps, w0 by 18k). Imagined opening exact: w0 0.99 at
  18k–24k; w30 peaks 0.99 at 9k, then ~0.8 (slot 0 rendered empty — decoder rendering, the z probe stays 1.00). A
  swapped z gives ≈ majority, so z is not leaking through frames.
- References: old SMT `dcv3red_k5_smt_unif0p1_s0` probe slot 0.78 / exact 0.41; a probe on the frame at `hidden_end`
  0.64 / 0.27; majority 0.51 / 0.06.

## Pitfalls

- `scripts/drawercube_recall_eval.py` **defaults to `--tag v3`**, whose store is deleted: always pass `--tag v3red`.
  `scripts/launch_sd3fm_pair.sh` / `launch_sd3fm_full_pair.sh` still point at the deleted v1 paths.
- The reader ceiling (0.856) is VAE colour bleed, not the model; compare against it, not 1.0.
- The reader has no "is this a cube at all" check: imagined colour washes are often read as a confident EMPTY, not
  UNREADABLE.
- References that ignore the cubes outside are too low (see the conditional prior above).
- The k5 cache samples only phase 0 (raw frames 0, 5, 10, …); it predates the 2026-12-07 rule that k = 5 must sample
  every phase.
- `dcv3_sd3fm_h8f16_s0` (multicolour) and `dc_sd3fm_h8f16_s0` (v1) results came from deleted stores; v1's Dreamer run
  `logdir/world_model/dreamerv3_drawercube_tbptt256/` (stopped at ~102k, never memory-scored) is still on disk.
- Full drawers fail more often during unloading (most retries are m = 4).

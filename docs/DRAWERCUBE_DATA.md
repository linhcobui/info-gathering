# Two-drawer cube scene: play dataset

**Status (2026-12-08): only the all-red v3red store is on disk (§0b): `data/drawercube_v3red_train.zarr`, its 512 px mp4s and SD3 caches. The v1 two-drawer store below and its SD3 cache were DELETED 2026-11-21 (disk full); the multicolour v3 store, its mp4s and SD3 cache were DELETED 2026-11-22. `scripts/launch_sd3fm_pair.sh` / `launch_sd3fm_full_pair.sh` still point at the deleted v1 paths.**

*v1 status as of 2026-11-08:* `data/drawercube_train.zarr` complete — 5,000 episodes, 7,507,715 frames, 9.2 GB.** Length at frameskip 2: mean 751, min 445, max 1,133 steps (cut just after the first drawer opens: mean 434, min 236, max 645). Cube counts 1/2/3/4: 1,420 / 1,339 / 1,139 / 1,102 (not uniform: rejected attempts are redrawn with a new seed, and episodes with more cubes fail more often). Cubes left outside 0/1/2: 4,427 / 459 / 114. 542 episodes needed a retry (at most 4). A third memory environment, after
the shell game and OGBar: cubes are put into drawers, the drawers are pushed in under covers, and when a drawer is
pulled back out the same cubes must be there. Code: `src/drawercube/` (scene `env.py`, scripted play `play.py`),
generator `scripts/generate_drawercube.py`, config `configs/drawercube/train.yaml`.

## 0a. Env v3: one drawer (2026-11-10, current)

**Store (2026-11-11 overnight run):** `data/drawercube_v3_train.zarr` (64 px `rgb` = exact 8×8 box mean of a 512 px
render; arrays as v1 plus `n_loaded`; `drawer_slide` (N, 1), `content` (N, 1, 4)), one H.264 mp4 per episode at
512 px in `data/drawercube_v3_train_512px/ep<index:05d>.mp4` (20 fps, CRF 18; mp4 frame t = `rgb[t]`; stored 512 px
frames would be ~3.7 TB), SD3 cache `data/cache/drawercube_v3_train_sd3_64px.zarr`. Pipeline:
`scripts/drawercube_v3_pipeline.sh`; checker: `scripts/check_drawercube_v3.py`.
**Bug caught before the run:** the counts' generator was first seeded with the same integer as the episode's own
generator, so on attempt 0 the colours were a function of m and n (a full drawer always held green). Fixed with the
`[plan_seed, 1]` seed; the checker now fails a store whose P(colour in drawer | m) is far from uniform.

`version='v3'`, config `configs/drawercube/train_v3.yaml` → `data/drawercube_v3_train.zarr` (generated 2026-11-11, DELETED 2026-11-22).
Same drawer mechanics, handle, release, ground and opaque black-gripper arm as v2 (table below), except:

| | v3 |
|---|---|
| Drawers | **one**, the wood one (cabinet tan (0.55, 0.40, 0.26), tray darker (0.40, 0.28, 0.17)), centred at x = 0.44 (where the two were); matte (reflectance 0, specular 0.05, shininess 0.1; v2's reflectance 0.3 mirrored the cubes in the drawer) |
| Cubes | **loaded count m ~ U{0..4} first, then total n ~ U{m..4}** (user choice (b), 2026-11-11), both drawn from `default_rng([plan_seed, 1])`, plan_seed = master_seed·10⁷ + index·100, which does not change when a rejected attempt is retried (else full drawers, which fail more, end up under-represented: m = 4 was 13 % before this fix). Colours drawn with replacement from **0 red, 1 yellow (0.98, 0.84, 0.12), 2 purple, 3 green**. Expected: P(m) = 20 % each; P(n = 0..4) = 4 / 9 / 16 / 26 / 46 %; cubes left outside 0 / 1 / ≥ 2 = 46 / 26 / 29 %. |
| Episode | start (n cubes at random spots in the zone, ≥ 7 cm apart) → load the m (randomly chosen) cubes, random order, random distinct slots → close → hidden period of T ~ N(200, 50) clipped 50–400 steps whose activity depends on the n − m cubes left outside: **0 → random arm moves, 1 → repeated pick-and-place of that cube on the table, ≥ 2 → move/stack play (60 % stack)**; the primitive running when T expires is finished → open (`first_open`) → unload every cube in the drawer to a free spot in the zone (on top of a table cube if none is free) → close → end |
| Start / unload zone | x 0.36–0.58, y −0.28 to −0.20 (as v2); see `figures/drawercube_v3/init_zone_and_slots_512_and_64px.png` |
| Ground | v2's matte dark blue, but 12 m × 12 m (OGBench's is 2 m × 2 m, so its edge and the empty sky showed at the top of the low camera's frame) |
| Camera | azimuth 165°, elevation −30°, **0.56 m from (0.50, −0.10, 0.07)** → pos (0.9684, −0.2255, 0.35), xyaxes (0.2588, 0.9659, 0, −0.483, 0.1294, 0.866): the closest distance that keeps the start zone, the open drawer with its handle, the cabinet front and a cube carried 16 cm up inside 92 % of the frame (the cabinet's back end may be cut). Objects are 1.34× larger than at 0.75 m; arm-hidden cube pixels rise from 8.0 % to 10.5 %. Direction (first sweep, at 0.75 m): Chosen by measuring how much of the cubes the arm hides (segmentation with vs without the arm, every 4th frame of 10 test episodes, 128 px) for azimuth 135–180° × elevation −30/−35/−40°: 135°/−30° 7.6 %, **165°/−30° 8.0 %**, 150°/−30° 9.5 %, 180°/−40° (towards v1's direction) 15.1 %; lower is better at every azimuth. 165° was the least-occluding view between the 135° view and v1's straight-on view. Table: `figures/drawercube_v3_cam165/camera_occlusion_sweep.csv`. |
| Store arrays | `drawer_slide` (N, 1), `content` (N, 1, 4); `colors` uses the v3 ids above; `color_names` attr is set from the env |
| Hidden check | cube in any slot / all four vs empty, drawer closed: 0 pixels differ by more than 3 levels |

200-episode test store `data/drawercube_v3_test200.zarr` (rule (b) + plan_seed; 16 workers, 3.0 min): 16 retries
(10 of them m = 4: a gripper finger misses or hits a neighbour when unloading a full drawer), mean 943 frames (461–1,609).
Observed m = 0/1/2/3/4: 20/22/18/25/14 % (independent draws; ±2.8 % sampling s.d. at 200 episodes); n = 0..4:
4/9/17/32/38 %; outside 0/1/≥2: 42/28/30 %. Previews: `figures/drawercube_v3_subset/` (made with the earlier m ~ U{0..n}
rule; same scene and actions).

## 0b. v3red: every cube red (2026-11-11)

Identical to v3 except every cube has colour id 0 (red, `CUBE_PALETTE_V3[0]`). Config
`configs/drawercube/train_v3red.yaml` (= `train_v3.yaml` + `cube_color: 0`, new out / video paths) →
`data/drawercube_v3red_train.zarr`, mp4s `data/drawercube_v3red_train_512px/`, SD3 cache
`data/cache/drawercube_v3red_train_sd3_64px.zarr`, world model `logdir/sd3fm/dcv3red_sd3fm_h8f16_s0` (same settings
as `dcv3_sd3fm_h8f16_s0`, on cuda:1). Pipeline `scripts/drawercube_v3red_pipeline.sh` (log
`logs/drawercube_v3red_pipeline.log`); rendering, cache and training all on GPU 1.

* `cube_color` (yaml → `generate_drawercube.py` → `Episode(cube_color=...)`, also stored as attrs `cube_color`):
  the colours are still drawn with `rng.integers(0, 4, size=n)` and then overwritten, so the episode RNG stream is
  unchanged. Default `None` = v3 behaviour (replay of v3 episodes 0 and 1348 still bit-exact after the change).
* **Paired with v3:** red episode i has the same seed, attempt, m, n, positions, plan, actions, proprio and cube poses
  as v3 episode i (cube colour only changes rendering, so the same attempts are accepted / rejected). Only `rgb`,
  the mp4s and `colors` / `content` differ.
* The checker skips its colour/count independence check when only one colour occurs, and its replay reads
  `cube_color` from the store attrs.
Results on v3red (recall of every memory variant): [ABLATIONS.md](ABLATIONS.md) §5 and the `drawercube` skill.

## 0. Env versions (2026-11-10)

`TrayCubeEnv(version=...)`, `Episode(seed, version=...)`, config key `env_version`. Everything not listed is identical
(slots, loading floor, side rims, cube handling, episode script).

| | v1 (`data/drawercube_train.zarr`, configs/drawercube/train.yaml) | v2 (configs/drawercube/train_v2.yaml → `data/drawercube_v2_train.zarr`, **not generated yet**) |
|---|---|---|
| Camera `front_pixels` | OGBench cube-env pose, looking down −x at 39°: covers read as flat mats, the slide as a sideways shift | front-left and low: azimuth 135°, elevation −30°, 0.8 m from (0.44, −0.06, 0.07) → pos (0.9299, −0.5499, 0.47), xyaxes (0.7071, 0.7071, 0, −0.3536, 0.3536, 0.866). Reads as a chest of drawers; the arm comes from behind on the left and covers less than from the earlier −50° draft. |
| Drawer front | 1.5 cm rim | 6.2 cm panel, as wide as the cabinet's outside (overlay front). Closed = panel's back face flush with the cabinet front (joint limit). A 7.1 cm panel made cube loading fail ~3× more often. |
| Drawer back | 1.5 cm rim + a raised deck (rim height) behind it | a solid block (5.5 cm high, 10 cm long) that never leaves the cabinet. Fully extended (joint limit) = block front flush with the cabinet front. |
| Rest / scripted open position | slide 0 (limit at −2 cm) | slide 4 mm, i.e. 4 mm short of the end stop (resting against the stop let the gripper rattle the drawer and tip cubes: 3 → 0 failures on 12 hard seeds) |
| Travel | 15.5 cm | 12 cm (= the loading area's depth) |
| Cabinet | open front, 6.5 cm inside, front 3 mm behind the open drawer | same box; front face flush with the open block, plus a header strip across the top of the opening (bottom at 5.8 cm) that the closed front panel overlaps, so no light gets in over the panel |
| Handle | L prism: low arm 5.5 cm out + 4 cm upright plate | pull handle: bar (9.4 cm wide, 1.2 cm thick, z 2.0–4.4 cm) on two 1 cm standoffs at its ends, 5.5 cm out (finger clearance). The bar is where the upright was, so the grasp site and scripted grasp are unchanged. |
| Colours | both drawers Scene blue; OGBench checker floor with grid marks | drawer 0 (far, left in v2 view): cabinet light green (0.45, 0.70, 0.42), tray (floor, rims, front, block) darker green (0.30, 0.50, 0.28). Drawer 1 (near): cabinet tan wood (0.55, 0.40, 0.26), tray darker wood (0.40, 0.28, 0.17). Ground: one flat matte dark blue (0.10, 0.13, 0.20; specular, shininess, reflectance 0), no checker or grid marks. Lighter tans read orange next to the orange/yellow cube; (v2 has no green cube.) |
| Release after a pull/push | open to 0.3 closure while rising | loosen to 0.6 closure, rise from step 3, open fully from step 6 (opening at once kicked the drawer back ~2 cm) |
| Cube colour 3 | green (OGBench) | **purple** (0.61, 0.28, 0.82): green was too close to the green drawer. Colour ids in v2 stores: 0 red, 1 blue, 2 orange, 3 purple. |
| Robot arm | see-through, purple gripper (OGBench pixel default) | opaque, gripper in its usual black / grey; it can still hide a handle or a slot while it works there |
| Hidden check (cube in each slot vs empty, both closed) | 0 differing px | 0 pixels differ by more than 3 levels (the only differences, ≤ 3, are on the translucent arm) |

v1 still reproduces the store exactly (episode 0 re-simulated: proprio identical, 64 px frames within 2 levels).
v2 test store `data/drawercube_v2_test32.zarr` (32 episodes, 16 workers, ~1 min): 4 retries (v1: ~11 %), mean 1,226
frames. Previews: `figures/drawercube_v2_lowcam/` (older drafts: `figures/drawercube_v2/`, `_v2_handles/`, `_v2_wood/`, `_v2_green/`, `_v2_final/`).

## 1. Scene

Built on OGBench cube-quadruple (UR5e + Robotiq 2F-85, its table, its `front_pixels` camera); the OGBench submodule is
imported, never edited.

| Part | Spec |
|---|---|
| Drawers | Two, side by side: drawer 0 farther from the camera (x = 0.335 m), drawer 1 nearer (x = 0.545 m). Each slides 14.5 cm along +y under its own cover. |
| Drawer floor | 16 cm wide (x) × 12 cm deep (y), 1.5 cm rim on all four sides; a raised deck (rim height, 10 cm) behind the back rim always stays under the cover. |
| Slots | Fixed 2 × 2 grid per drawer, centres at ±3.6 cm (x) and ±3.2 cm (y) from the drawer centre. Slot 0 = handle side, far from the camera; 1 = handle side, near; 2 = cover side, far; 3 = cover side, near. |
| Covers | 25.6 cm inside, 6.5 cm inside height; closed on every side except the drawer opening. They run past the right image edge. |
| Handle | L-shaped prism on the front rim: 5.5 cm base, 4 cm upright, 11.8 cm wide (the Scene drawer handle's width). The gripper closes on the upright with its fingers along the slide direction. |
| Colours | Drawers and covers: OGBench Scene drawer blue (0.6, 0.72, 0.94). Cubes: OGBench's red, orange, green and a darker blue (0.10, 0.22, 0.62) so a blue cube stands apart from the drawers. |
| Physics | Cube and floor friction 1.5, `condim` 4; slide damping 15. The closed position is 5 mm short of the joint limit so a closing finger can't shove a closed drawer further in. |
| Hidden check | With the drawers closed, a render with 3 cubes inside equals one with none (no differing pixel apart from a cube on the table). |

## 2. Episode

| Step | What happens |
|---|---|
| Start | 1–4 cubes (uniform), colours drawn with replacement from the 4, at uniform random spots in the start zone (x 0.36–0.58, y −0.28 to −0.20; centres ≥ 7 cm apart), turned ±9°. Both drawers open and empty. 10 settle steps. |
| Load | Random drawer first. First drawer gets m1 ~ U{1..n} cubes, the second m2 ~ U{1..n − m1} (0 if none remain). Random cubes, random free slots. |
| Close | Both drawers, random order. |
| Hidden | T ~ N(200, 50) steps, clipped to 50–400. Cubes still outside: 0 → random arm moves (kept above covers and handles); 1 → pick-and-place to random free spots; 2 → stack or move (60 % stack). The action running when T expires is finished. |
| After | open / unload (every cube back to a free spot in the zone) / close for each drawer, in a random interleaving with open < unload < close per drawer. |
| End | 10 steps. |

Under the load rule most episodes leave no cube outside (about 88 %; 9 % one cube, 2.5 % two), so the hidden period is
mostly random arm moves.

The robot is a scripted controller that reads the simulator state (drawer slide, cube poses). Every scripted step is
checked against the simulator afterwards (cube within 2 cm of its slot and resting flat; drawer within 6 mm of closed or
2 cm of open; unloaded cube back on the table). An episode is also rejected if a drawer's contents differ between
closing and the end of the hidden period, if they differ from the plan, or if any cube is left in a drawer at the end.
A rejected episode is regenerated with the next seed (`seed = master_seed·10⁷ + index·100 + attempt`).

## 3. Store

`data/drawercube_train.zarr`, one flattened store; `episode_ends` marks boundaries. **Frame t is observed before action
t**; an episode's last frame has action 0.

| Array | Shape, dtype | Meaning | Training may read |
|---|---|---|---|
| `rgb` | (N, 64, 64, 3) uint8 | `front_pixels` camera, **rendered directly at 64 px**. Zstd 9, 64-frame chunks. | yes |
| `action` | (N, 5) float32 | OGBench action in [−1, 1]: Δx, Δy, Δz, Δyaw of the end effector, gripper (+1 close) | yes |
| `proprio` | (N, 5) float32 | effector x, y, z, yaw, gripper closure | if the comparison allows proprioception |
| `cube_pos` | (N, 4, 3) float32 | cube centres; NaN for cubes not in the episode | no (labels) |
| `drawer_slide` | (N, 2) float32 | 0 = open, 0.145 = closed | no |
| `content` | (N, 2, 4) int8 | colour id resting in each drawer slot, −1 empty | no |
| `phase` | (N,) uint8 | 0 start, 1 load, 2 close, 3 hidden, 4 after, 5 end | no |
| `episode_ends`, `episode_seeds`, `n_cubes`, `colors` (E, 4), `hidden_steps`, `n_outside` | per episode | | no |
| `episodes.jsonl` | one JSON line per episode | plan, drawer order, T, action order, every scripted step with its check, frame indices of `start`, `loaded`, `closed`, `hidden_end`, `first_open`, `end` | no |

Colour ids: 0 red, 1 blue, 2 orange, 3 green.

## 4. Size and cost (measured on a 16-episode test store)

| | |
|---|---|
| Episode length | ~1,400 frames on average (70 s at 20 Hz); about 1,350–1,750 for 4 cubes |
| Disk | ~1.3 KB per frame, all arrays (Zstd 9 images); ~1.9 MB per episode; ~9.5 GB for 5,000 |
| Generation | ~11 s per episode per worker; 16 workers → ~70 episodes/min, about 75 min for 5,000. The writer appends 20 episodes at a time and at most 48 finished episodes wait in RAM (the first attempt queued 52 GB and was stopped). |
| Rejected attempts | ~11 % of attempts, mostly a drawer opened 2.0–2.1 cm short of fully open (limit 2 cm, the most that still shows the back slots) |

Resolution: 64 px only. The user dropped 224 px renders and DINO models (2026-11-07), so there is no 224 px copy.

**Frameskip.** The store keeps every control step (k = 1, 20 Hz). Frameskip is applied by the data loader: with k = 2 a
model step is every second frame and its action is the 2 raw actions concatenated (10-D). Episodes become ~700 model
steps on average (502–924 in the test store); the end effector then moves up to 7.3 cm per model step (95th
percentile 5.1 cm), against 4.1 cm (2.9 cm) at k = 1.

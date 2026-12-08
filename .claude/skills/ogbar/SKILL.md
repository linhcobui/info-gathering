---
name: ogbar
description: What OGBar (the "CoM bar" / hidden-mass bar environment, an OGBench cube-single variant) is — a 40 cm bar whose centre of mass is hidden, a weak gripper so off-COM grasps tilt, a raised slot that only takes a level bar, scripted play episodes, the zarr layout with privileged keys, the stores on disk (v4 one-tone, v5 two-tone red/blue, the v5 search-expert / insert stores, the v4 turn stores), the first / level / tilted world-model evaluation, the models tried (DINO-WM, OGBar-SMT, SD3 P_ctx and carried-b world models, TENET plan, privileged alignment), the GCBC info-gathering policy demo (bisection expert, memory arms none / DMT b / IMPRINT / P_key-frames / VLM key frame / true CoM, turn test, 200-demo run) and known issues. Use when working on, explaining, regenerating, training on or evaluating anything about OGBar / the bar / CoM / hidden mass, or the GCBC insert policy on it.
---

# OGBar: the bar with a hidden centre of mass

Full spec: [docs/OGBAR.md](../../../docs/OGBAR.md) (environment, play policy, store), with the model docs
[docs/OGBAR_SMT.md](../../../docs/OGBAR_SMT.md) and [docs/OGBAR_TENET.md](../../../docs/OGBAR_TENET.md); the SD3 /
carried-b line and the standard eval in [docs/OGBAR_B_OBJECTIVE.md](../../../docs/OGBAR_B_OBJECTIVE.md); a DINO return
plan (not launched) in [docs/OGBAR_DINO_V4.md](../../../docs/OGBAR_DINO_V4.md); the policy demo in
[docs/GCBC_MEMORY_PLAN.md](../../../docs/GCBC_MEMORY_PLAN.md) (v2, current) and [docs/GCBC_DEMO.md](../../../docs/GCBC_DEMO.md)
(v1). How the KL-annealed memory z is made and carried: skill `carried-belief`. This skill is the short mental model
plus the current state.

## What it tests

A hidden **physical** property instead of a hidden object position. The bar looks the same end to end, but its
mass sits in two hidden point masses, so its **centre of mass (COM) offset c changes per episode**. A model cannot
see c; it can only **infer** it from how the bar behaved when lifted (which way and how far it tilted), then has to
carry that belief forward to predict later events (does a slide-in seat?). This is the inference axis with a
continuous hidden variable, plus memory: the evidence (a probe) comes long before the payoff (a slide-in).

## Scene (v3, config `configs/data/ogbar_slot_v3_flat_noslip.yaml`)

- **Bar:** a capsule 40 cm long, 4 cm across, 200 g total in two point masses at ±18 cm, W_R ~ U(30, 170) g, so
  **c = (W_R − W_L) / 200 g × 18 cm is uniform on ±12.6 cm**. The shell has no mass; inertia comes from the masses.
- **Gripper:** OGBench UR5e + Robotiq with flat pads, a deliberately **weak grip** (force range 0.75) and MuJoCo's
  no-slip solver, so friction either holds or slips. Gripped within ~4.5 cm of the COM the bar hangs level;
  5–6.5 cm is borderline; ≥ 7 cm it swings to 25–50°.
- **Slot:** two raised end blocks with round pockets (x 0.425, y −0.20), entered **only by sliding** sideways at
  pocket height while level. Success (`success` per frame) = touching the slot, not the fingers or floor, middle
  within 1 cm, within 3° of level. Seating rate falls with grip distance from the COM (81% at 0–1 cm → 0% at 6–8 cm).
- **User rule: natural physics only.** No scripted drops or thresholds; an off-COM grasp must fail by physics.
  One global sliding friction (0.4; the bar 0.7), never per-surface tweaks.
- Standalone copy of OGBench in `src/ogbar/` (`envs/bar_env.py`, `oracle.py`, `play.py`, `mass.py`,
  `generate.py`, `recorder.py`); the `submodules/ogbench` checkout is never edited or imported.

## Episodes (scripted "play")

- **1000 steps at 20 Hz** (shorter only if the bar leaves the workspace or becomes unreachable). The policy draws
  plans of units: 0–4 **probes** (grip at a random point ±12 cm, lift 10–25 cm, hold 2 s, put back), a
  **slide-in** (p 0.6; always followed by a push-out if it seated), a **smash** (grip anywhere, push in without
  levelling, p 0.5), free carries, and **clear** pushes whenever the bar is stuck at the slot.
- A slide-in only happens after the bar has been lifted at least once in the episode.
- OGBench "noisy" action noise: per episode ξ ~ U(0, 0.1), per step Gaussian ξ × (1, 1, 1, 3, 1).

## Store layout

Flattened zarr, `episode_ends`; **frame t is the state before action t**.
- Model inputs: `rgb` (224 px side camera `side_pixels`, arm semi-transparent), `action` 5-D in [−1, 1]
  (dx, dy, dz, dyaw, gripper), `state` 28-D (contains the bar's exact pose: leave it out for a pixels-only model).
- Privileged (attr `privileged_keys`, never inputs): `bar_com_world`, bar pose / velocities / tilt, grip contacts,
  `success`, `terminal`, full `qpos`/`qvel`, policy labels (`segment_type`, `oracle_phase`, `grasp_offset_s`,
  `com_estimate`, …), and tables `episode/` (`com_offset_c`, `w_left`, `w_right`, …), `segment/`, `pickup/`.
- **Frameskip k = 5** in the loader for the OGBar models so far: 200 model steps per episode, 25-D action
  (5 raw actions concatenated, never subsampled).

| Store (old machine) | What |
|---|---|
| `data/ogbar_v3_400.zarr` | 400 play episodes, master seed 0, 396,972 frames, 5.5 GB |
| `data/ogbar_v3_heldout200.zarr` | 200 more play episodes, seed 1 (`--seed 1`), the honest held-out set |
| `data/ogbar_v3_eval5.zarr` | 5 probe-only episodes, c = −12.6 … +12.6 cm, bar side-on, fixed grasps −12, +12, 0, −6, +6 cm, no noise |

**v4 (2026-11-13, one-tone bar):** `data/ogbar_v4_train.zarr`, config `configs/data/ogbar_v4.yaml`, pipeline
`scripts/ogbar_v4_pipeline.sh`. Cube-drawer v3 format: 5,000 episodes (held-out = last 500, 4500–4999), 64 px `rgb` =
8×8 box mean of a 512 px render, 512 px mp4 per episode (`data/ogbar_v4_train_512px/`), `proprio` (N, 5) = effector
x, y, z, yaw, gripper opening, `com_offset` (N,) = c in m every frame, `episodes.jsonl`, SD3 cache
`data/cache/ogbar_v4_train_sd3_64px.zarr` (+ k5 cache `ogbar_v4_k5_sd3_64px.zarr`). **No CoM leak**
(`play.com_rule: estimate`: slide-in only after ≥ 2 probe readings, at their estimate), `p_pair` 0.3: 31 % of episodes
have a slide-in, 31 % of those seat. Details: docs/OGBAR.md "v4 store".

**v5 (2026-12-01, current for new work): v4 re-rendered with a two-tone bar**, −x half red, +x half blue, so the
camera can tell the ends apart (visual-only geoms, `bar.two_tone` in `bar_env.py`; replayed from v4's qpos by
`scripts/rerender_ogbar_v5.py`, so episodes, actions and every label are identical to v4). Config
`configs/data/ogbar_v5.yaml`, pipeline `scripts/ogbar_v5_pipeline.sh`; store `data/ogbar_v5_train.zarr`, mp4s
`data/ogbar_v5_train_512px/`, SD3 caches `data/cache/ogbar_v5_train_sd3_64px.zarr` (every raw frame) and
`data/cache/ogbar_v5_k5_sd3_64px.zarr` (raw frames 0, 5, 10, .. only; holds the cached memories under `smt_z/<name>`).
Scripts pick the version from the env var `OGBAR_VER=v4|v5`. Result: the two tones changed nothing material (below).

Other OGBar stores on this machine (all 64 px, 20 Hz; `<name>_episodes.jsonl` next to each):

| store | what | episodes |
|---|---|---|
| `data/ogbar_v5_search.zarr` (+ `data/cache/ogbar_v5_search_sd3_64px.zarr`, mp4 `_512px/` for the first 100) | GCBC v2 **expert** demos: bisection search then insert (`scripts/generate_ogbar_search.py`, unit `search` in `play.py`), seed 11, 1.71 M frames; 2,770 seat (92.3 %), median 529 steps | 3,000 |
| `data/ogbar_v5_searchdev.zarr` (+ cache, mp4) | small dev set of the same expert | 40 |
| `data/ogbar_v5_insert.zarr` (+ cache) | GCBC v1 insert fine-tune: bar in front of the slot, PRIVILEGED grip at the true CoM + slide-in (`scripts/generate_ogbar_insert.py`); ~96 % seat | 2,000 |
| `data/ogbar_v4_turn.zarr` (+ `_512px/`) | turn-test expert (`scripts/generate_ogbar_turn.py`), regenerated after the swap-bug fix, then STOPPED: partial, unused | 289 |
| `data/ogbar_v4_turndev.zarr` (+ cache) | turn-test dev set | 6 |

(`data/ogbar_v4_turn_swapbug_episodes.jsonl` lists the 2,780 episodes of the buggy first turn store; `data/cache/
ogbar_v4_k5_sd3_128px_ep400.zarr` is a 128 px k5 cache of 400 v4 episodes for the decoder-size tests.)

**On this machine (2026-11) none of the v3 stores above exist**: only the repo moved (`new-machine-2026-11`). Regenerate with
`scripts/generate_ogbar.py` (`MUJOCO_GL=egl`, pin `MUJOCO_EGL_DEVICE_ID` to a GPU with free memory) before using
any path above; numbers in older notes were measured on the old stores. Disk is tight (the 400-episode store is
5.5 GB at 224 px). The benchmark has since dropped 224 px and DINO (user, 2026-11-07), so a regenerated OGBar would
likely be 64 px: ask before choosing.

## Models tried and what came out

- **DINO-WM** (faithful port, `src/world_model/models/dino_wm/`), with proprio, trained on all 400 episodes:
  1-step visual MSE 0.227 vs copy-last 0.657; never evaluated for COM. Its checkpoint stayed on the old machine.
- **OGBar-SMT** (frame-predicting SMT over DINOv2 tokens with a stochastic prior): memory gain ≈ 0.
- **TENET plan** ("On Latent Beliefs"): posterior f_post(z_t, a_t, o_{t+1}) only, **no prior**, reward decoder,
  three stages (memorise → find equivalent pairs → retrain with alignment). Plan only.
- **Privileged alignment run:** z pulled together across anchors by COM similarity; works only with a
  dissimilarity-weighted push (plain uniformity collapses or ignores c).
- **Memorisation trap:** a teacher's belief at step 0 correlated with c on training episodes (r 0.85) but not on
  held-out ones (r −0.01): frame 0 fingerprints a training episode. **Judge any COM probe or belief on held-out
  episodes** (eval5 is too small; ~50+ needed). (But for training the memory itself the user's rule is "fit before
  generalisation": choose on TRAINING episodes, no held-out gates; held-out is for the final report only.)
- **SD3-VAE flow world models on v4 / v5** (skill `sd3fm`; log in docs/OGBAR_B_OBJECTIVE.md). Score = mean |tilt error|
  of the imagined bar at later probe holds (tilt reader), seen (training eps 0–499) / held-out (4500–4999):
  - P_ctx (no memory) v5 `ogv5_sd3fm_h8f16_s0`: 24.1° / 25.3° (v4 23.0 / 25.1).
  - carried b (SMT A4 recipe → min-I bottleneck → DMT updater → WM conditioned on the carried b) v5 `ogv5_sd3fm_pa4rrinfomix_s0`:
    9.0° / 17.1° (v4 8.8 / 16.8). The two-tone bar did not help.
  - CLUB on I(b_t; x_t) (penalise what b shares with the current frame) `ogv5_sd3fm_pclub1_s0`: 10.5° / 16.5°: a better
    held-out probe of b did not reach the WM. tiltfut + x-CLUB `ogv5_sd3fm_ptiltfut_xclub_s0`: best "level" column so
    far (held-out first / level / tilted 22.7 / 11.5 / 17.3°).
  - Seen numbers are about half episode recognition: carried b is already 12.7° at the FIRST probe of seen episodes
    (no evidence yet) but 23.4° on held-out ones. Hence the first / level / tilted table below.
- **KL-annealed 512-d memory z (stage 11) carried by a GRU DMT updater** (`ogpost5_gkl11_gru_s_s0`): made for the policy
  demo, not yet put into a WM. Recipe, commands and results: skill `carried-belief`.

## Standard evaluation (user, 2026-12-04)

Report every OGBar world model as the **first / level / tilted** table (held-out first, then seen):
first = each episode's first probe (no evidence), level = later probes after >= 1 level earlier lift (< 5°),
tilted = later probes after only tilted lifts; per column mean tilt error, sign right, n, paired gain vs first.
`OGBAR_VER=v5 pixi run python scripts/ogbar_probe_split.py <runs> --split held-out|seen` (needs the later-probe and
`--probes first` recall CSVs). Definitions and the 2026-12-04 numbers: docs/OGBAR_B_OBJECTIVE.md "Standard evaluation".
Seen-episode scores include episode recognition (carried b is already 12.7° at the first probe on seen episodes).

## Policy demo: GCBC info-gathering insert task (2026-12-04 → 07, docs/GCBC_MEMORY_PLAN.md)

GCBC = goal-conditioned behaviour cloning (the name stuck; v2 has no goal image, so it is plain behaviour cloning).
Task: the bar starts on the floor in front of the slot, side-on; insert it. The **expert** (`search` unit) grips the
middle, lifts and reads the tilt; level (|tilt| < 2.5°) → slide straight in from the hand; tilted → put down and
bisect (the CoM lies on the side that went down; next probe at the middle of the remaining interval). Where to probe
next depends on ALL earlier tilts, and the bar lies flat between probes, so a 2-frame policy needs memory.

- **Policy** `scripts/gcbc_v2.py` (train / rollout / check_b): flow matching on a 25 × 5 action chunk (20 executed),
  inputs SD3 latents of frames x_{t−5}, x_t, proprio, and the memory b_t; 40k steps, EMA. Arm = `--mem none | dmt |
  imprint | keyframes | priv | vlmkf`. Trained on the 2,670 seated demos of `data/ogbar_v5_search.zarr` (last 100 seated
  = validation), cut before the expert's slide-out.
- **Eval (fixed in advance):** 200 fresh bars (env seeds 3e6 + i), 1,500 steps, final EMA checkpoint, 2 training seeds
  per arm. Primary score = **inserted within 1,500 steps** (20 Hz); paired per-bar bootstrap CI. Report
  `scripts/gcbc_v2_report.py` → `outputs/gcbc/v2_report.md`.

Results, inserted ≤ 1500, pooled over 2 seeds (expert itself: 92.3 % seated):

| arm (memory b_t) | inserted |
|---|---|
| none (b = 0) | 61.8 % |
| dmt: 8-d carried b of the frozen world-model DMT updater `ogpost5_a4rr_infomix_b8_s0` (never saw expert data) | **85.0 %** |
| imprint: same updater fine-tuned end to end with the policy | 84.8 % |
| P_key-frames: OGBar event-writer student, zero-shot on v5 | 84.0 % |
| kl11gru: 512-d KL stage-11 z, GRU + stitch-3 DMT updater (skill `carried-belief`) | 81.5 % (tie with dmt, p 0.19) |
| priv: true CoM | 90.2 % |

dmt − none +23.2 pts [+17.5, +29.2]; b frozen at t = 0 drops dmt to 48–54 % and kl11gru to 1 % / 16 % (the policies
use b's updates). Success at 200 bars does NOT separate memories: the decision-point probe (`scripts/gcbc_suff_probe.py`,
error of reading the expert's next grip from the memory) is none 4.3 cm, dmt b 2.5, P_key-frames 4.1, kl11gru R² 0.94
(vs 8-d b 0.77), yet the success rates tie. v1 (goal image, 8 frames, `scripts/gcbc_og.py`, docs/GCBC_DEMO.md) showed
NO memory effect (b = no-b = 25 % on 100 bars) and is superseded.

**Turn test (2026-12-05/06, `outputs/gcbc/turn_prefix_report.md`)**: one-tone v4 bar, a scripted prefix probes the
middle and spins the bar ~180°, then the policy takes over (`gcbc_v2.py rollout --prefix`; policies `t4bug_*` trained on
the buggy turn data). Inserted ≤ 2000 after the handover: none 23.2 %, dmt b 38.2 %, P_key-frames 39.2 %, priv 38.5 %,
b frozen 21.5 %. **No separation** between b and key frames (all at the priv ceiling of these policies; the spin grip
also leaves the gripper on the heavy side, a leak to every arm). The first turn store was invalid (the insert oracle
treated the bar as 180° symmetric and undid the turn; fixed by `BarMarkovOracle.exact_slot_yaw`).

**200-demo run (user 2026-12-07: "only 200 expert demos, for ALL arms")**: `gcbc_v2.py --n-train 200`, runs
`v2n200_<arm>_s<seed>`, chain `scripts/gcbc_n200_chain.sh` (+ `_rest`, `_fixup`, `_retry`), report
`outputs/gcbc/v2n200_report.md` (2026-12-07 20:22, PARTIAL). Inserted ≤ 1500: none 44.0 % (1 seed), kl11gru 44.8 %
(2 seeds), **vlmkf 24.0 %** (2 seeds), priv 52.5 % (1 seed); kl11gru − none +0.8 pts [−7.5, +9.0] (no gain at 200
demos), vlmkf − none −20.0 [−28.2, −12.0]. vlmkf = the Keyframe baseline of Workspace Models (arXiv 2609.20820) run
faithfully with our Qwen3.5-9B in the loop (`scripts/keyframe_vlm.py`, server `scripts/keyframe_vlm_server.sh`, one key
frame stacked before x_{t−5}, x_t). Missing: priv seed 1 (CUDA OOM on the shared GPU), P_key-frames (stopped by the
user). Plots of the arms trained on all 2,670 vs 200 demos (insert vs budget, 600-step cap, discounted return):
`figures/gcbc_n200/` (`scripts/plot_gcbc_cap600.py`, `scripts/plot_gcbc_discounted.py`). A 32-frame-context no-memory
arm (`scripts/gcbc_ctx32_chain.sh`, runs `v2_ctx32_s*`) is written but has no outputs.

## Known issues (from OGBAR.md)

1. **The true COM leaks into the actions (v3 only; fixed in v4 / v5 by `play.com_rule: estimate`):** in v3 a slide-in
   grips at the *true* COM unless ≥ 2 probes came first, so the recorded actions reveal c.
2. The probe-based COM estimate is weak (the ±4.5 cm level dead zone; some estimates off by ~10 cm).
3. Jerky empty-gripper travel; smashes sometimes seat (5/48); lopsided bars can be out of reach; per-frame
   `com_estimate` only updates when a slide-in uses it; a 20–40% tilt bias along world x.

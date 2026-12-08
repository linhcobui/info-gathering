# RMBench observe_and_pickup — paused (2026-12-07)

**Status: PAUSED by the user on 2026-12-07.** Reason: learning a memory from demonstrations alone has been very hard
to make work in this setting. The memory never reliably stored *which exact object* was shown, and the expert demos
give no training signal that needs it. No policy was trained and nothing was run on the benchmark itself. Every number
below is a probe on the memory, not a task success rate.

Method and design decisions: [RMBENCH_OBSERVE_METHOD.md](RMBENCH_OBSERVE_METHOD.md). This page records what was found
and where everything is.

## 1. The task, and the facts that shape it

- **Scene.** There are 5 objects on the table, each a different 3D model. They come from 5 types: toy car (6 models),
  mouse (3), stapler (7), bell (2), playing cards (3), so 21 models in all. One table object is the target, and an
  identical copy (same type, same model) sits on a shelf. About 20 % of the time a distractor is drawn from any type,
  so the target's type can repeat. In our 224 demos, **42 % have a distractor of the same type as the target**.
- **Success = the exact target model is lifted above 0.8 m** (`self.object[self.target_object_idx]`). Lifting a
  look-alike of the same type is a fail. Remembering only the type caps success at roughly 75–80 %.
- **Shelf exposure.** In the demos the wall appears at frame 44, so the shelf is visible for 44 frames (about 3 s at
  15 Hz). The arm starts moving at frames 67–68. **In the eval the wall appears during the first action**, so a
  policy sees the shelf in exactly one observation. The task also fails if an arm moves more than 3 cm before the
  wall appears. Published Mem-0 score: 3 %.
- Eval seeds start at 100000. The scene generator is the same as for the demos.

## 2. Demo quality: the released demos include failures

`scripts/rmbench_check_demos.py` rebuilds each scene from its seed under the **eval rules**. It feeds the recorded
14-d joint actions through `take_action`, the same way a policy acts, and replays the whole demo. An episode is good
only if all of these hold:

- the target goes above 0.8 m and is still above it at the end;
- no other object is above 0.8 m;
- no other object was pushed more than 5 cm.

| set | episodes | good | bad |
|---|---|---|---|
| released `demo_clean` (seeds 0–53) | 50 | 44 | eps 2, 4, 19, 20, 22, 33 (seeds equal the ep number) |
| new, seeds 1000+ | 60 | 60 | — |
| new, seeds 2000+ | 60 | 60 | — |
| new, seeds 3000+ | 60 | 60 | — |

A bad replay means the target was never lifted or was pushed along the table instead (ep 19: pushed 26 cm). Ep 19's
recorded video ends with the object in the gripper, but its recorded actions fail open-loop. The grasps are marginal:
good episodes finish with the target at only z ≈ 0.80.

The new demos come from `scripts/rmbench_collect.py`, the stock collector with a chosen first seed. Verified set:
**224 episodes**, listed in `data/rmbench/op_manifest.json` with paths, seeds and labels.

## 3. What was trained

The model is an SMT-style causal teacher producing memory m_t. Teacher input: DINOv2 ViT-S/14 patches of 4 cameras,
proprio and past actions. Two heads read the memory:

- head 1: m_t + current frame + future actions → future DINO;
- head 2: m_t + current and future frames → expert 8-action chunks to the episode end.

Training ran R0 (deterministic) → KL anneal in stairs (17 saved stages) → DMT carried updater b at every stage → rule-B
stage pick → linear probes. Probes: logistic regression, 5-fold cross-validation over episodes. They read the target's
type (5-way, chance about 0.22) and exact model (21-way, chance about 0.11) from the memory at **frame 60**, when the
wall is up and the arm has not moved. "1 shelf frame" = the demo with frames 1–43 removed, i.e. what eval shows.

| run | data | heads | result |
|---|---|---|---|
| v1 | 50 released demos | DINO-fed, width 256, depth 4 | Heads never used m: KL 423 → 0 nats with flat losses |
| v2 | 50 released demos | width 64, depth 2; head frame input = head-cam SD3 64 px, 2×2-pooled (256 numbers), no proprio | Swapping in another episode's memory barely hurts (actions 0.0014 vs 0.0023); probes at chance |
| v2 | **224 verified demos** | same as above | Memory now used by head 2 (actions 0.004 vs swapped 0.28), but item probes weak (below) |

**Item probes, 224 demos, carried b at frame 60:**

| stage | all shelf frames: type / model | **1 shelf frame (eval): type / model** |
|---|---|---|
| m1 (no KL) | 0.60 / 0.28 | 0.52 / 0.27 |
| 03 | 0.67 / 0.42 | 0.64 / 0.33 (best) |
| 10 | 0.72 / 0.52 | 0.57 / 0.36 |
| 13 (rule-B pick) | 0.75 / 0.45 | 0.61 / 0.23 |
| 15 (most compressed) | 0.58 / 0.37 | 0.48 / 0.22 |
| control: randomly initialised teacher, μ (all shelf frames) | 0.54 / 0.28 | — |
| control: raw pooled DINO, 4 cameras | 0.35 / 0.17 | — |

- The memory was trained on all 224 episodes. Only the linear probe holds out episodes, so these numbers measure
  **fit on the training episodes**. The memory does not hold the exact model even there.
- DMT works: carried b matches the teacher μ (stage 08: relative error 1.1 %, identical head losses).
- Deterministic R0 holds less item information (0.44 / 0.12) than a random teacher; the KL anneal brings some back.
- Table position of the target (side, slot) is near chance. That is fine, since it is visible.

## 4. Why it stalls

1. **50 demos:** the current frame identifies the episode, so the heads memorise "this layout → this motion" without
   using m (v1, v2-50).
2. **224 demos:** head 2 sees the future frames, and **the future frames show which object the arm reaches for**.
   Before the move the expert just holds still. So no loss term needs m to hold the item, and it is kept only as a
   side effect. The large memory-swap cost on actions comes from the arm's own state and phase: on the first 8-action
   chunk at the decision frames, swapping costs nothing (0.0046 vs 0.0058).
3. The demos show the shelf for 44 frames and the eval for 1, so a memory fitted to the demos leans on repeated looks.

Options ruled out by the user: cross-fitted heads (see memory no-cross-fitting), reveal-window weighting, no-obs decoders.
Any fix must change what the objective rewards within those rules.

## 5. Where everything is

| what | path |
|---|---|
| Submodule + env setup | `submodules/rmbench`, pixi env `rmbench`, `scripts/setup_rmbench.sh` |
| Replay checker / collector / manifest | `scripts/rmbench_check_demos.py`, `scripts/rmbench_collect.py`, `scripts/rmbench_manifest.py` |
| Check results | `data/rmbench/check/*.json` (+ last head-cam frame per episode, `*_frames_*.npz`) |
| New demos (180, HDF5 + video) | `data/rmbench/demos/s{1000,2000,3000}/` (1.5 GB) |
| Verified manifest (224) | `data/rmbench/op_manifest.json` |
| Feature caches | `data/rmbench/op200_dino/` (224 eps, 33,558 frames, DINO 4 cams + head SD3; **26 GB**), `data/rmbench/op_dino/` (50 released; 5.6 GB) |
| Model / training | `src/rmbench_mem/model.py`, `scripts/rmb_mem.py` (`--cache`, `--t-max`), `scripts/rmb_dmt.py`, `scripts/rmb_probe.py` |
| Pipelines | `scripts/rmb200_chain.sh`, `scripts/rmb_chain.sh` (env `R0`, `KL`, `DARGS`) |
| Runs | `outputs/rmb_mem/r0_200_s0`, `outputs/rmb_mem/kl_200_s0` (stages, `dmt_*`, `probe.json`, `select.json`; stage 04 DMT missing, out of GPU memory); 50-demo runs `r0_s0`, `kl_s0`, `_v1_dino_dec`, `init_ctrl` |

Practical notes:

- Each sim process takes about 4.5 GB of GPU memory. "cannot create buffer" means the GPU is full, not that the
  3060 Ti cannot render.
- Calling `get_obs()` every step renders all cameras and made the replay about 30× slower; the checker skips it.
- DMT holds the pooled cache on the GPU (6.6 GB for 224 episodes), so it only fits on the 4090.

## 6. If resumed

- The data side is done: 224 verified demos with caches.
- The memory objective must make the exact model necessary under the user's rules (§4). More demos alone will not do
  it, because the future frames still give the answer away.
- Not started: flow-matching policy on b (arms none / dmt / priv), and the RMBench sim eval (100 paired trials from
  seed 100000; report correct / wrong / no object lifted).

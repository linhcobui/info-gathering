# RoboCasa memory demo: "look once, look away, go back" (plan, 2026-12-03)

Deadline: **Thu 2026-12-10**. Compute: one RTX 4090 (24 GB) + one RTX 3060 Ti (8 GB), 32 CPU cores, ~45 GB free disk.

## 1. What we are beating

| | EpicWorldModel (arXiv 2610.05996, NeurIPS 2026) | DreamFAR (arXiv 2611.22001, Amazon FAR) |
|---|---|---|
| World model | ViT-Tiny encoder trained from scratch (224 px, 192-d latent) + flow-matching predictor over latents | 1.9B causal transformer, flow matching over a learned 16x16x16 tokenizer, 3 cameras at 256 px, 10 Hz |
| Memory | none: 3 history frames | 50 recent frames + 8 keyframes retrieved at predicted contact changes (labels from a fine-tuned VLM) |
| Shows imagination? | **no** (latent model with no decoder; uncertainty only as a number) | yes, video metrics (PSNR / LPIPS / FID over 60 s) |
| Memory demo | RoboCasa NavigateKitchen: fridge out of view at the start, the robot explores until it sees it (5/6 successes at visibility < 0.5, 39 occlusion episodes in total) | PSNR 18.66 -> 19.25 with keyframe memory on one internal task |
| Hole | cannot tell "never seen" from "seen and forgotten": once the target leaves view for > 3 steps it is gone, the exploration bonus resets | hand-engineered memory (contact detector + VLM labels + pose retrieval); memory is raw frames, no belief, no uncertainty |

Our pitch: a world model with a **learned belief memory** remembers what it has seen, **you can see what it remembers** (imagined frames), its **uncertainty drops after one look and stays down**, and a planner using it goes straight back to things it saw long ago.

## 2. Environment and data

- **Simulator:** RoboCasa 0.2 from the ReMemBench fork (`submodules/ReMemBench`, it has `NavigateKitchen` and the `Mem*` tasks) on the matching robosuite fork (`submodules/robosuite`, branch `abs_robot`). Own pixi env: `pixi run -e robocasa python ...` (python 3.10, numpy 1.23.3, mujoco 3.2.6). Kitchen assets ~5 GB under `submodules/ReMemBench/robocasa/models/assets/`.
- **Robot:** `PandaOmron` (mobile base + arm). Arm parked; the agent drives the base (forward, sideways, yaw). Control 20 Hz; world model at **frameskip 5** (4 Hz) with the 5 raw actions concatenated (house rule).
- **Camera:** one egocentric camera on the robot (`robot0_agentview_center` or the base camera; pick by eye in the first video). Render 512 px, box-average to 64 px (as for OGBar v4/v5), keep 512 px mp4 for figures. **Decision on day 1:** if the target objects are only a few pixels at 64 px, store 128 px as well and train at 128 (16x16x16 SD3 latents, 4x the tokens).
- **Hidden variable (what must be remembered):** 1-3 target objects (distinct, large, saturated: e.g. a red pot, a yellow bowl, a blue kettle) placed at random counter / table spots **per episode**. Fixtures (fridge, sink) are NOT the memory target: a model can memorise the ~120 kitchen layouts from training and know where the fridge is without memory.
- **Episodes (scripted, ~150-250 model steps each):**
  1. *Look:* the robot turns / drives so a target is in view for a few steps.
  2. *Leave:* drive and turn away; target out of view for **Δ = 10-200 model steps**, random wandering.
  3. *Return:* drive / turn back so the target re-enters view (the reveal).
  Mix in episodes where a target is first seen only at the end (never seen before: the model should be uncertain) and episodes with several look/leave/return cycles.
- **Privileged labels (evaluation only, never model inputs):** object poses, robot pose, per-frame target visibility and pixel mask (segmentation render), time since last seen.
- **Size:** ~3,000-5,000 episodes, 40-60 CPU-hours of rendering (to measure on day 1). Store layout as the OGBar v4 store: flattened zarr, `episode_ends`, 64 px `rgb`, `action`, `proprio` (base pose; not a model input), privileged keys, `episodes.jsonl`; 512 px mp4 per episode. Disk: 64 px store + SD3 cache ~10-15 GB.

## 3. Encoder: frozen SD3-VAE (no learned encoder)

Same pipeline as every SD3-FM run: frames -> frozen SD3-VAE latents (64 px -> 8x8x16) cached in a zarr (`data/cache/robocasa_mem_sd3_64px.zarr`), the k=5 cache for SMT. Nothing in the encoder is trained.

## 4. Models (same SD3-FM backbone, equal steps: 150k x 128)

| Name | What | Role |
|---|---|---|
| P_ctx-3 | 3 history frames | EpicWorldModel's setting, memoryless |
| P_ctx | 8 history frames | our standard memoryless baseline |
| P_key-frames | 8 recent frames + 8 retrieved past frames (frames where a target was visible, ranked by robot-pose similarity, DreamFAR-style) | DreamFAR's memory idea in our backbone |
| **ours** | 8 frames + carried belief b (SMT teacher -> b -> causal updater (DMT) -> AdaLN) | the method |
| P_ctx=h_t | whole past (full-context WM) | upper reference |

Recipe for "ours", decided by **Mon 12-07** from the data: the shell-game carried-b recipe (min I on b, worked there: 1.00 on held-out swaps), with the OGBar lessons:
- feed x_t to the bottleneck decoder and penalise I(b_t; x_t) (CLUB) so b drops what is visible now;
- b larger than 8-d (object positions, several objects): 32-64;
- judge b by its value to the decoder, not by mean MSE (lift / reveal moments are rare in the window).
If it is not working by Monday, the method row becomes the SMT teacher's z fed directly (P_z->future, H4) and P_ctx=h_t carries the "memory works" claim.

## 5. Evaluations

1. **Imagination recall (headline):** context ends during the *leave* phase; feed the true *return* actions; the model imagines the frames up to the reveal. Score: is the target present at the right place in the imagined reveal frame? Reader = a small classifier trained on decoded real 64 px frames with the simulator's target mask (as the OGBar tilt reader and the cube-drawer slot reader). Plot % correct vs Δ, held-out episodes (new object placements, kitchens seen in training). 8-draw video grids per model.
2. **Visible uncertainty:** spread of the target location across 8 imagined draws (a) before the target was ever seen, (b) after one look, (c) after leaving for Δ steps. Ours: high, low, stays low. Memoryless: high, low, high again.
3. **Planning (closed loop in RoboCasa):** CEM with EpicWorldModel's settings (300 candidates, 30 iterations, 5 chunks of 5 actions, replanning) maximising a learned "target in view and close" reward head on the world model, plus their exploration bonus (beta x draw spread) for every model. No goal images (they leak information). Success and path length vs Δ, ~50 episodes per Δ bin. Expected planning cost ~2-3 s per replan at 5.5M parameters: fine for evaluation, not real time.

## 6. Timeline

| Day | Work |
|---|---|
| Thu 12-03 (tonight) | install RoboCasa env + assets (done / downloading); render-speed test; first scripted look-leave-return episode -> video for approval |
| Fri 12-04 | episode generator with labels; generate the store on CPU workers overnight; SD3 cache |
| Sat 12-05 | start P_ctx-3 (3060 Ti) and P_ctx (4090); SMT teacher for ours |
| Sun 12-06 | P_key-frames, P_ctx=h_t; b bottleneck + DMT |
| Mon 12-07 | WM on carried b; decide method row (section 4); readers for eval 1 |
| Tue 12-08 | evals 1-2 for all models; CEM planner + closed-loop eval 3 |
| Wed 12-09 | figures (house style), 8-draw videos, planning videos |
| Thu 12-10 | write-up |

## 7. Why not fine-tune DreamFAR (checked 2026-12-03)

- Their code says **RTX 4090 / Ada GPUs are not supported** (Triton kernels need more shared memory per SM); tested only on A100 / H100 / H200.
- 2.2B parameters (4.4 GB bf16 weights); a full fine-tune needs ~35 GB of optimizer state; adapter-only training at batch 1 on the 4090 would be very slow even if the kernels were replaced.
- Only the internal-YAM checkpoint is released (no ABC-trained one, despite the paper). ABC-130K is 23.3 TB, gated, MCAP, and has **no memory tasks** (closest: packing a bag); no hidden-state labels to score.
- Weights CC BY-NC 4.0.
We take their memory idea into our backbone instead (P_key-frames row) and beat it there.

## 7b. WEAVER as the base model (user idea 2026-12-03; preferred if it fits the 4090)

WEAVER (arXiv 2606.13672, Mila / CMU / McGill; code MIT at github.com/arnavkj1995/WEAVER, weights at huggingface.co/arnavkj1995/WEAVER) is **our architecture scaled up and pretrained**: frozen **SD3-VAE** (stable-diffusion-3-medium), spatial + causal temporal attention, flow matching with diffusion forcing, qk-norm, RoPE. 928M parameters (32 layers, width 1536), pretrained on DROID (real Franka, the same arm as RoboCasa's Panda), 192x320 per view, 2 views (wrist + exterior), 5 Hz.
- Its memory: 2 recent frames + **6 sparse past frames at stride 5** (about the last 6 s). Anything seen earlier is gone: the natural foil for a carried belief.
- Fine-tuning in the release: 25k steps, batch 8, lr 2e-5, on 4 H100s (~6 h). Plain torch 2.7.0, flash-attn optional, no custom kernels found (unlike DreamFAR). On one 4090: full fine-tune needs ~15 GB for weights + Adam state, so batch 1-4 with activation checkpointing; estimate ~1 day per 25k-step arm. **To verify with one smoke step before committing.**
- Plan if it fits: render the RoboCasa episodes with a fixed-base Panda and two cameras (wrist + exterior) at 192x320, 5 Hz, in WEAVER's data layout; fine-tune three arms on the 4090: WEAVER (its sparse memory), WEAVER without memory, **WEAVER + our carried b** (zero-initialised projection of b into the AdaLN modulation; b trained on the 3060 Ti in parallel from SMT on the same SD3 latents). Imagination quality from a 928M pretrained model is far better than our 5.5M SD3-FM for the figures.
- Planning with WEAVER is slower (their planning step: 1.45 s for batch 4, horizon 15, on an RTX A6000 Ada), so CEM with 300 candidates is out; use few-candidate sampling or skip planning and lead with imagination + uncertainty.
- Disk: only the `WEAVER/` checkpoint (8.3 GB) is needed, not the 24.8 GB repo.

## 8. Risks

- **Small targets at 64 px** -> 128 px fallback (4x compute) or bigger objects.
- **RoboCasa render speed** (heavy scenes) -> fewer, shorter episodes; fewer kitchens.
- **Carried b recipe not converging in time** -> fallback in section 4.
- **Planning reward head** learned from privileged "target close" labels: allowed (as OGBar `success`), but used identically for every model.

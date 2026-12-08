# Back to DINO: October's `v3_400_gaussian` SMT recipe on leak-free v4, with what the SD3 line taught us

*Plan, 2026-11-30. Nothing launched. Based on the brief from the other session (rerun gaussian on v4), adapted.*
Related: [OGBAR_SMT.md](OGBAR_SMT.md) (the DINO SMT), [OGBAR_B_OBJECTIVE.md](OGBAR_B_OBJECTIVE.md) (the SD3 SMT line and
carried b), [SLOW_ERROR_WRITEUP.md](SLOW_ERROR_WRITEUP.md).

## Question

Does gaussian's recipe put c on z's first principal component on v4, where slide-ins no longer leak c?
- **Recipe:** frozen DINOv2 tokens, FramePool, Gaussian Q / P, a 4-layer decoder over 200 future steps.
- **If it does,** the recipe is what gives c; DINO is worth continuing and its z goes into the carried-b pipeline.
- **If not,** v3's leak was doing the work.

## What we compare against (all training episodes, 5-fold CV ridge, PCA on standardised z)

| run | data | episodes | step 0 c_view R² | step 100 c_view R² | step 100 \|c\| R² | best single PC, step 100 |
|---|---|---|---|---|---|---|
| DINO gaussian, 25k (October) | v3, **leak** | 0–399 | 0.72 | 0.84 | 0.57 | PC1, \|r\| 0.92 |
| SD3 A4 (`..._ep400_unif0_fpd128l2k8_s0`) | v4 | 400 | 0.62–0.66 | 0.78 | 0.44 | — |
| SD3 A4-full (`ogv4k5_smt_reward_unif0_fpd128l2k8_s0`) | v4 | 4,500 | ~0.1 | **0.82** | 0.51 | PC2, \|r\| 0.83 |

So on leak-free v4, SD3 z already reaches about gaussian's step-100 R² but not its single-PC alignment, nor a usable
step 0. The DINO rerun says whether that gap is the representation or the leak.

## What the SD3 line adds to the brief

1. **Same probes as the SD3 runs, for a like-for-like table.**
   - Read-outs: linear, MLP and kNN; targets c_view, |c|, sign, yaw (visible-sanity); model steps 0 / 20 / 50 / 100.
   - Also PCA |r| of PCs 1–5, and the 2,000-episode z export for the other agent.
   - Same code path as `scripts/probe_suff_og.py` and `scripts/smt_z_pca_og.py`, with a DINO z loader.
   - The brief's `belief_midframe_ogbar.py` numbers are kept too, so October's figures stay comparable.
2. **Training episodes only** for every metric and gate ([fit-before-generalisation]). No held-out columns.
3. **The decoder-memorisation gate from A4.**
   - Watch `loss/decoder ÷ metric/decoder_copy_baseline` and `memory_gain`.
   - If the ratio is below 0.3 by 5k, the decoder is memorising. Stop, and rerun with A4's fix: a smaller decoder
     (2 layers, head width 128, z → 8 memory tokens), the one change that made SD3 z hold c.
4. **The arms differ in one thing each:**
   - R: exact gaussian, the brief's replication;
   - A: R + A4's small decoder.
   - A runs only if R fails the gate or misses the pass line.
5. **Downstream, only if z holds c:** the same min-I bottleneck → DMT → carried b → SD3 flow WM pipeline.
   - This is the pipeline that gave the SD3 A4 route 8.8° mean tilt error on seen episodes.
   - Comparing DINO-z-carried-b against it on the same recall eval is the real "is DINO worth it" test.
6. **Not carried over: the slow-feature error.**
   - It is specific to SD3 latents (a 1,024 × k linear map).
   - [13] in the write-up found the slow projection unhelpful on frozen DINO.
   - It changes the WM loss, not the memory objective. Out of scope here.

## Data and the disk problem

| need | size | note |
|---|---|---|
| 224 px side-view store, v4 episodes 0–399 | ~5.5 GB | replay `qpos` (v4 stores it: 21-d per frame), so these are exactly the episodes behind the SD3 runs |
| DINOv2 cache, every raw frame (gaussian trained on all 5 frame offsets) | **~78 GB** | 400 × 1,000 frames × 256 patches × 384, fp16 |
| free disk now | **8 GB** | shared machine, 1.8 TB disk at 100 % |

**Ways to make it fit:**
- **(a) Free space, then follow the brief exactly.** Our own large items:
  - 22 GB of SD3-SMT intermediate checkpoints (`logdir/smt_sd3/*/step_*.pt`; their probe numbers are recorded);
  - 15 GB, the two drawercube `a4k20` runs (7.5 GB each);
  - 24 GB `~/.cache` (Hugging Face models, including Qwen);
  - 7 GB `ogbar_v4_train_512px` mp4s.
- **(b) Render and encode in one pass, with no 224 px store.** Cache offset 0 only (stride 5), about 15.6 GB.
  - It needs a small loader change: `ogbar_smt_data.py` reads a stride cache. Model code is untouched.
  - It deviates from gaussian: one frame offset instead of 5, i.e. 5× less augmentation. The SD3 A4 runs used one
    offset.
- **(c) Pool DINO patches 2 × 2 (64 tokens), all 5 offsets,** about 20 GB. It changes FramePool's input; not
  recommended for a replication.

## Cost

- 224 store render: about 1–2 h CPU / EGL.
- Cache: about 8 min.
- Training: 25k steps at 2–3.3 s/step, about **14–23 h on the 4090** (22.3 GB at batch 128). The 3060 Ti can't hold it.
- Probes: about 10 min per checkpoint.

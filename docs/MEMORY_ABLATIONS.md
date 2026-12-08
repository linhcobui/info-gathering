# Memory mechanisms for latent world models: ablation plan

**Status (2026-11-07): plan only. Nothing is built or launched.** Superseded for the drawercube work by
[ABLATIONS.md](ABLATIONS.md) (2026-11-12). Reference codebase:
[chandar-lab/semantic-wm](https://github.com/chandar-lab/semantic-wm) (MIT), cloned outside the repo for reading.

## 1. Question

Which memory mechanism lets a world model carry a hidden variable (the ball under a cup) across many state changes?
To answer it, every arm uses the same frozen image representation, the same predictor network, the same data, the
same training budget and the same score. **Only the memory channel changes**: what the predictor can see of the
past when it generates the next frame.

DreamerV3 stays the external baseline. It has its own encoder and dynamics, so it is reported next to the table, not
inside the controlled comparison.

## 2. What is held fixed

| | Choice | Why |
|---|---|---|
| Representation | Frozen **SD3 VAE** (16 channels, 8× downsampling) first. Input resized from the 224 px render (PIL BOX), like Dreamer's 64 px. Resolution chosen by gate 0 (64 or 128 px). Latents cached once to disk. | It has a decoder, so imagined latents decode to pixels and the shared pixel scorer works unchanged. DINOv2 second, to check that the ranking of mechanisms replicates on a semantic representation (it needs a trained decoder and a compression adapter, as in semantic-wm). |
| Predictor | semantic-wm's **DiT**: blocks that alternate spatial attention (within a frame) and causal temporal attention (across frames, same patch position), conditioned through adaLN on the flow time and the action, with RoPE. Small size first (≈ DiT-S or smaller; the batch-size sweep decides). Patch 2. | Same network for every arm; only the attention mask and the memory tokens change (section 4). |
| Objective | **Flow matching**, entirely in latent space (the decoder is never in the training loss, as in DINO-WM): the network predicts the velocity that carries noise to the next frame's latent; 10–20 Euler steps at sampling. | Stochastic: the K = 16 rollouts of the shared score are 16 noise draws, so a model that is unsure can draw the ball in some rollouts and not others (needed for the inference axis). |
| Training targets | Every frame is a target given the **clean real past** (teacher forcing). Each frame appears twice in the sequence: a clean copy (context) and a noised copy (target); a noised frame t+1 attends to the clean frames the arm allows, plus itself. Small noise on the clean context, as in semantic-wm. | The eval also observes a real context and then imagines; one pass trains all T frames. |
| Data | 3-cup `data/shellgame_train.zarr` (every 0–3-swap combination) first, then the 5-cup stores. Whole episodes, padded and masked, frameskip 1, one lift bit per cup. | Benchmark rules (`.claude/skills/memory-benchmark`). 3 cups first because Dreamer solves it (0.99 exact find to 30 swaps), so the new pipeline has a known target. |
| Budget | Same steps × batch, same episodes for every arm; report parameters, frames seen, GPU hours. Screening runs 1 seed (labelled as such); the final table 3 seeds. | |
| Score | `scripts/eval_shellgame.py --v2 / --fit3 / --infer` through the `WorldModel` interface; majority of K = 16 rollouts, imagination seed 0; imagined latents decoded by the frozen VAE decoder and resized to 64 px for the detector. | The same score as Dreamer. |

## 3. Arms

W = number of recent frames the predictor always sees (local motion; default 8, longer than a 6-frame swap).
K = number of memory tokens (default 16). x_t = the frozen latent of frame t. a_t = the action at t.

| Arm | Predictor sees, when generating frame t+1 | How the memory is made | Label-free? |
|---|---|---|---|
| **A0 Window** | the last W frames | none | yes (lower bound) |
| **A1 Full context** | every past frame of the episode | attention over the whole past; trained on whole episodes (≤ 70 frames), evaluated on contexts up to 206 frames | yes |
| **A2 Text summary** | the last W frames + tokens of a running text summary | | |
| A2-VLM-text | | a frozen VLM, called once per 6-frame chunk with the previous summary and the new chunk (causal: only frames ≤ t), writes a new summary; a frozen text encoder turns it into tokens | yes (a frozen external model reads frames only) |
| A2-oracle-text | + "the ball is under cup i" | privileged labels | no (upper bound for the text channel) |
| **A3 Latent memory** | the last W frames + K memory tokens M_t | a small transformer updater, M_t = U(M_{t−1}, x_t, a_t), run once per frame | yes |
| A3-BPTT | | updater trained end to end through the flow loss, back-propagating through the whole unroll (70 steps is short enough) | yes |
| A3-SMT | | Supervised Memory Training (Kumar & Isola, `submodules/smt`): a teacher transformer over the past produces memory labels M*_t trained by the flow loss; the updater learns the one-step map (M*_{t−1}, x_t, a_t) → M*_t without unrolling. Reuses the `smt_phase1` pieces where they fit. | yes |
| (later) SATOR | | our method, as an A3 variant | |

Seen this way, A0 and A1 are one mechanism with different masks over the past (recent frames vs all frames
visible); A3 replaces old frames with a learned compressed state; A2 adds a symbolic channel.

VLM-selected keyframes are **dropped for the shell game** (user, 2026-11-07): the ball's cup depends on every swap
that touched it, so a fixed budget of kept frames must lose the answer once those swaps outnumber it. Keyframe arms
can come back for a task where a few frames do summarise the hidden state.

## 4. One network for every arm

- **Temporal mask.** Each arm is a mask over the clean past frames: A1 everything, every other arm a sliding window
  of W frames.
- **Memory tokens.** Every frame carries K extra tokens that join that frame's spatial attention, so every arm has
  the same token count and the same global pathway. In A0/A1/A2 they are learned register tokens that also take
  part in temporal attention (under the same mask as the patches). In A2-text they are the encoded summary. In A3
  they are M_t from the updater.
- **Why the register tokens matter.** Temporal attention links the same patch position across time, but the ball's
  cup moves between positions during swaps. Without a global pathway in every arm, A3's memory tokens could win for
  an architectural reason (they are global) rather than because of recurrence.

## 5. Known pitfalls on this task

- **VLMs are weak at shell games.** Gate 1 measures this before anything is built on it.
- **VLM cost.** About one call per 6-frame chunk ≈ 10 per episode: ≈ 70k calls for the 3-cup training store plus
  ≈ 20k for the evals. A local 7B VLM at 1–2 s per call is 25–50 GPU hours; an API is the other option.
- **Length extrapolation in A1.** Trained on ≤ 70 frames, evaluated on up to 206; RoPE positions beyond 70 are
  unseen. This is part of what the long-context axis measures; report it, don't hide it with a cap.
- **Exposure to own samples.** The context is real; the branches are imagined from the model's own frames. Context
  noise augmentation is the standard fix.
- **Eval cost.** 16 rollouts × 3 branches × 12 frames × 10–20 flow steps per episode, 1,831 episodes. Use a quick
  subset (e.g. 10 episodes per swap count) for learning curves, the full eval for the final numbers.
- **Training length.** Dreamer only drew the ball after 65k+ steps × batch 64. Watch learning curves before
  trusting any checkpoint (as for Dreamer).

## 6. Order of work

| Step | What | Pass condition |
|---|---|---|
| Gate 0 | Encode the 3-cup stores with the SD3 VAE at 64 and 128 px; decode; run the detector on the real branch frames. Disk: about 2 KB/frame at 64 px, 8 KB at 128 px (3-cup train ≈ 1–3 GB; all 5-cup stores ≈ 4–15 GB; 42 GB free). | Detector ≈ 100% on decoded real frames (it is 100% on the raw 64 px frames). Pick the lowest resolution that passes. |
| Gate 1 | VLM tracking test: show the VLM the eval context, ask where the ball is; 0–5 swaps, ~50 episodes each. | No pass bar; it tells us A2-VLM's ceiling. |
| Gate 2 | Batch-size sweep per the benchmark skill (peak VRAM, steps/s). | Fills the hyperparameter row. |
| 1 | A0 and A1 (no new modules). | A1 fits 0–3 swaps; A0 is at chance once the reveal leaves the window. If A1 cannot fit 0–3, fix the backbone before anything else. |
| 2 | A3-BPTT and A3-SMT. | |
| 3 | A2: oracle text first (can the DiT use the channel at all?), then VLM text. | |
| 4 | Repeat the informative arms on DINOv2; move to 5 cups (where Dreamer failed). | |

Optional store for the long-context axis: idle frames inserted between the reveal and the swaps (the gap grows,
the number of swaps stays fixed). The current eval stores grow the swap count and the context together.

## 7. Code layout (proposed)

- `src/world_model/models/latent_dit/`: `dit.py` (semantic-wm's DiT, trimmed, MIT notice kept), `flow.py`,
  `memory.py` (masks, register/memory tokens), `updater.py` (A3), `wm.py` (the `WorldModel` adapter used by
  training and the shared eval).
- `src/world_model/encoders/`: `sd3_vae.py`, later `dino.py`.
- `scripts/cache_latents.py`, `scripts/train_latent_dit.py`, `configs/latent_dit/*.yaml`.
- The semantic-wm clone stays outside the repo.

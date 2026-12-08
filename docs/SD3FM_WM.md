# SD3-VAE flow-matching world model: fixed settings

Reference run: `dcv3_sd3fm_h8f16_s0` (drawercube v3). Source of truth: `logdir/sd3fm/dcv3_sd3fm_h8f16_s0/config.json`.
Code: `scripts/train_sd3fm.py` (trainer), `src/world_model/models/sd3fm/data.py` (windows),
`submodules/adaptive_wm/IsaacLab_wm/{model,flow_matching,vae}.py` (network, loss, sampler, VAE; used unchanged).
The shell-game run `sg3_sd3fm_h8f16_s0` has the same model, flow and optimiser settings; it differs in: data
(`shellgame_train`, 7,200 episodes, 249,840 windows), actions (3-D binary lift bits, not standardised), no held-out
split (validation on training windows, prefix `fit/`), steps (19,510 = 10 epochs, 2.5 M windows seen, vs 200,000 and
25.6 M) and validation every 1,000 steps.

## Data and encoder

| Setting | Value |
|---|---|
| Observation $o_t$ | RGB $[-1,1]^{64\times64\times3}$ ($x/127.5 - 1$ from uint8) |
| Encoder | frozen SD3 VAE (`stabilityai/stable-diffusion-3-medium-diffusers`, rev `ea42f8c`), 34.3 M params, FP32 |
| Latent $x_t$ | posterior mean (deterministic), $1.5305\,(\mu_\phi(o_t) - 0.0609) \in \mathbb{R}^{8\times8\times16}$ |
| Latent normalisation | none beyond SD3's shift/scale (drawercube: overall mean −0.23, std 1.12; per-channel std 0.37–0.92) |
| Storage | float16 cache `data/cache/drawercube_v3_train_sd3_64px.zarr` |
| Frameskip | 1 (20 Hz) |
| Actions | 5-D, standardised per dimension with train-episode mean/std; $a_t$ taken at frame $t$, produces frame $t+1$ |
| Proprio | off (state input constant 0, `state_loss_weight` 0) |
| Split | train episodes 0–4,499 (4,148,485 windows), validation 4,500–4,999 |

## Window

| Setting | Value |
|---|---|
| Context $C$ (`n_history`) | 8 frames, $x_{\text{ctx}} = x_{t-7:t}$ |
| Horizon $H$ (`horizon`) | 16 frames, $x_{\text{tgt}} = x_{t+1:t+16}$ |
| Window | 24 frames, 23 actions; every start position in an episode |
| Context actions | $a_{\text{ctx}} = a_{t-8:t-1}$, first one replaced by 0 |
| Target actions | $a_{\text{tgt}} = a_{t:t+15}$ |

## Network (`model.WorldModel`)

| Setting | Value |
|---|---|
| Parameters | 5,497,665 |
| width / depth / heads | 256 / 4 blocks / 4 |
| patch_size | 2 → 4×4 = 16 patch tokens per frame (+1 state token = 17) |
| Tokens | 24 × 17 = 408 |
| Block | spatial attention (bidirectional, within frame) → temporal attention (causal, same grid position across frames) → SwiGLU MLP (hidden 4×width); pre-RMSNorm, QK-RMSNorm |
| condition | `additive`: action MLP + τ MLP (sinusoidal(1000τ)) added to every token of the frame |
| Temporal position | this run: absolute sinusoidal over frame index 0–23 added to tokens (`temporal_rope` false). **New runs from 2026-11-11: `temporal_rope` true** (1-D RoPE over frame index inside temporal attention, no additive frame embedding; `--temporal-rope` is the trainer default, `--no-temporal-rope` reproduces this run; `--resume` keeps the run's saved value) |
| Spatial position | fixed 2-D sinusoidal over the 4×4 grid (`spatial_rope` false) |
| camera_fusion / cameras | `tokens` / 1 |
| Output head | RMSNorm → linear 256 → 64 per patch → unpatchify; $\hat x$ for all 24 frames, context outputs discarded |

## Flow matching (`flow_matching.FlowConfig`)

| Setting | Value |
|---|---|
| Path | linear, $x^\tau = \tau x + (1-\tau)\varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$; τ = 1 clean, τ = 0 noise |
| prediction_type | `x` (network outputs clean latent $\hat x$) |
| loss_type | `auto` → x-loss: $\mathbb{E}\|\hat x_{\text{tgt}} - x_{\text{tgt}}\|^2$ (= v-loss weighted by $(1-\tau)^2$) |
| Loss frames | the 16 target frames only |
| diffusion_forcing | true: independent τ per target frame |
| timestep_sampling | `uniform`, $\tau_j \sim \mathcal{U}(0,1)$ (logit-normal mean 0 / std 1 unused) |
| context_clean_probability | 1.0 (context always τ = 1) |
| context_noise_std | 0.0 |
| state_loss_weight | 0.0 |

## Optimisation

| Setting | Value |
|---|---|
| Optimiser | AdamW, betas (0.9, 0.99) |
| Learning rate | 1e-4, linear warm-up 500 steps, then constant |
| Weight decay | 0.01 on matrices only (biases/norms 0) |
| Batch | 128 windows, grad_accum 1 |
| Steps | 200,000 (≈ 6.2 passes; 25.6 M windows seen) |
| Gradient clip | 1.0 |
| Precision | bf16 autocast; `torch.compile` |
| EMA | decay 0.9999 with warm-up min(0.9999, (1+s)/(10+s)); EMA weights used for validation and `final_ema.pt` |
| Seed | 0 |

## Sampling (`flow_matching.rollout`)

| Setting | Value |
|---|---|
| Solver | Euler ODE, deterministic, $v = (\hat x - x^\tau)/(1-\tau)$ |
| denoising_steps | 16 per frame, uniform grid, no timestep shift |
| Schedule | staggered: target frame $h$ starts $h$ steps later; 31 network calls per 16-frame chunk |
| Rollouts longer than 16 | autoregressive chunks of 16; next context = last 8 frames |

## Validation

| Setting | Value |
|---|---|
| Every | 4,000 steps, EMA weights |
| flow_loss | training objective at fixed noise, 1,024 held-out windows |
| rollout_mse/h | MSE per latent value, generated vs real, 64 held-out windows, h frames after context |
| copy_mse/h | same for "repeat last context frame" |
| Final (200k) | flow_loss 0.0022; rollout_mse mean 0.0064 (copy 0.067), h=1 0.0028, h=16 0.013 (copy 0.099) |

## Memory injection variants (2026-11-12)

All wrap `model.WorldModel` and load its weights unchanged; actions and noise level stay additive at the input.

| Class | Memory | Mechanism |
|---|---|---|
| `full_context.FullContextWM` | whole real past (P_ctx=h_t) | block-masked temporal attention over packed episodes |
| `event_encoder.EventLogAdaLNWM` | event log (P_txt, P_key-frames) — used by every P_txt run | bidirectional event encoder → one vector → AdaLN memory, as `MemoryAdaLNWM` below |
| `event_memory.EventMemoryWM` | event log (P_txt) | N tokens as keys/values in every block's spatial attention — built and tested, never used for a run |
| `adaln_memory.MemoryAdaLNWM` | one vector per frame, size `memory_dim` (hyperparameter) | AdaLN-Zero in every block: $c = \mathrm{MLP}(m_j)$; per block a zero-initialised linear map of $\mathrm{SiLU}(c)$ gives shift $b$, scale $g$, gate $a$ for spatial attention, temporal attention and MLP; $h = \mathrm{RMSNorm}(x)(1+g)+b$, $x \leftarrow x + (1+a)\,f(h)$. Identical to `WorldModel` at initialisation (gate $1+a$, not $a$), so it warm-starts from any trained checkpoint (`load_world_model`). +2.44 M parameters at width 256, depth 4. Tests: `tests/test_sd3fm_adaln_memory.py` |

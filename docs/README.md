# Docs

Design notes, plans and results, newest project last. Each doc gives its own status and date at the top.

## Start here

| Doc | What |
|---|---|
| [NEW_MACHINE.md](NEW_MACHINE.md) | Setup checklist for the new GPU machine (handoff, 2026-11-04) |
| [RESULTS.md](RESULTS.md) | The main result figures with captions (shell game vs DreamerV3, OGBar, DINO-WM errors) |

## Conventions

| Doc | What |
|---|---|
| [FIGURES.md](FIGURES.md) | Figure style for every graphic: the eleven colours (orange highlight, red rival/bad), Palatino (P052), captions that define every number |

## December: funding demos, policies and benchmarks

| Doc | What |
|---|---|
| [ROBOCASA_MEMORY_DEMO.md](ROBOCASA_MEMORY_DEMO.md) | 2026-12-03 plan: RoboCasa "look once, look away, go back" memory demo vs EpicWorldModel / DreamFAR; frozen SD3-VAE, deadline 12-10 |
| [MEMORY_MAZE.md](MEMORY_MAZE.md) | 2026-12-03: Memory Maze benchmark (online + offline probing leaderboards), how to beat it, generator / SD3 cache / probe scripts |
| [GCBC_DEMO.md](GCBC_DEMO.md) | 2026-12-04: GCBC agent with carried b on OGBar v5 (info-gathering + slot insertion demo), insert fine-tune, rigorous b vs no-b eval protocol |
| [GCBC_MEMORY_PLAN.md](GCBC_MEMORY_PLAN.md) | 2026-12-04 GCBC v2 (DONE, results in §5): bisection info-gathering expert, 2-frame policy, 4 memory arms (none / DMT b / IMPRINT b / true CoM), eval protocol |
| [RMBENCH_OBSERVE_METHOD.md](RMBENCH_OBSERVE_METHOD.md) | 2026-12-05 method, not launched (RMBench paused 12-07): RMBench observe_and_pickup — DINO-feature SMT memory (future-DINO + expert-action heads), KL anneal, DMT updater, flow-matching policy on the frozen carried memory |
| [RMBENCH_PAUSE.md](RMBENCH_PAUSE.md) | 2026-12-07 PAUSED: RMBench findings — 6/50 released demos fail eval replay, 224 verified demos, memory never holds the exact object (1-shelf-frame probe ≤ 0.64 type / 0.36 model); why, and where everything is |
| [ACTION_POLICY_METHOD.md](ACTION_POLICY_METHOD.md) | 2026-12-08: the method for action policies — memory pretrained by future-action prediction with every per-frame input rate-limited, KL anneal, label-free selection, GRU DMT carry, Diffusion Policy + memory (frozen carried or IMPRINT fine-tune) |
| [PRESS_BUTTON.md](PRESS_BUTTON.md) | 2026-12-07: RMBench press_button — count presses with hidden cards; carried-belief memory (PatchMLP encoder, action-only causal decoder, KL anneal, GRU DMT), probes, closed-loop eval |

## Shell game (memtest): SMT memory on the cups-and-ball task

| Doc | What |
|---|---|
| [SMT_PRELIM.md](SMT_PRELIM.md) | smt_prelim: SMT-supervised memory over frozen Dreamer embeddings |
| [SMT_ARCHITECTURE.md](SMT_ARCHITECTURE.md) | smt_prelim architecture |
| [SMT_PHASE1.md](SMT_PHASE1.md) | Phase 1 spec: vector memory, prior/posterior updaters, reward-only decoder |
| [SMT_PHASE1_RESULTS.md](SMT_PHASE1_RESULTS.md) | Phase 1 results |
| [ALIGN.md](ALIGN.md) | The alignment loss |
| [SYMBOLIC_ABLATIONS.md](SYMBOLIC_ABLATIONS.md) | Symbolic-observation ablations |
| [DELTA.md](DELTA.md), [DELTA_RESULTS.md](DELTA_RESULTS.md) | DELTA: a sparse, event-gated updater; results |
| [REVERSE.md](REVERSE.md) | REVERSE: undo the swaps, return to the start (proposal) |
| [TWIN_FINETUNE.md](TWIN_FINETUNE.md), [TWIN_FINETUNE_RESULTS.md](TWIN_FINETUNE_RESULTS.md) | Teaching the updater new situations without labels; results |
| [ONESTEP_FT.md](ONESTEP_FT.md) | Finetuning the posterior one step at a time (plan) |
| [WINDOW60.md](WINDOW60.md), [WINDOW60_RESULTS.md](WINDOW60_RESULTS.md), [WINDOW60_ALIGNPOS.md](WINDOW60_ALIGNPOS.md) | Teacher and decoder window 60; results; with alignment on the lift bit |
| [ALL3_RESULTS.md](ALL3_RESULTS.md) | ALL3: Naive vs Align-self vs Hand-crafted vs Align-privileged on every 0–3-swap order |
| [ALL3U.md](ALL3U.md) | ALL3-U: can SMT say "I don't know" when the start is never shown? |
| [SELF_SIGNATURE.md](SELF_SIGNATURE.md) | Belief alignment from the model's own predictions (paused) |
| [SHELLGAME_DATA.md](SHELLGAME_DATA.md) | Train (all 0–3-swap combinations) and eval (0–30 swaps) stores for the WM memory benchmark (spec) |
| [SHELLGAME_DREAMER.md](SHELLGAME_DREAMER.md) | DreamerV3 baseline on the 3-cup shell game: 0.99 exact find to 30 swaps at 170k; late emergence, checkpoint swings; stopped 2026-11-06 (moving to 5 cups) |
| [SHELLGAME5_DATA.md](SHELLGAME5_DATA.md) | 5-cup shell game: training stores with exactly k = 3, 6, 9, 12 swaps (5,000 each) and the 5-branch eval (1,911 episodes, 0–30 swaps); design, checks, scoring |
| [ABLATIONS.md](ABLATIONS.md) | Memory ablations for the SD3 flow WM on drawercube v3red: P_ctx / P_ctx=h_t / P_txt / P_key-frames / P_states, fixed memory via AdaLN, bidirectional encoder, recall eval (draft) |
| [MEMORY_ABLATIONS.md](MEMORY_ABLATIONS.md) | Memory mechanisms on a frozen latent (SD3 VAE) with one flow-matching DiT: window, full context, VLM text summary, latent memory (BPTT, SMT) (plan) |
| [SD3FM_WM.md](SD3FM_WM.md) | SD3-VAE flow-matching world model: every fixed setting (data, window, network, flow matching, optimiser, sampler, validation) |
| [EVENT_MEMORY.md](EVENT_MEMORY.md) | $P_\text{txt}$: VLM-discovered event log as WM memory (UniMem-inspired), generality rules, Qwen gates G1–G3, EventMemoryWM interface, student writer, metrics |
| [TRIPLETLOSS_TESTS.md](TRIPLETLOSS_TESTS.md) | Tests for the SMT memory: predictor $g$ of when P_z→future+reward beats P_ctx (catches every shell-game lift; a test = a run of g's flags + 16 frames), VLM check + VLM-judged pairs → confidence-margin triplet loss (proposal) |
| [CARRIED_B.md](CARRIED_B.md) | Carried 8-d bottleneck memory $b$ (only where the ball is now): KL bottleneck on $z$ through the frozen SMT decoder → updater that carries $b$ alone → WM conditioned on $b$; eval v2 unseen 0.40 → 0.86 |
| [PAPER_CARRIED_B.md](PAPER_CARRIED_B.md) | Paper-style write-up of the full carried-b method: SMT → bottleneck → min I(h; b) ramp → DMT → world model; shell game 0–10 swaps 1.00, real lifts, uncertainty, controls, negative results |
| [UPDATE_PENALTY.md](UPDATE_PENALTY.md) | Proposal: memory update as an added vector $z_{t+1}=z_t+\Delta_t$, unsquared cost $\lambda\|\Delta_t\|$ on the teacher's path, $\lambda$ raised in stages at constant LR until reconstruction (obs / reward / reveal reward) breaks |
| [RATE_ANNEALING.md](RATE_ANNEALING.md) | Plan: one minimal deterministic 512-d $z$; rate $\hat I_\sigma$ at resolution $\sigma$ (= uniformity with the opposite sign), classical fixed-$\lambda$ bottleneck baseline (should collapse) vs annealing from a sufficient $z$ with a frozen decoder + adapter; metallurgy phase diagram of which factors survive |
| [RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md) | Rate annealing as run: label-free calibration (σ₀ = 0.5, λ₀ per estimator), every run, pre-registered λ\* rule, primary outcome and predictions (written before results); live status in RATE_ANNEALING_STATUS.md |
| [RATE_ANNEALING_RESULTS.md](RATE_ANNEALING_RESULTS.md) | Rate annealing results (2026-12-01 → 03): compression, generalisation of the teacher's memory, carrying the compressed memory, posterior DMT on frozen encoders |
| [RATE_ANNEALING_STATUS.md](RATE_ANNEALING_STATUS.md) | Live queue status, auto-generated by `scripts/rate_status.py` (do not edit) |
| [RATE_ESTIMATOR_CHECKS.md](RATE_ESTIMATOR_CHECKS.md) | Tests of the batch estimators of $I(h;z)$ in `smt_sd3/rate.py` on synthetic data with known information (done 2026-12-02) |
| [RATE_ANNEALING_REFS.md](RATE_ANNEALING_REFS.md), [rate_annealing.bib](rate_annealing.bib) | Reference check for the rate-annealing docs, with BibTeX |
| [paper_carried_b.tex](paper_carried_b.tex) | LaTeX paper draft: *Carrying a Minimal Belief: World-Model Memory That Generalises to Unseen and Longer Event Sequences* |
| [method_carried_b_minI_batch.tex](method_carried_b_minI_batch.tex) | LaTeX method note: carried minimal-information memory with the batch-mixture estimator of $I(B;H)$ |
| [minimality_of_expression.tex](minimality_of_expression.tex) | LaTeX note: *Minimality of Expression* |
| [RATE_ANNEALING_GAUSSIAN.md](RATE_ANNEALING_GAUSSIAN.md) | Gaussian sibling: $z\sim\mathcal N(\mu,\sigma^2)$ with learned per-dimension σ; classical VIB baseline (should posterior-collapse) vs annealing with the leave-one-out MI estimate; active dimensions as the order parameter |
| [KL_ANNEAL_METHOD.md](KL_ANNEAL_METHOD.md) | The method that worked: anneal a KL penalty on the Gaussian memory from a trained SMT, save every stage, carry the chosen stage's 512-d belief centre with a small DMT updater (eval v2 unseen 1.00 vs 0.39); commands, settings, the open stage-choice rule |
| [OGBAR_B_OBJECTIVE.md](OGBAR_B_OBJECTIVE.md) | One-day objective (2026-11-22): make carried b work on OGBar; gates, experiment queue, running log |
| [SLOW_ERROR.md](SLOW_ERROR.md) | Slow-feature error (from the LCoWM paper): an error on SD3 latents that tracks hidden-state (tilt) error instead of MSE; linear SFA, deep / action-aware SFA, bench against the tilt reader (plan) |
| [SLOW_ERROR_WRITEUP.md](SLOW_ERROR_WRITEUP.md) | Review write-up of the slow-feature error: methods with equations, 342 label-free variants on a dev/test split of 1,138 held-out lifts, findings, references |
| [EVENT_MEMORY_QWEN.md](EVENT_MEMORY_QWEN.md) | G1 Qwen3.5-9B inputs: vLLM settings, how video is fed (8 fps, 512 px, 4 s causal clips, timestamps), verbatim prompts, thinking budgets, answer handling |

## Cube-drawer scene

| Doc | What |
|---|---|
| [DRAWERCUBE_DATA.md](DRAWERCUBE_DATA.md) | Cubes go into drawers that slide under covers; scripted play at 64 px. v1 two-drawer and v3 multicolour stores DELETED (11-21 / 11-22); only the all-red one-drawer v3red store remains |

## OGBar: a bar with a hidden centre of mass

| Doc | What |
|---|---|
| [OGBAR.md](OGBAR.md) | The environment, the play policy, the datasets |
| [OGBAR_SMT.md](OGBAR_SMT.md) | A stochastic SMT world model on frozen DINO tokens |
| [OGBAR_DINO_V4.md](OGBAR_DINO_V4.md) | Back to DINO: October's `v3_400_gaussian` SMT recipe on leak-free v4, with what the SD3 line taught us (plan 2026-11-30, not launched) |
| [OGBAR_TENET.md](OGBAR_TENET.md) | The next OGBar world model, from "On Latent Beliefs" (plan) |

## Error-spike segmentation around the frozen DINO-WM (`src/seg/`)

| Doc | What |
|---|---|
| [recon.md](recon.md) | Where the DINO-WM, its embeddings and the data live; how to call it |
| [assumptions.md](assumptions.md) | Every assumption and decision in the pipeline |
| [surprise_detectors.md](surprise_detectors.md) | What was tried and found: one-step vs open-loop errors, the detector search, the privileged-data audit |

# Rate annealing: results (2026-12-01 → 03)

Plan: [RATE_ANNEALING.md](RATE_ANNEALING.md) (deterministic), [RATE_ANNEALING_GAUSSIAN.md](RATE_ANNEALING_GAUSSIAN.md)
(Gaussian). What ran, constants, pre-registered rules and every later change: [RATE_ANNEALING_PROTOCOL.md](RATE_ANNEALING_PROTOCOL.md).
Estimator checks: [RATE_ESTIMATOR_CHECKS.md](RATE_ESTIMATOR_CHECKS.md). References: [RATE_ANNEALING_REFS.md](RATE_ANNEALING_REFS.md).

**Question.** Can one memory $z$ of the shell-game SMT be made *minimal* (only what predicts the future) by
penalising its information I(history; z) — and does the minimal memory generalise to unseen swap orders, as the
8-d $b$ did ([CARRIED_B.md](CARRIED_B.md))?

**Shared definitions.**
- D = future-head latent MSE (per standardised SD3 number) + reward BCE; reveal BCE = reward BCE on frames right
  after a lift starts (only memory can answer). All on the same 2,048 shuffled anchors of monitor episodes 6700–7199.
- Rate = leave-one-out Monte Carlo estimate of I(history; z) in nats, per batch of 128. **Readable as nats only
  below ~2.4**; above, it only overstates (an ordering).
- Eval v2 score = exact find (all 3 cups right) of a reward MLP trained on the frozen memory (episodes 0–6199), mean of
  3 MLP seeds. Seen = 0–3 swaps + 4-swap orders in training (109 episodes); unseen = the rest, 4–8 swaps (314).
  Read-outs: *noisy* = samples μ + σε (what the decoder reads); *μ* = noise-free centre; *carried* = a posterior
  chained from frame 0.
- No state label is used in training, calibration, schedules or checkpoint choice; labels only score.

## 1. Compression (training-side)

Figures: [rd_compare_2panel.png](../figures/rate_annealing/rd_compare_2panel.png) (constant vs annealed weight, same
axes), [phase_annotated.png](../figures/rate_annealing/phase_annotated.png) (scored checkpoints marked),
[heating_gauss.png](../figures/rate_annealing/live/heating_gauss.png).

1. **Classical bottleneck (constant weight, from scratch) collapses at every weight** (3 weights × 2 estimators):
   rate → 0, memory gain → 0, reveal BCE at the memoryless level. With weight 0 the memory survives but only at
   ~3 nats and worse D.
2. **Annealing from the sufficient R0 compresses cleanly**: D flat from the start down to ~2 nats, then a cliff.
   Seeds 0–2 agree (plateau ~2.1–2.3 nats).
3. **Phase behaviour**: holding at the knee is stable; one stage hotter keeps melting (hold at stage 15: 1.7 → 1.1
   nats, D worse); the melt is abrupt (slower √2 ramps also jump straight to 0) and fully reversible on cooling.
4. **KL upper bound** follows the same curve at high rate but sits above it near the knee and leaves it earlier.
5. **Agent in the loop** (metallurgist): reached 1.9 nats vs 2.1 for the fixed schedule at the same D, same budget.
6. **Deterministic memory: the rate is cheated** — codes shrink below the fixed resolution (spread 1 → 2e-4) while
   the decoder still reads them; and the posterior's live-target loss shrinks codes even at λ = 0.

## 2. Generalisation of the teacher's memory (eval v2)

Figures: [generalisation_seen_unseen.png](../figures/rate_annealing/generalisation_seen_unseen.png),
[generalisation_by_swaps.png](../figures/rate_annealing/generalisation_by_swaps.png).

| Anneal (stage 14, ~2 nats) vs λ = 0 control, noisy read-out | seen | unseen 4–8 | p (paired, 3 MLP seeds) |
|---|---|---|---|
| seed 0 | 1.00 vs 1.00 | 0.34 vs 0.29 | 0.11 / 0.13 / 0.11 |
| seed 1 | 1.00 vs 1.00 | 0.37 vs 0.28 | 0.001 / 0.006 / 0.003 |
| seed 2 | 1.00 vs 1.00 | 0.32 vs 0.32 | 0.67 / 0.79 / 0.50 |

Seen orders are solved by every working memory; on unseen orders everything sits at 0.2–0.4. Compressing the
teacher's memory alone gives at most a small, unreliable gain (+0.05 on average, significant on 1 of 3 seeds).
Reading μ instead of the noisy channel overstates what a compressed memory holds (a 0.04-nat memory still scores 1.00
seen on μ, 0.01 on the noisy read-out).

## 3. Carrying the compressed memory

- The run's own posterior (trained alongside, plain MSE to the teacher) carries **nothing** after annealing (0.00 even
  seen), while the controls' posteriors carry fine (seen 1.00).
- A separate 8-d updater trained by DMT on the top-8 noise-normalised components of the KL-anneal stage-13 memory
  (0.6 nats) carries the ball almost perfectly: eval v2 (15-NN read-out fitted on the target) 0–4 seen 1.00, 4 unseen
  0.98, 5–10 0.97; real lifts 1.00 / 1.00. (The 8-d $b$ scores only 0.66 / 0.64 / 0.70 under this 15-NN read-out, but that is the
  read-out's fault: with the reward MLP on its carried code (`reward_mlp_probe.py --eval-from-cache`, 2026-12-04) $b$
  scores ball-cup accuracy 0.99 seen / 1.00 unseen 4–8, exact find 0.98 / 0.99. So $b$ and the carried KL-13 memory
  are equally good on the same test; see the table below.)
- **Control (same recipe, same read-out) on the λ = 0 memory at the same step** (`bpost_ctl14_s0`): 0–4 seen 0.95,
  4 unseen 0.67, 5–10 0.37; real lifts 0.96 / 0.79. So with the identical updater and DMT, the compressed memory is
  carried to unseen orders and long swap sequences (0.97 at 5–10) and the uncompressed one is not (0.37): **the
  compression is what makes it carryable** — the CARRIED_B story, now on the single memory's own information.
  (One training seed; KL stage 13 was chosen after looking; R0 / MC-stage-14 controls were stopped by the user's
  change of plan.)
- **Same recipe, raw 512-d target (user, 2026-12-04):** the target is the teacher's deterministic belief centre μ
  itself: 512-d, no σ, no principal components, no z-scoring (`rate_bstar_from_ckpt.py --raw`; runs
  `bpost_{gkl13,ctl14}_mu512_s0`, updater `--d 512`, 6k steps, ~5 min each). Updater and DMT unchanged
  (b_t = b_{t−1} + MLP(b_{t−1}, 3 newest frames, action), unrolled on its own outputs, squared error to μ).

  | Carried 512-d code from | 15-NN: 0–4 seen | 4 unseen | 5–10 | real lifts seen / unseen | reward MLP, argmax: 0–3 / 4 unseen / 5–8 |
  |---|---|---|---|---|---|
  | KL stage 13 | **1.00** | **1.00** | **1.00** | **1.00 / 1.00** | **1.00 / 1.00 / 1.00** (exact find also 1.00) |
  | λ = 0 control, stage 14 | 0.96 | 0.41 | 0.33 | 0.98 / 0.67 | 1.00 / 0.60 / 0.34 |

  15-NN = classifier fitted on the target μ of static monitor frames; reward MLP = `reward_mlp_probe.py
  --eval-from-cache` (MLP seed 0) on the carried code. Monitor-episode squared error carried vs target on static frames: 0.085
  for KL-13 (target variance summed over dims 1.67), 1.59 for the control. KL-13's signal is 97 % in 8 principal
  directions (59 % in one), the control's 61 %.
  **Ablation of the updater on KL stage 13** (runs `bpost_gkl13_mu512_{f1,fresh,f1fresh}_s0`; `--frames 1` = sees only
  x_t, `--update fresh` = b_t = MLP(b_{t−1}, frames, action), no residual), 15-NN read-out:

  | Updater | 0–4 seen | 4 unseen | 5–10 | real lifts | static-frame sq. error to μ |
  |---|---|---|---|---|---|
  | 3 frames, residual | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 0.085 |
  | 1 frame, residual | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 0.093 |
  | 3 frames, fresh | 1.00 | 1.00 | 0.98 | 1.00 / 1.00 | 0.179 |
  | 1 frame, fresh | 1.00 | 1.00 | 0.97 | 1.00 / 1.00 | 0.149 |

  Neither seeing motion nor the residual form is needed (the residual only fits a little tighter). So the failure of
  the model's own posterior (§4) is not the update equation or σ. What remains: its architecture (frame enters by one
  linear layer, 8-layer transformer, output renormalised onto a sphere then scaled by the gain) or its training
  (Gaussian KL loss, constant lr 3e-4 for 3k steps vs one-cycle 1e-3 for 6k; the updater's error only dropped sharply
  after ~1,750 steps).
  Bug found on the way: `reward_mlp_probe.py` scored eval v2 with the teacher of the linked `final.pt`, not the
  carried code (MLP trained on one, tested on the other); fixed by `--eval-from-cache`. No earlier reported number used it.
- **Earlier:** a new posterior with the model's own architecture, trained from scratch by DMT (own rollouts, Gaussian
  KL to the teacher's belief) on the frozen encoders of KL stage 13, the λ = 0 control and the Monte Carlo stage 14 —
  then eval v2 on the carried 512-d belief. Results go in §4.

## 4. Posterior DMT on frozen encoders

Script [rate_posterior_dmt.py](../scripts/rate_posterior_dmt.py). Teacher, memory heads and gain frozen from the
checkpoint; the posterior (the model's own architecture: `post_in`, 8-layer `post_trunk`, `post_logvar_head`,
`post_lv_in`) re-initialised and trained by DMT: start from the teacher's frame-0 belief, feed it its own outputs, loss
against the teacher's belief at every frame, gradients through the whole episode. 3,000 steps × 64 episodes
(eps 0–6699); frames + actions only. Read-out: reward MLP on the carried 512-d belief centre (*carried*), eval v2,
3 MLP seeds.

**Try 1: loss = per-dimension Gaussian KL(teacher ‖ carried), mean over the 512 dimensions.**

| Frozen memory | train-side KL / dim (monitor eps) | carried: 0–3 | 4 seen | unseen 4–8 |
|---|---|---|---|---|
| λ = 0 control, stage 14 | 0.077 | 0.83 | 0.67 | 0.26 |
| MC anneal, stage 14 (~2 nats) | 0.014 | 0.00 | 0.00 | 0.00 |
| KL anneal, stage 13 (0.6 nats) | 0.0016 | 0.04 | 0.00 | 0.00 |

(Identical across the 3 MLP seeds to ±0.03.) The compressed memories are not carried at all. Diagnosis (per-dimension
channel information ½ log(1 + Var μ / mean σ²) on the monitor episodes): the KL-13 memory spreads its 0.87 nats over
all 512 dimensions, ≤ 0.01 nats each, so its signal is a tiny fraction of each dimension's variance. The carried
belief's KL to the teacher, 0.84 nats per frame, is as large as the whole signal (correlation of carried and teacher
centre per top dimension ≈ 0.4). Averaged per dimension this looks like a perfect fit (0.0016), and the optimiser stops
there. The 8-d updater of §3 worked because its targets were the top principal directions of μ/σ, z-scored, which
put the signal at unit scale.

**Try 2: the same + a signal-whitened MSE** on the top-16 principal directions of the teacher's μ/σ over
training frames (z-scored; label-free), the scale the 8-d updater was trained at. Same three memories, runs
`*_postdmtw_s0`. Train-side whitened error at the end (monitor eps; 1 = no better than the mean): KL-13 0.46, MC-14
0.47, control 0.06.

| Frozen memory, carried centre | 0–3 | 4 unseen | 5 | 6 | 7 | 8 | unseen 4–8 | carried + noise, 0–3 / unseen |
|---|---|---|---|---|---|---|---|---|
| λ = 0 control, stage 14 | 0.92 | 0.59 | 0.38 | 0.26 | 0.38 | 0.36 | 0.39 | 0.84 / 0.38 |
| KL anneal, stage 13 (0.6 nats) | 0.84 | 0.64 | 0.54 | 0.42 | 0.36 | 0.36 | **0.45** | 0.04 / 0.00 |
| MC anneal, stage 14 (~2 nats) | 0.44 | 0.16 | 0.11 | 0.04 | 0.06 | 0.03 | 0.08 | 0.18 / 0.03 |

Mean of 3 MLP seeds. KL-13 vs control on unseen 4–8, paired by episode (McNemar): p = 0.044 / 0.23 / 0.040 for MLP
seeds 0 / 1 / 2. The gain is at 4–6 swaps (5 swaps: 0.54 vs 0.38); at 7–8 both are ~0.36.

Reading:
- With the model's own posterior, the compressed KL-13 memory carries to unseen orders somewhat better than the
  uncompressed one (0.45 vs 0.39). It is a small effect, borderline significant, one training seed, and the stage was
  picked after looking. It is far below the separate 8-d updater on the same memory (0.97 at 5–10, §3).
- The carried KL-13 belief only works read noise-free: adding the belief's own noise wipes it out (0.04 seen). This is
  the carrying's fault, not the memory's: the teacher's own KL-13 belief read with noise scores 0.98 seen (§2), but the
  carried centre is off by about half the signal (whitened error 0.46), and noise on top of that leaves nothing.
- The MC stage-14 memory (~2 nats) does not carry even on seen orders (0.44).
- The posterior is the bottleneck. A full 512-d posterior fails to track a 0.6-nat signal spread thinly over 512
  dimensions, whereas the 8-d updater, which only sees the signal directions, tracks it almost perfectly. Next step if
  wanted: carry only the top-k signal coordinates in the model's own posterior (= §3), Training the 512-d one longer is unlikely to
  help KL-13: its whitened error was flat at ~0.46 from 2k steps (MC-14's was still falling, 0.94 → 0.47 over 2k–3k).

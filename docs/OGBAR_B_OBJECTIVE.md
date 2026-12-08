# Objective: make carried b work on OGBar (2026-11-22 → 23)

User, 2026-11-22: "make b work on OGBar and report back with findings in one day. We are close!" Autonomous mode:
queue, read results, pick the next experiment, repeat. This file is the running log.

## Goal

A world model reading the carried memory b (the CARRIED_B.md recipe: SMT z → KL bottleneck b\* → min I(h; b) →
DMT carried b → SD3-FM WM with AdaLN) beats P_ctx on the OGBar recall eval (`scripts/ogbar_recall_eval.py`, held-out
episodes 4,500–4,999, mean |tilt error| in degrees over a probe's last 10 hold frames):

| | later probes (660) | first probes (478) | control, tilt in view |
|---|---|---|---|
| P_ctx `ogv4_sd3fm_h8f16_s0` | 24.8 | 26.2 | 1.2 |
| P_key-frames (best so far) | 15.4 | 22.1 | 1.2 |
| carried min-I b, v4 SMT (2026-11-21) | 24.8 | 24.9 | 1.1 |

**Success:** later probes clearly below 24.8 (target: below P_key-frames' 15.4), first probes ≈ P_ctx (no evidence
yet, so no gain expected).

**Gates along the way** (privileged labels for evaluation only):
1. SMT z memorises: on its training episodes the decoder uses z (memory gain > 0, clearly above ~1e-5) and c is
   readable from z (per-episode ridge R², `scripts/probe_com_episode_og.py`).
2. b\* keeps c_view / |c| on training episodes; the min-I ramp leaves it in.
3. Carried b reads c_view on held-out episodes after ≥ 1 probe (R² > 0), ≈ 0 before any probe.
4. WM recall eval as above.

## Constraints

- Nothing privileged in the method. Privileged labels only for probes / evals, and for clearly marked diagnostics
  (e.g. the leak run B) that are never part of the method.
- User's names: P_ctx, P_z→future, DMT (never "BPTT"), carried b.
- Compare runs at equal optimiser steps and batch.
- Don't touch other users' / sessions' GPU jobs.

## Standard evaluation: first / level / tilted (user, 2026-12-04)

Every OGBar world model is reported with this 3-column table, held-out episodes (4500-4999) first, seen (0-499) second:

| Column | Probes | What it measures |
|---|---|---|
| **first** | each episode's first probe (no tilt of this bar seen yet) | what the model knows WITHOUT evidence. On seen episodes a good score here = it recognises the training episode (memorisation), not inference |
| **level** | later probes with >= 1 earlier LEVEL lift (true hold tilt < 5 deg) | use of the most precise evidence (the CoM is within ~4.5 cm of that grip point) |
| **tilted** | later probes whose earlier lifts were ALL tilted | use of evidence of the side (less of the position) |

Per column: **err** = mean |imagined - true| bar tilt (deg) in the hold, tilt reader on the imagined frames, averaged per
episode then over episodes; **sign** = share of the 4 imagined draws per probe that tilt the right way, same averaging;
**n** = probes / episodes; **gain** = paired drop in err from the same episode's first probe (deg, + = better after
evidence). Inference = held-out gain beyond P_ctx's. Level column is small (85 probes / 54 episodes held-out): +-2-3 deg is noise.

```bash
# needs recall_<run>.csv (later probes) and recall_<run>_first.csv (scripts/ogbar_recall_eval.py --probes first),
# held-out in figures/ogbar_recall_v5/, seen in .../seen (+ seen_b for later probes); v4 runs: OGBAR_VER=v4, figures/ogbar_recall
OGBAR_VER=v5 pixi run python scripts/ogbar_probe_split.py <run> [<run> ...] --split held-out   # and --split seen
```
-> `<dir>/probe_split_<split>.csv`. First-probe CSVs for new runs: `scripts/ogbar_first_probe_check.sh` pattern
(`--probes first --first 0 --last 499 --out <dir>/seen` and `--probes first` for held-out).

Results 2026-12-04 (held-out; err / sign / gain):

| WM | first | level | tilted |
|---|---|---|---|
| P_ctx v5 `ogv5_sd3fm_h8f16_s0` | 26.8° / 71% | 23.4° / 74% / -0.7° | 25.3° / 74% / +2.3° |
| carried b v5 `ogv5_sd3fm_pa4rrinfomix_s0` | 23.4° / 76% | **13.1° / 90% / +9.2°** | 17.6° / 83% / +6.6° |
| CLUB carried b v5 `ogv5_sd3fm_pclub1_s0` | 23.3° / 75% | 14.7° / 89% / +5.3° | 16.8° / 83% / +7.3° |
| tilt-fine-tuned teacher + x_ctx CLUB carried b v5 `ogv5_sd3fm_ptiltfut_xclub_s0` | 22.7° / 75% | **11.5° / 94% / +10.7°** | 17.3° / 84% / +6.2° |
| P_ctx v4 `ogv4_sd3fm_h8f16_s0` | 26.2° / 69% | 21.8° / 77% / -2.5° | 25.4° / 72% / +1.9° |
| carried b v4 `ogv4_sd3fm_pa4rrinfomix_s0` | 24.2° / 74% | 11.9° / 86% / +9.8° | 17.3° / 83% / +8.2° |
| true CoM v4 (privileged ceiling) `ogv4_sd3fm_oracle_cview_lift_s0` | 8.9° / 95% | 9.6° / 93% | 9.2° / 94% |

Seen (0-499): carried b v5 first 12.7° / 88% (vs P_ctx 24.8°): about two-thirds of its seen gain exists before any
evidence = episode recognition. Seen numbers are not evidence of inference.
Tilt-fine-tuned run (`ogv5_sd3fm_ptiltfut_xclub_s0`, teacher `ogv5k5_smt_tiltfut8_ft_s0` decoding tilt 8 steps ahead, b
from `og5_tiltfut8_b8_xtctx2_club1_mix` with CLUB on frames t, t-1) seen: first 8.3° / 94%, level 5.5°, tilted 8.1°:
almost all of its seen accuracy is there before evidence (gain +0.5°), i.e. even more episode recognition.

## Why stage 1 is the blocker (2026-11-22)

- v4 SMT z holds no c, even on training episodes; memory gain ≈ 0 (`scripts/smt_memory_gain_og.py`).
- 400-episode control (`ogv4k5_smt_reward_ep400_s0`, paused at 10k): decoder error train 0.016 vs held-out 0.071,
  tilt-change frames 0.021 vs 0.102 → the decoder memorises training episodes through its own frame inputs, so z gets
  no gradient. c R² from z ≈ 0 at step 0 / mid / last.
- Oct OGBar-SMT (v3) did memorise c in z (step-0 r 0.85, R² 0.72 on training episodes). Differences: CoM leaked into
  v3 slide-in actions; decoder 5.6 M params reading ONE pooled 256-d token per frame (now 13.9 M reading the full
  1,024-number latent); 10 memory tokens.

## Experiment queue / decision tree

| id | run | question | status |
|---|---|---|---|
| A | `ogv4k5_smt_reward_ep400_pool2_s0`: decoder frame inputs pooled 2×2/channel | does a weaker frame route push memorisation into z? | running (4090) |
| B | `ogv4k5_smt_reward_ep400_leak_s0`: c leaked into actions (DIAGNOSTIC) | does a c channel in z make the decoder use it / memorise at step 0? | running (4090) |
| C | `ogv4k5_smt_reward_ep400_dec2_s0`: decoder depth 2 (≈ Oct size) | decoder capacity alone? | running (3060 Ti, ~20:30) |
| D1 | `ogv4k5_smt_reward_ep400_h16_s0`: decoder horizon 16 k5 steps (`--dec-horizon`) | does a short horizon make c matter? | queued after A/B (4090) |
| B2 | `ogv4k5_smt_reward_leak_s0`: c leaked into actions, all 4,500 episodes (DIAGNOSTIC) | is c worth anything to the SMT loss when it's free and the decoder can't memorise episodes? | queued after A/B (4090) |
| FT | `ogv4_sd3fm_preward_ft_posterior_s0`: SMT (4,500-episode `ogv4k5_smt_reward_unif0p1_s0`) fine-tuned with the flow WM through the posterior (user 2026-11-22); memory at raw frame r = f_post(z_{j−1}, x_j, a_{j−1}), j = r // 5; WM backbone from P_ctx 200k, 50k × 128 | does a WM that must imagine 16 unseen frames (a lift's tilt) put c into the SMT memory? | queued after D1/B2 (4090, ~18:15 → ~23:00) |
| FT-ctl | `ogv4_sd3fm_h8f16_cont50k_s0`: P_ctx continued 50k, no memory | equal-steps control for FT | queued after C (3060 Ti) |
| ORACLE | `ogv4_sd3fm_oracle_cview_ft50k_s0`: same recipe as FT, memory = true [c_view, abs c] per frame (DIAGNOSTIC, `scripts/add_oracle_com_memory_og.py`) | ceiling: how far can ANY memory of c lower the tilt error with this WM recipe? | running (4090, ~19:15) |

All on episodes 0–399, 12k × 128 (≈ 20 passes), reward = success, uniformity 0.1.

Next, by outcome:
- **A or C passes gate 1** → full carried-b pipeline on that SMT (bottleneck / min-I / DMT trained on episodes
  0–399 where b\* is meaningful; DMT is observation-driven, so it applies to every episode) → WM → recall eval.
  Also scale up: the same change on more episodes.
- **Only B passes** → z is usable but needs a bootstrap; try a legitimate one (e.g. stronger frame-input bottleneck
  plus smaller decoder, or a frozen decoder with only the teacher trained).
- **None passes** → combine (pool + small decoder), then freeze-decoder.

## Log

(appended as results arrive)

**15:30, A and B at step 7k** (snapshots; memory gain = decoder MSE with another anchor's z minus with its own, over
all future frames, 256 anchors; c probe = per-episode ridge R² from z, `scripts/probe_com_episode_og.py`):

| run | memory gain train / held-out | decoder MSE train / held-out | c R² from z, train eps, step 0 / mid / last |
|---|---|---|---|
| control (10k) | 0.000017 / 0.000003 | 0.018 / 0.072 | −0.01 / −0.01 / −0.03 |
| A pool2 | **0.00026** / 0.00017 | 0.027 / 0.102 | −0.02 / −0.02 / −0.01 |
| B leak | 0.000011 / 0.000017 | 0.020 / 0.076 | −0.02 / −0.02 / −0.02 (mid / last are after the leak) |

- **B: even when c is handed to the teacher in the actions, z doesn't keep it.** So c is worth ~nothing to the SMT
  loss as built: the decoder never needs it.
- A: pooling the decoder's frames makes z carry ~15× more, but it's scene detail, not c.
- Shell-game SMT for scale: memory gain 0.0013–0.0034 against decoder MSE 0.002–0.006 (z is ~half the loss there),
  with a ~30-frame decoder window. OGBar: ~0.05 % of the loss, with a 200-step window. → D runs: short horizon.
- Tilt-weighted 4,500-episode run (final): c R² ≈ 0 from z on training episodes too; memory gain on tilt frames
  0.0001 (train) even with those frames weighted ×10.
- B is confounded: on 400 episodes the decoder already knows each training episode's c from its frames, so a c in z
  is worth nothing there. B2 repeats the leak on all 4,500 episodes (D2, horizon 8, dropped for it).

**16:10, A and B final (12k)** — both fail gate 1:

| run | memory gain train / held-out | reward-BCE gain train | decoder MSE train / held-out | c R² from z, train eps, step 0 / mid / last |
|---|---|---|---|---|
| A pool2 | 0.00013 / 0.00007 | 0.008 | 0.020 / 0.096 | −0.01 / −0.02 / −0.01 |
| B leak (400 eps) | 0.00003 / −0.00001 | 0.010 | 0.017 / 0.072 | −0.02 / −0.02 / −0.01 |

- B: z helps the success-reward head a little on training episodes (BCE gain 0.010) but still holds no readable c,
  although c sat in the actions for 10 steps of every episode.
- D1 (horizon 16) and B2 (leak, 4,500 episodes) started on the 4090 at 16:06 (~18:15). C (decoder depth 2) on the
  3060 Ti is slow (~22:30).

**17:30, D1 and B2 at step 6–7k:**

| run | memory gain train / held-out (all frames) | memory gain on tilt frames, train / held-out | c R² from z, train eps, step 0 / mid / last |
|---|---|---|---|
| D1 horizon 16, 400 eps (7k) | **0.00029** / −0.00005 | **0.00037** / −0.00036 | −0.01 / −0.01 / −0.01 |
| B2 leak, 4,500 eps (6k) | 0.000004 / 0.000002 | −0.00003 / 0.0000005 | −0.01 / −0.01 / −0.01 |

- **B2 settles it: with c handed to the teacher in the actions, on 4,500 episodes (no memorising), the SMT still
  doesn't use or keep it.** c is worth ~nothing to the SMT objective as built (future-frame-fed decoder + success
  reward). No change to what z can learn helps while the loss doesn't need c. B2 stopped at 6k (answered); D1 left
  to finish alone.
- D1: a short horizon makes z ~20× more useful on training episodes (most on tilt frames), but it doesn't carry over
  to held-out and c still isn't readable.
- → The lever is the objective: a predictor that must IMAGINE the tilt. That's the queued SMT + flow-WM fine-tune
  (the WM never sees the 16 frames it predicts), which starts when D1 ends (~18:00).

**18:10.** D1 final (12k): memory gain train 0.00024 (tilt frames 0.00049), reward-BCE gain train **0.039** (z now
memorises success on training episodes), held-out ≈ 0; c R² from z ≈ 0 (train), c_view 0.07 at the last step
(held-out). FT started 17:55 (474 windows/s alone; ~211 while ORACLE shares the 4090) → ~22:40, then export + evals.

**2026-11-23 16:20 — results of the overnight runs** (the session ended last night, so the GPUs then sat idle until
now). Tilt recall eval: mean |error| in degrees of the imagined tilt over a probe's last 10 hold frames, held-out
episodes 4,500–4,999. All four WMs: P_ctx backbone, 250k steps in total.

| WM | memory | later probes (660) | first probes (478) | control, tilt in view (660) |
|---|---|---|---|---|
| P_ctx continued 50k (`ogv4_sd3fm_h8f16_cont50k_s0`) | none | 24.8 | 25.5 | 1.2 |
| **FT** (`ogv4_sd3fm_preward_ft_posterior_s0`) | SMT + posterior, fine-tuned with the WM | 24.7 | 25.6 | 1.2 |
| ORACLE (`ogv4_sd3fm_oracle_cview_ft50k_s0`, privileged) | true [c_view, abs c] | **11.1** | **10.3** | 1.2 |
| (P_key-frames, for reference) | VLM key frames | 15.4 | 22.1 | 1.2 |

- **FT failed:** its memory holds no c (ridge R² for c_view from the exported memory on held-out frames −0.34; at
  the recall questions −0.43; `scripts/probe_raw_memory_og.py`).
- **ORACLE shows the WM CAN use c:** 24.8° → 11.1° on later probes. So the ceiling for any CoM memory with this recipe
  is ~11°, better than P_key-frames.
- **Why FT didn't get there: c is ~2 % of the flow loss.** Validation flow loss after 50k: control 0.00239, FT
  0.00236, ORACLE 0.00235; 16-step rollout MSE 0.0149 / 0.0143 / 0.0133. The WM learns to use a GIVEN c from that, but
  the SMT must also learn to INFER c from earlier tilts, and that gradient is too weak.
- C (decoder depth 2, 400 eps) also failed gate 1: memory gain 0.0001 train, c R² ≤ 0.06.

**Next, running since 16:15:** lift-oversampled versions. `lift_onset` (`scripts/add_lift_onsets_og.py`) = lift onsets
found from the ACTIONS only (gripper closed + moving up for 3 frames; finds 417/454 probe lifts within 2 frames, 13.7
onsets per episode). 18 % of training windows hold an onset in their 16 predicted frames; `--lift-frac 0.5` draws half
of every batch from them.
- FT2 `ogv4_sd3fm_preward_ft_posterior_lift_s0` (4090, ~20:30 with evals)
- ORACLE2 `ogv4_sd3fm_oracle_cview_lift_s0` (3060 Ti, DIAGNOSTIC, ~18:45 with evals)

**2026-11-23 evening.** User: generalisation doesn't matter yet; a memory that FITS the training episodes is the goal.
- FT memory on TRAINING episodes 0–499 (`scripts/probe_raw_memory_og.py --episodes 0:500`): c_view R² −0.50 (at recall
  questions −0.56), |c| −0.41. Empty on training episodes too.
- ORACLE2 (lift-oversampled, privileged): held-out later probes 9.3°, first probes 8.9°.
- Hyperparameter audit: all SMT runs match the shell-game SMT recipe (lr 3e-4, batch 128, unif 0.1, post 1.0, reward
  BCE weight 1); FT / FT2 / ORACLE2 match the shell-game FT (lr 1e-4, post 1, unif 0.1) except the P_ctx-backbone start.
  Differences from Oct that remain: DINO pooled tokens, 10 × 256 memory, stochastic z + prior, post weight 0.1, CoM leak.
- Queued (user go): `ogv4k5_smt_reward_ep400_post0p1_s0` = the 400-episode control with Oct's posterior weight 0.1
  (`--coef-post`, new flag), 30k steps, probed on training episodes at 10k / 20k / 25k / 30k
  (`scripts/og_post01_chain.sh`, 4090 after FT2). Running: the 400-episode control resumed to 30k
  (`scripts/og_ep400_extend.sh`); training-episode recall evals (`scripts/og_train_evals.sh`).

**20:00 — tilt recall eval on TRAINING episodes 0–499** (later probes, 637 questions; mean |error| in degrees over a
probe's last 10 hold frames; `figures/ogbar_recall_train/`):

| WM | training episodes | held-out |
|---|---|---|
| P_ctx continued 50k | 23.4 | 24.8 |
| FT (SMT + posterior, fine-tuned with the WM) | 22.8 | 24.7 |
| ORACLE (true c_view) | 9.8 | 11.1 |
| ORACLE2 (true c_view, lift-oversampled) | **8.3** | **9.3** |

400-episode control at 15k (resumed): c / c_view / |c| R² from z on its training episodes ≈ 0 at step 0 / mid / last;
memory gain 0.000016.

**21:45.**
- FT2 (`ogv4_sd3fm_preward_ft_posterior_lift_s0`, FT + 50 % lift-oversampled batches) held-out tilt recall: later
  probes 24.1°, first probes 24.8°, control 1.3°. Same as no memory (24.8). Its training-episode eval is running.
- 400-episode control at 20k: c / c_view / |c| R² from z on its training episodes ≈ −0.01 at step 0 / mid / last.
- Posterior-0.1 run started 21:40 (4090).
- **New: episode-code fit test** (`scripts/og_epcode_chain.sh`, label-free). The SMT keeps failing to fit c, so this
  asks the question one level down: can the WM flow loss ALONE store the CoM in a free per-episode vector?
  Auto-decoder: one learned 16-d code per episode (`--episode-code 16`, `EpisodeCodeWM` in
  `src/world_model/models/sd3fm/adaln_memory.py`; init N(0, 0.1²), LR 3e-3, no weight decay), fed by AdaLN, trained
  jointly with the WM; ORACLE2's recipe otherwise (P_ctx init, 50 % lift batches, 50k × 128). No encoder, so it says
  nothing about unseen episodes; it is the "does it fit" test. Two runs: EC on 4,500 train episodes (4090, after the
  control's 30k probe) and EC5 on episodes 0:500 only (3060 Ti, ~9× more updates per code). Read-outs: ridge R² of
  c_view / |c| from the codes (`scripts/probe_raw_memory_og.py --episodes 0:500`), tilt recall on episodes 0–499.
  - EC ≈ ORACLE2 (8–10°): the WM loss can find c by itself. Next: teach the SMT / bottleneck to output the codes
    (code regression = a label-free target), then DMT.
  - EC ≈ P_ctx (23°): the WM's gradient towards c is too weak even with a free slot. Next: weight the flow loss on
    lift frames, or make lifts dominate batches.

**2026-11-24 morning — the episode code fits c.** Tilt recall on TRAINING episodes 0–499 (later probes, 637 questions;
mean |error| in degrees over a probe's last 10 hold frames, lower is better); code probe = ridge R² of c_view from the
memory per raw frame, training episodes 0–499, 5-fold across episodes (`scripts/probe_raw_memory_og.py`):

| WM (all: P_ctx init, 50 % lift batches, 50k × 128) | memory | recall, train eps | tilt in view | c_view R² | abs c R² |
|---|---|---|---|---|---|
| P_ctx continued 50k | none | 23.4 | 1.2 | — | — |
| FT | SMT + posterior | 22.8 | — | −0.50 | −0.41 |
| FT2 | SMT + posterior, lift batches | 20.3 | — | −0.33 | −0.44 |
| **EC** `ogv4_sd3fm_epcode16_lift_s0` | learned 16-d code per episode, 4,500 eps | **8.1** | 1.1 | **0.81** | 0.47 |
| **EC5** `ogv4_sd3fm_epcode16_ep500_lift_s0` | learned code, episodes 0:500 only | **6.0** | 0.8 | 0.76 | 0.44 |
| ORACLE2 (privileged) | true [c_view, abs c] | 8.3 | — | 1 | 1 |

- The WM flow loss, label-free, puts c into a free per-episode slot and uses it as well as the true CoM. So the WM
  side is not the blocker; every SMT objective tried fails to put c into z (posterior 0.1, 30k: c_view R² ≤ 0.08 on
  training episodes; 400-episode control 25k / 30k: ≈ 0; memory gain ≤ 0.00002).
- Running: `scripts/og_ecdmt_chain.sh` — the DMT updater (unrolled on its own b from step 0, frames + actions only)
  regresses the episode code (`com_post_updater_og.py --code-run`), its carried b is fed to the same frozen WM
  (`scripts/swap_memory_key.py`), tilt recall on training episodes 0–499 and held-out.

**2026-11-24 — what the SMT z holds** (`ogv4k5_smt_reward_unif0p1_s0`, 20k; `scripts/tsne_smt_z_og.py`,
`figures/ogbar_b/tsne_smt_z.png`):
- t-SNE of z_t at every k5 step, 5 training and 5 held-out episodes: each episode is its own smooth curve starting at
  its own z_0 (z_0 has seen frame 0 only), with no jump at the first lift; training and held-out look the same. All 10
  nearest neighbours of every point (512-d) are from the same episode and within 10 steps.
- Ridge (5-fold across episodes, 100 episodes): elapsed step t from z R² 0.72 (train) / 0.69 (held-out); variance of
  z between episodes 302 vs within 205. z = "which scene" + "how far along", the cheapest way to satisfy uniformity;
  the teacher-forced decoder ignores it (memory gain ~1e-5).
- Code check of `src/world_model/models/smt_sd3/model.py`: frame / action / target alignment, causal masks, posterior
  and uniformity are as documented; no indexing bug. The reward head's `reveal` metric uses the shell-game rule
  "action ≠ 0 = lift" and is meaningless on OGBar (metric only). Bug found and fixed in my new DMT cache path
  (`com_post_updater_og.py` string concatenation); EC's cache + evals rerun (`scripts/og_ecdmt_rest_ec.sh`).

**10:15 — carried b from the episode codes (DMT, frames + actions only, label-free).** Tilt recall (later probes,
degrees, lower is better) with the carried b fed to the frozen EC / EC5 WM in place of the code; c_view R² = ridge
from the memory per raw frame, 5-fold across episodes (`scripts/probe_raw_memory_og.py`), all / before any probe /
after ≥ 1 probe:

| memory | recall train eps 0–499 | recall held-out | c_view R² train | c_view R² held-out |
|---|---|---|---|---|
| none (P_ctx continued 50k) | 23.4 | 24.8 | — | — |
| P_key-frames (reference) | — | 15.4 | — | — |
| EC code itself (fit test) | 8.1 | — | 0.81 | — |
| **DMT b → EC WM** (`ogpost_epcode16_lift_s0`, DMT on 4,500 eps) | **10.4** | **15.5** | 0.71 / 0.59 / 0.80 | 0.51 / 0.30 / 0.62 |
| DMT b → EC5 WM (`ogpost_epcode16_ep500_lift_s0`, 500 eps) | 6.0 | 23.8 | 0.76 / 0.75 / 0.77 | −0.02 |

- EC (4,500 episodes): the first label-free carried b on OGBar that works on both sets: training 10.4° (code 8.1°),
  held-out 15.5° (= P_key-frames), and its c rises after probes on held-out episodes (R² 0.30 → 0.62), i.e. it infers c
  from what it sees.
- EC5 (500 episodes): fits the training episodes perfectly but by recognising the episode from its first frames
  (R² 0.75 already before any probe), nothing on held-out.

**10:57 — T1 launched** (`scripts/og_t1_chain.sh`, 4090): `ogv4k5_smt_reward_ep400_unif0_s0` = the 400-episode control
with uniformity 0 (was 0.1); posterior 1.0 and normalised actions as the control (user 2026-11-24), 25k steps. Step-0
probe (`scripts/probe_step0_og.py`: top-5 PCs of standardised z_0 vs c_view, 5-fold ridge, training episodes 0–399)
and per-episode probe at 5k / 10k / 15k / 20k / 25k; compare Oct `v3_400_gaussian` 0.47 (10k) / 0.72 (20k, 25k).
Other machine: `v3_400_unif0.1` resumed to 25k awaits the user's go there.

**2026-11-24 afternoon.**
- T1 (`ogv4k5_smt_reward_ep400_unif0_s0`, uniformity 0) to 25k: collapsed (spread 0.004 / 0.009 at step 0 / 100), no
  c: step-0 ridge R² ≈ 0 at 5k–20k, PC1 vs c_view r +0.08 (step 0) / +0.11 (step 100) at 25k
  (`figures/ogbar_b/belief_start_vs_mid_ogv4k5_smt_reward_ep400_unif0_s0_s25000.png`); Oct gaussian 0.67 / 0.90 at 10k.
  Uniformity alone is not the cause on v4. Decoder MSE train 0.013 vs held-out 0.074 (repeat-last-frame 0.13);
  held-out memory gain ±0.000002.
- Tilt probe on SD3 latents (`scripts/tilt_probe_sd3_og.py`, 6,000 held frames, ridge, 5-fold by episode): abs-tilt R²
  full 0.76, 4×4 pool 0.88, 2×2 pool 0.87, global mean 0.81; angle (side-on) 0.76 / 0.61 / 0.69 / 0.72. Pooling keeps
  the tilt (DINO: 0.94 all patches, 0.84 learned pool).
- **FP launched** (`scripts/og_fp_chain.sh`, 4090): T1 + decoder frame input = one FramePool token (Oct's class, 8 heads
  over the 64 SD3 cells, `--dec-frame framepool`); teacher keeps the full latent (the shared-pool arm FPS is built,
  `--teacher-pool`, not run). Step-0 / per-episode probes and memory gain on training anchors at 5k–25k.

## 2026-11-25: gaussian-sized decoders (A1 / A2 / A4 / A3), FramePool input, 400 eps, uniformity 0, 25k x 128

Future head decoupled from z: z_t (1 x 512) -> Linear -> 8 tokens at width dec_d (`--dec-d`, `--dec-mem`). Probes on
TRAINING episodes 0-399 only (scripts/probe_steps_og.py: ridge R2 of c_view from z at model step 0 / 100; memory gain =
train decoder MSE with another training episode's z minus own, % of own). Gaussian targets: step 0 0.47 (10k) / 0.72
(20k), step 100 0.82 / 0.85.

| arm | decoder | K | step 0 R2 10k / 20k / 25k | step 100 R2 10k / 20k / 25k | memory gain 25k | |c| ridge 25k |
|---|---|---|---|---|---|---|
| A1 fpd256k1 | d256 4L (5.7 M) | 1 | -0.03 / -0.03 / 0.00 | 0.24 / 0.25 / 0.25 | 4 % | -0.01 |
| A2 fpd256k8 | d256 4L (7.6 M) | 8 | 0.01 / 0.27 / 0.37 | 0.46 / 0.65 / 0.64 | 16 % | 0.08 |
| **A4 fpd128l2k8** | d128 2L (2.5 M) | 8 | **0.62** / 0.66 / 0.65 | **0.78** / 0.78 / 0.78 | **36 %** | **0.44** |
| A3 fpd256k8_128px | d256 4L, 128 px target | 8 | -0.03 / 0.09 / 0.19 | 0.41 / 0.64 / 0.70 | 12 % | -0.01 |

A4 at step 0: PC1 |r| with c_view 0.79 (gaussian-style per-episode memorisation from frame 0). K = 8 is necessary
(A1 vs A2); a smaller decoder makes z memorise (A4 vs A2); a 4x bigger target does not (A3 ~ A2). A4 plateaus from 10k.

**2026-11-30: why ORACLE2 (true c) still errs 9.3°.**

ORACLE2's errors, held-out later probes (figures/ogbar_recall/recall_ogv4_sd3fm_oracle_cview_lift_s0.csv):
- **Sign, per draw** (the scored error is the mean over the 4 draws of each draw's |error|): 5.0 % of draws have the
  wrong sign, about 38° each, which is 21 % of the error. The other draws err 7.8° (median 5.1°).
  - Earlier text said "8 % of probes"; that was probes with at least one wrong draw.
  - Best non-privileged (A4 re-ramp carried b) on seen episodes 0–499: 5.7 % wrong-sign draws (26 % of the error),
    other draws 7.1°. That is the same as ORACLE2 on training episodes (3.8 %, other draws 7.0°).
  - Both models imagine the bar about 5° less steep than it is (sign-right draws with |tilt| > 10°: −5.3° / −5.4°).
  - Examples: figures/ogbar_recall_examples/.
- **Error by grip distance from the COM, |s − c|:**

  | \|s − c\| | mean error | spread of the 4 draws |
  |---|---|---|
  | ≤ 3 cm | 6° | |
  | 3–4.5 cm | 10° | |
  | **4.5–6.5 cm** (borderline: hold or slip) | **16°** | 8° (draws disagree) |
  | 6.5–9 cm | 11° | |
  | > 9 cm | 8° | |

- The reader floor is 0.24°.

**Physics floor.** Gradient boosting predicts the true tilt (mean of the last 10 hold frames) of 1,138 held-out probes
from privileged per-probe quantities. It was trained on 5,620 probes of training episodes 0–2,499.

| inputs | mean error | median | in the 4.5–6.5 cm zone |
|---|---|---|---|
| predict 0 | 33.9° | 34.6° | 33.2° |
| grip s only | 27.6° | | |
| c only | 24.8° (= P_ctx 24.8°) | | |
| **c and s** (+ yaw, height) | **7.0°** | 3.6° | 16.0° |
| + per-episode action noise ξ | 5.9° | | 11.0° |

**Reading:**
- ORACLE2 (9.3°) is within about 2° of what perfect c and grip allow (7.0°). The rest is reading the grip point from
  64 px frames, plus sampling.
- The residual is dynamics, not direction: the hold-or-slip threshold at |s − c| ≈ 4.5–6.5 cm, and the per-episode
  action noise.
- EC5's 6.0° on its training episodes matches the c + s + ξ floor (5.9°). A per-episode code can hold ξ as well as c.

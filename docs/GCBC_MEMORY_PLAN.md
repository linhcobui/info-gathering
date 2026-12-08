# GCBC v2: info-gathering expert, 2-frame policy, memory only through b (2026-12-04, DONE: results in section 5)

Why: in v1 ([GCBC_DEMO.md](GCBC_DEMO.md)) b did not help (b @8k = no-b @8k = 25 % on 100 test bars). The policy saw 8
frames and re-gripped right after the tilted lift, so the tilt was still on screen. And a policy given the TRUE CoM did
no better (18-19 %): its first grip was uncorrelated with c (r = +0.03), because no training sample made the grip
depend on c (play data grips at random; the fine-tune dropped every t before the first lift). v2 fixes both: an expert
whose choices depend on evidence the policy can no longer see, and training on every frame of it.

Code: [scripts/gcbc_v2.py](../scripts/gcbc_v2.py) (train / rollout / check_b), chain
[scripts/gcbc_v2_chain.sh](../scripts/gcbc_v2_chain.sh), report [scripts/gcbc_v2_report.py](../scripts/gcbc_v2_report.py)
-> `outputs/gcbc/v2_report.md`.

## 1. Expert (user: "picks at the middle, then localises on it, like a sorting algo"; "if it's level just insert")

[scripts/generate_ogbar_search.py](../scripts/generate_ogbar_search.py) + unit `search` in `src/ogbar/play.py`. The bar
starts on the floor in front of the slot, side-on to the camera (x = slot +- 2 cm, y = front line + 0-2 cm, yaw 0 / pi
+- 3 deg). The expert grips the MIDDLE, lifts 10 cm, holds 2 s and reads the tilt. Level (|tilt| < 2.5 deg): it keeps
the bar in the hand and slides it straight in. Tilted: puts it down and bisects (the CoM is on the side that went
down; the interval that can hold it halves; next probe at its middle). Stops at a level probe (-> insert from the
hand), an interval < 2 cm or 5 probes (-> put down, grip at the interval middle, slide in). Only the visible tilt is
used, never the true CoM. Calibration (306 probes): tilt is graded, ~+-2 deg within 2 cm of the CoM, 20-50 deg beyond 6 cm.

Why memory is needed: where to probe next depends on ALL earlier tilts (the interval), and the bar lies flat between
probes, so a 2-frame policy cannot see them.

Store `data/ogbar_v5_search.zarr` (3,000 episodes, seed 11, 1.71 M frames, SD3 cache
`data/cache/ogbar_v5_search_sd3_64px.zarr`, 512 px mp4 for the first 100): 2,770 seat (92.3 %), median 529 steps.
Annotated example videos: [scripts/ogbar_search_video.py](../scripts/ogbar_search_video.py).

## 2. Policy

pi(a_t-5 .. a_t+19 | x_t-5, x_t, b_t, p_t): SD3 latents of frame t and t-5 only (`--hist 2`), b_t (8), proprio,
flow matching on the 25 x 5 chunk (20 executed), the v1 transformer (6 layers, 384 wide). **No goal image**: v1's goal
(the episode's own seated frame) shows the gripper at the grip point, which leaks the answer in training; the task is
always the same slot. Trained from scratch on every frame of the seated episodes, each cut before the expert's scripted
slide-out of the seated bar (1,545 episodes had one in the kept 40 frames). Last 100 seated episodes = offline validation.

## 3. Arms (identical except the memory input; 2 training seeds each)

| arm | b_t | role |
|---|---|---|
| none | 0 | floor |
| dmt | carried b of the frozen DMT updater `ogpost5_a4rr_infomix_b8_s0` | v1-style memory |
| imprint | the same updater, initialised from DMT, trained end to end with the policy through the action loss | the method |
| priv | true CoM c / 12.6 cm in dim 0 | ceiling |

IMPRINT (Wu et al., `submodules/imprint`): stage 1 pretrains the memory alone; stage 2 trains memory + policy with the
behaviour-cloning loss, gradients through the memory (no stop-gradient), low memory lr, EMA. Ours: stage 1 = DMT;
stage 2 = per step 32 whole episodes, the updater unrolled from frame 0 on the GPU (b_j = b_{j-1} + f(b_{j-1}, enc of
k5 frames j-2..j, the 25 raw actions before), backprop through every step), 8 times t per episode -> 256 samples.

Same for every arm: the same batches (numpy seed), the same policy initialisation (torch seed), 40k steps, AdamW
(policy lr 3e-4, updater lr 3e-5, wd 1e-4), 5 % warm-up + cosine, grad clip 1, EMA 0.999 (policy and updater). b is
normalised by the DMT b's statistics (fixed).

Pre-launch checks (2026-12-04): replaying recorded expert episodes in the env gives the cached SD3 latents to 0.008
(fp16) and the online b equals the training-time unrolled b to 0.002 (b scale ~1.7): rollout b == training b. Training
seeds (SeedSequence hashes) never overlap the test seeds. Re-run after training (`check_b`, logs/v2_check_b_*.log).

## 4. Evaluation (fixed before the runs)

- 200 fresh bars, env seeds 3e6 + 0..199, start poses from the expert's start distribution, identical for every run;
  policy sampling seeded per bar; 1500 steps (the longest demos are ~1,300); the FINAL EMA checkpoint (no selection).
- Primary: inserted within 1500 steps (v1's loose score: in the grooves 0.5 s). Secondary: inserted <= 1000, seated
  (strict env success) <= 1500.
- Per arm pooled over its 2 seeds; paired comparisons per bar (seed-averaged) with bootstrap CI + permutation p, and
  McNemar per seed pair; split |c| < 4.5 cm vs >= 4.5 cm.
- Controls: dmt and imprint with b frozen at t = 0 (same weights, no evidence), 200 bars each.
- Mechanism: lifts per bar, steps to insertion, |first grip - CoM|, re-grip direction after a tilted lift.

What would count as "memory works": imprint (and/or dmt) > none, b frozen < b live, and priv > none (else the data or
policy cannot use c at all). Caveat known in advance: a memoryless policy can still finish by probing at random until a
lift hangs level (that is visible), so memory may show up more in steps / lifts than in the success rate.

## 5. Results (2026-12-04 23:40, full report `outputs/gcbc/v2_report.md`)

Inserted within 1500 steps (primary), 200 fresh bars x 2 training seeds per arm, final EMA checkpoints:

| arm | pooled [95% CI] | seed 0 / seed 1 | \|c\| < 4.5 cm | \|c\| >= 4.5 cm | b frozen at t = 0 (s0 / s1) |
|---|---|---|---|---|---|
| none | 61.8 % [57, 66] | 57.0 / 66.5 | 81 % | 50 % | |
| dmt (frozen world-model updater) | **85.0 %** [81, 88] | 83.0 / 87.0 | 88 % | 83 % | 48.5 / 53.5 % |
| imprint | **84.8 %** [81, 88] | 85.0 / 84.5 | 90 % | 82 % | 2.0 / 1.0 % |
| priv (true CoM) | 90.2 % [87, 93] | 90.0 / 90.5 | 91 % | 90 % | |

Paired (per bar, seed-averaged; bootstrap CI): dmt - none +23.2 pts [+17.5, +29.2] (McNemar s0 p 1e-9, s1 p 1e-6);
imprint - none +23.0 [+16.8, +29.5]; imprint - dmt -0.2 [-4.8, +4.5]; priv - imprint +5.5 [+1.2, +9.8]. Same ordering
for inserted <= 1000 and seated <= 1500. After a tilted (> 10 deg) lift, the next grip moves towards the heavy end:
none 54 %, dmt 64 %, imprint 74 %, priv 73 % of re-grips. The gain sits on the far-CoM bars (none 50 % -> dmt 83 %).

Reading: memory learned only from world-model objectives on play data (dmt, never trained on expert data or with the
policy) closes ~80 % of the gap from no memory to the true CoM; IMPRINT fine-tuning adds nothing in success rate.
Frozen controls: freezing b at its t = 0 value hurts (dmt below none; imprint collapses, 147/200 s0 bars never lift),
so the policies use b's updates, and IMPRINT's b also carries task progress, not only the CoM. Not separated yet: how
much of dmt's gain is CoM vs progress memory (the |c| split and re-grip direction point to CoM). check_b after
training: online latents match the cache to 0.012, online b matches the training b to 0.007. The 200 test seeds do
not overlap the expert store or the play store (checked).

## 6. Sufficiency check and follow-ups (2026-12-05)

**Is b sufficient? Decision-point probe** ([scripts/gcbc_suff_probe.py](../scripts/gcbc_suff_probe.py) ->
`outputs/gcbc/suff_probe.json`). At each expert decision point (a tilted probe just put down: bar flat, gripper still at
the old probe point; 4,204 points in 2,207 expert episodes) the expert's next grip is the middle of the interval set by
ALL tilts so far (a function of the history: ideal error 0). A 2-layer MLP, 5-fold by episode, reads it from:

| memory | next grip \|err\| (cm) | after probe 1 / 2 / 3 / 4 | true CoM \|err\| (cm) |
|---|---|---|---|
| none: the 2 frames the policy sees | 4.34 | 5.9 / 2.8 / 2.3 / 2.3 | 5.15 |
| dmt b (frozen, world model only) | 2.49 | 3.0 / 2.1 / 1.8 / 1.9 | 3.14 |
| imprint b, seed 0 / seed 1 | 1.63 / 1.23 | 1.2 / 1.6 / 2.5 / 3.1 (s0) | 2.72 / 2.23 |
| P_key-frames z (policy-trained encoder), seed 0 / seed 1 | 4.06 / 3.82 | 3.4 / 4.7 / 5.0 / 5.1 (s0) | 4.70 / 4.35 |
| (predict the mean) | 6.85 | | 7.67 |

The expert's own interval middle is 2.05 cm from c. Reading: the world-model b carries most but not all of what the
decision needs (after the first tilt the answer is one sign, +-6.3 cm, and b is off by 3.0 cm on average); the
policy compensates with extra lifts (2.67 per bar vs 2.33 for priv). Caveat: the imprint updaters were trained on these
expert episodes (dmt never saw them).

**P_key-frames result (2026-12-05 05:45, `outputs/gcbc/v2_report.md`).** Inserted within 1500 steps, 200 bars x 2
seeds: **84.0 %** [80, 87] (s0 80.5, s1 87.5) vs dmt b 85.0, imprint 84.8, none 61.8, priv 90.2. keyframes - none
+22.2 pts [+15.8, +28.7]; dmt - keyframes +1.0 [-3.5, +5.5] (p 0.75). Empty-log control 57.0 / 63.0 % (= the none arm
57.0 / 66.5), so the policy uses the log. Lifts per bar 2.49; after a tilted lift the next grip goes towards / same /
wrong 181 / 54 / 15. Its z alone is a WORSE decision-point read-out than b (4.1 vs 2.5 cm) and gets worse with more
probes (it holds the first tilt, not the running interval), yet the policy (which also sees x_{t-5}, x_t) scores the
same: success at 200 bars does not separate memories whose read-out differs 1.2 -> 4.1 cm. The remaining gap to priv
(~5-6 pts) and to the expert (92 %) is shared by all memory arms.

**Follow-ups launched (user, 2026-12-05):**
- *P_key-frames baseline* (`--mem keyframes`, chain [scripts/gcbc_kf_chain.sh](../scripts/gcbc_kf_chain.sh), runs
  `v2_keyframes_s{0,1}`): the OGBar event writer (student `box_500_100k`, the one behind the OGBar P_key-frames WM,
  distilled from Qwen on v4 play; run zero-shot on the v5 store) writes the log online; memory = event-class embedding +
  FrameEnc(latent at each write frame), the ABLATIONS §3a bidirectional encoder -> 512-d z, trained from scratch with
  the policy. Events up to t-1 only. Online writer == offline lists (checked on 4 episodes, exact). Coverage on the
  expert store: 68 % of tilted lifts get an event while lifted, 56 % a key frame that shows the bar tilted > 5 deg.
  Control: empty log. Same data, steps, 200 test bars.
- *KL-annealed z* ([docs/KL_ANNEAL_METHOD.md](KL_ANNEAL_METHOD.md) on OGBar, [scripts/og_kl_anneal.sh](../scripts/og_kl_anneal.sh),
  run `logdir/smt_sd3/ogv5_ra_gkl_s0`): from the same SMT teacher b came from (`ogv5k5_smt_reward_unif0_fpd128l2k8_s0`).
  Calibration (`logdir/smt_sd3/rate_calib_ogv5.json`, training eps 4000-4499, D only since OGBar has no reveal frames):
  sigma0 0.125, beta0 1.72e-6; 18 stages x 1,500 steps, validation on training episodes only (`--val-monitor`). Code
  changes: Gaussian memory + adapter now allowed with the decoupled OGBar future head (z enters decode() before z_in);
  `rate_calibrate.py --monitor/--no-rev`; `rate_bstar_from_ckpt.py --cache`; `com_post_updater_og.py --target-key`
  (carry the raw 512-d mu); `gcbc_v2.py` memory width from the updater. Next: carry stages, probe them, GCBC with the
  chosen carried z (2 seeds), compare with dmt b.

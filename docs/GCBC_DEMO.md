# GCBC agent with carried b on OGBar v5 (2026-12-04)

Goal (funding demo): an agent that gathers information about the bar's hidden centre of mass (CoM) by lifting it and
then slides it into the slot, with the carried belief b as its memory. Code: [scripts/gcbc_og.py](../scripts/gcbc_og.py).

## Policy

pi(a_{t-5} .. a_{t+19} | x_{t-7} .. x_t, g, b_t, p_t), 20 Hz, flow matching on the 25 x 5 action chunk (10 Euler steps;
the 20 future actions are executed, then it re-plans). x = SD3-VAE latents (16 x 8 x 8) of the last 8 frames, cut into
2 x 2 patches (16 tokens per frame); g = SD3 latent of a seated-bar goal frame; b_t = carried belief (8 numbers) of the
frozen DMT updater `ogpost5_a4rr_infomix_b8_s0`, updated online every 5 frames; p_t = proprio (effector xyz, yaw, gripper
opening). One transformer (6 layers, width 384, 10.9 M parameters) over all tokens. EMA weights for rollouts.

## Training

1. **Base** (`gcbc_b`, `gcbc_nob` = same with b = 0): v5 play episodes 0-4,499, 40k steps x 256. Goals: 60 % hindsight
   (a frame 15 steps ahead .. episode end), 40 % the next slide-in seat (only for t before it).
2. **Insert fine-tune** (`gcbc_b_ins`, `gcbc_nob_ins`, user plan): 2,000 new demos
   ([scripts/generate_ogbar_insert.py](../scripts/generate_ogbar_insert.py), `data/ogbar_v5_insert.zarr`): the bar starts
   on the floor in front of the slot, side-on to the camera (x +- 2 cm, y + 0-2 cm, yaw 0 / pi +- 3 deg); a privileged
   scripted policy grips at the true CoM, lifts and slides it in (96-97 % seat). Even episodes: grip + slide; odd: one
   probe at a random point first (tilts unless near the CoM), put down, then grip + slide. Trained only on frames t >=
   first lift onset + 0.5 s (b has seen the bar in the hand) up to the seat, goal = that seat frame; 10k steps x 256,
   lr 1e-4, EMA 0.999, a checkpoint every 500 steps, from the base EMA weights.

## Evaluation protocol (rigorous, fixed before the test runs)

- Start: bar on the floor right in front of the slot, side-on (yaw 0 for even bars, pi for odd); new mass split per
  bar from the env seed. Goal frame: a seated frame from an insert demo with the same colour order.
- Selection score: **seated within 1000 steps** (50 s; the length of a training episode, so b never runs past its training
  horizon) = the env's `success` (bar touches only the slot, middle within 1 cm, level within 3 deg).
- **Primary test score, "inserted" (user, 2026-12-04, fixed before the test runs):** the bar sits in the slot's
  grooves for 0.5 s within 1000 steps: touching the slot and not the floor, within 1.5 cm of the slot middle along it,
  anywhere from the back stop to 6 cm out (not necessarily pushed to the back), at seat height +- 1 cm, tilt < 5 deg; the
  gripper may still hold it. The strict env score ("seated") is reported as the secondary score.
- **Selection:** both arms at checkpoints 1k, 2k, 3k, 4k, 6k, 8k, 10k on 30 selection bars (env seeds 1e6 + 0..29);
  each arm's best checkpoint (ties -> earlier) is frozen.
- **Test:** 100 fresh bars (env seeds 2e6 + 0..99), the same bars for every condition, policy sampling seeded per bar:
  - b: `gcbc_b_ins` at its selected checkpoint
  - **b frozen** (control): the same weights, b never updated after t = 0, so it carries no evidence
  - no-b: `gcbc_nob_ins` at its selected checkpoint
  - secondary: both arms at the pre-specified final checkpoint 10k
- Statistics: Wilson 95 % CIs per rate; paired bootstrap CI (10,000 resamples over bars) and exact McNemar test for
  each difference; split by |CoM offset| < 4.5 cm (a middle grip hangs level: no information needed) vs >= 4.5 cm
  (information needed); count of seats that came after >= 2 lifts with an earlier tilted (> 10 deg) lift.
- Runner [scripts/gcbc_rigorous_eval.sh](../scripts/gcbc_rigorous_eval.sh), report
  [scripts/gcbc_rigorous_report.py](../scripts/gcbc_rigorous_report.py) -> `outputs/gcbc/rigorous_report.{md,csv}`.

## Results so far

Base policies (random start, 1000 steps, 50 bars): b 1/50, no-b 1/50 seated; b lifts more (3.5 vs 2.4 lifts per bar,
Mann-Whitney p = 0.0001). Offline, held-out episodes: the b policy's action error is 10 % higher with another episode's
b than with its own (+0.0058, 95 % CI [+0.0047, +0.0069]), so it uses b. Test results: see the report.

## Test results (2026-12-04 17:20; 100 fresh bars, paired)

Selected on the 30 selection bars (seated <= 1000): b at 8k (7/30), no-b at 10k (10/30). Primary score = inserted
within 1000 steps. Full tables: `outputs/gcbc/rigorous_report_{inserted,seated}_{1000,2000}.md`.

| condition | inserted <= 1000 | \|c\| < 4.5 cm | \|c\| >= 4.5 cm | seated <= 1000 | inserted <= 2000 |
|---|---|---|---|---|---|
| b (8k) | **25 % [18, 34]** | 18/38 | 7/62 | 19 % | 40 % |
| b frozen at t = 0 (8k) | 20 % [13, 29] | 11/38 | 9/62 | 15 % | 33 % |
| no-b (10k) | 13 % [8, 21] | 7/38 | 6/62 | 9 % | 31 % |

Paired, primary: b - no-b = +12 pts, 95 % CI [+2, +22], McNemar p = 0.036 (20 bars only b, 8 only no-b).
b - b frozen = +5 pts [-6, +15], p = 0.46: the gain over no-b is NOT shown to come from b's online evidence. The gain
is on near-balanced bars (|c| < 4.5 cm: 47 % vs 18 %), not on off-centre bars (11 % vs 10 %). At 2000 steps the
differences shrink (inserted +9 pts, p = 0.18; seated +4 pts, p = 0.63).

**Matched-checkpoint check (2026-12-04 17:45): the gain does not hold.** no-b at 8k (not selected; selection picked 10k
on 10/30 selection bars) on the same 100 test bars: inserted <= 1000 = 25 % [18, 34], identical to b at 8k (b - no-b @8k
+0 pts [-10, +10], 14 / 14 discordant bars, p = 1); inserted <= 2000 39 % vs b 40 %; seated <= 1000 15 % vs b 19 %
(+4 [-6, +14], p = 0.54). The primary +12 pts came from the no-b arm's selected checkpoint (10k) being a poor one:
checkpoint-to-checkpoint noise is as large as the b effect. Conclusion: no evidence yet that b helps the policy.

**Privileged-CoM check (2026-12-04 19:30): the true CoM does not help either.** `gcbc_priv` / `gcbc_priv_ins` = the same
recipe with b replaced by the true CoM (c / 12.6 cm in dim 0). Same 100 test bars: inserted <= 1000 = 18 % @8k, 19 % @10k
(b 25 %, no-b @8k 25 %); inserted <= 2000 = 25 % @8k (-14 pts vs no-b @8k, p = 0.01), 32 % @10k. The policy ignores the CoM
input: correlation of its first grip point with the true CoM = +0.03 (b +0.16, no-b +0.30); first grip 7.3 cm from the CoM
vs 5.9 cm (no-b). Why: the play data never grips at the true CoM, and the insert fine-tune trains only on t >= first lift +
0.5 s, which drops the first grip, the one decision where the CoM matters. So v1 could not show a memory effect even with
perfect memory; the failures are motor (sliding in) plus a grip choice that never learned to depend on c.

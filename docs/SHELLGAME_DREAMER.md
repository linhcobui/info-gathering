# DreamerV3 on the 3-cup shell game (stopped 2026-11-06)

Status: **stopped** by the user on 2026-11-06. The benchmark moves to 5 cups. Data: [SHELLGAME_DATA.md](SHELLGAME_DATA.md).
Rules: `.claude/skills/memory-benchmark/SKILL.md`. One seed only, so the 3-seed rule is not met.

## Setup

- **Model:** r2dreamer with `rep_loss: dreamer`, size12M (7.47 M trained parameters). Input is 64 px, resized from 224 with PIL BOX.
- **Training:** batch 64 whole episodes (padded to 70 frames, padding masked out of the loss). LaProp optimiser, lr 4e-5 (constant after a 1k-step warm-up), free nats 1.0. RTX 4090, about 5 steps/s.
- **Score:** eval v2 (1,831 episodes with 0–30 swaps, 3 single-cup questions each), plus fit3 (162 episodes at 3 swaps) and infer A/B.
- **Majority vote:** a question counts as "ball" if at least 8 of 16 imagined rollouts show one.
- **Exact find:** an episode counts as correct if the ball cup is "ball" and the other two cups are "no ball".
- **Intervals:** 95% bootstrap over episodes.

## Runs

| Run | Train store | Steps | Logdir | wandb |
|---|---|---|---|---|
| 0–3 | shellgame_train.zarr (7,200 eps, every 0–3-swap combination × 60) | 170k | logdir/world_model/dreamerv3_shellgame/2026-11-05_00-18-31_seed0 | qb71n7mf |
| 0–5 | shellgame_train05.zarr (7,200 eps sampled from 0–5-swap combinations) | stopped at ~86k | logdir/world_model/dreamerv3_shellgame05/2026-11-05_12-29-11_seed0 | 1kckbtp4 |

The 0–3 run was resumed from 85k to 170k. The learning rate is constant after warm-up, so this equals one 170k run.

## Results, 0–3 run at 170k

| Eval | Exact find [95% CI] |
|---|---|
| eval v2, 0–3 swaps (seen) | 0.990 [0.971, 1.000] |
| eval v2, 4–10 | 0.998 [0.993, 1.000] |
| eval v2, 11–20 | 0.997 [0.992, 1.000] |
| eval v2, 21–30 | 0.973 [0.959, 0.986] |
| eval v2, 4–30 (unseen) | 0.988 [0.983, 0.993] |
| fit3 | 1.000 |
| infer B (ball cup inferred from one empty start lift + one empty end lift) | 1.000 |

**Infer A** (empty start lift, so the ideal belief is ½ / ½ / 0): Brier score 0.029 [0.026, 0.031]. Uniform 1/3 scores 0.056 and the ideal scores 0.

**0–5 run at 85k:** exact find ≈ 0.01 on every bucket. The ball had not emerged yet; the 0–3 run looked the same at 65k.

## What we learned

- **The ball emerges late.** No memory before 65k: balls are drawn equally often in every cup. Seen swaps are solved by about 90k. Unseen swaps keep improving until about 150k.
  - Figure: `figures/shellgame/dreamerv3_learning_curve_belief.png`
  - Data: `eval_shellgame/learning_curve/learning_curve.csv` and `belief_vs_step.csv` in the 0–3 logdir.
- **Large swings between checkpoints**, for example 4–30 exact find of 0.61 / 0.95 / 0.48 at 85k / 90k / 95k. Two separate effects drive them:
  - how often the ball is drawn at all, which crosses the 8/16 vote threshold: 95k ranked the right cup first in 92% of episodes but scored 0.48;
  - real memory slips on long swap sequences: at 115k and 135k, the right cup was ranked first in only 68% and 70% of 21–30-swap episodes.

  Never report one hand-picked checkpoint. Use a window of checkpoints and seeds.
- **Single-rollout (K=1) scoring is too noisy** (±0.05 by seed or GPU) and once made the model look at chance.
- **Versus the old memtest4_all3 Dreamer** (408 episodes, left-cup-only reveal, 25.5k steps × batch 16, which collapsed after 4 swaps): this run had about 27× the training (episodes × steps × batch), 1–3 different cups revealed per episode, and majority-of-16 scoring.
  - The user's read: more data and a larger batch drove convergence, and RSSM training is finicky and partly luck.
  - The old "SMT beats Dreamer beyond 3 swaps" comparison was against an undertrained baseline.
- **Conclusion:** 3 cups with 0–3-swap training is nearly solved by DreamerV3 out to 30 swaps, so it does not separate models. The benchmark moves to 5 cups.

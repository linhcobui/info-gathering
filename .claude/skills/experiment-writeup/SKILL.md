---
name: experiment-writeup
description: Make the figures and rollout videos for a hypothesis write-up (H1 = exp1 P_ctx vs P_ctx=h_t, H2 = P_ctx vs P_txt vs P_key-frames vs P_ctx=h_t, H3 = P_ctx vs P_key-frames* / P_key-frames+ft / P_txt* / P_txt+ft, or a new model set) on the three memory axes (temporal recall, generalisation, inference) across the three envs (cube-drawer, shell-game, unknown-com-bar), in the user's presentation style, plus 8-draw qualitative rollout videos and <5 MB copies for Notion. Use when asked to "regen the plots", compare models for a hypothesis / experiment section, write up results for Notion, or make rollout videos for a comparison.
---

# Experiment write-up figures (3 axes x 3 envs) and rollouts

The user writes each hypothesis on the Notion "Experiments" page as: Motivation, Methods (the models and their
memory $\hat z_t$), Metrics (Temporal Recall, Generalisation, Inference), Results (quantitative: one figure per axis;
qualitative: one rollout video per env), Conclusions. This skill makes the Results.

## 1. Pick or add the model set

`scripts/exp_models.py`: `MODELS` (key -> label, colour, run per env, caption line) and `EXPERIMENTS`
(name -> model keys, file suffix). Existing sets:

| `--exp` | models | file suffix |
|---|---|---|
| `exp1` (H1) | P_ctx, P_ctx=h_t | `ctx_vs_ctxht` |
| `h2` (H2) | P_ctx, P_txt, P_key-frames, P_ctx=h_t | `ctx_txt_kf_ctxht` |
| `h3` (H3, fine-tuning the distilled student) | P_ctx, P_key-frames* (teal), P_key-frames+ft, P_txt* (purple), P_txt+ft; * = the 250k equal-steps control | `ctx_kfstar_kfft_txtstar_txtft` |
| `h4` (H4, SMT-pretrained memory) | P_ctx, P_ctx=h_t, P_z→future (orange `#ff9500`, user 2026-11-17; shell game only so far, run `sg04s_sd3fm_psmt_s0`) | `ctx_ctxht_future` |

H2 (user, 2026-11-16, revised): narration of history (P_txt) and key frames (P_key-frames) can beat P_ctx but not
P_ctx=h_t, so P_ctx=h_t is in the H2 set as the upper reference.

Registered model keys: `ctx`, `ctxht`, `txt`, `kf`, `ft` (P_txt+ft, per-frame recurrent student, BPTT), `cont`
(P_txt*, = P_txt trained 50k more steps = "P_txt (250k)"; shell game 60k + 50k = 110k), `kf_cont` (P_key-frames*),
`kf_ft` (P_key-frames+ft). The `*` control keeps its parent's colour (P_txt* purple, P_key-frames* teal); the +ft
models also keep the parent's colour but are DOTTED (P_txt+ft purple dotted, P_key-frames+ft teal dotted; `ls=":"` in
MODELS, applied by `line_style()`). P_key-frames, P_key-frames* and
P_key-frames+ft have no shell-game run (user stopped that chain), so they are absent from shell-game panels.
A new hypothesis = a new line in
`EXPERIMENTS`; a new model = a new entry in `MODELS` (run names per env, `sg=None` if not trained on the shell game).
Names are the user's taxonomy (skill memory `wm-memory-taxonomy`): **P_ctx=h_t, never P_infty**; P_key-frames has no
shell-game run, so it is missing from shell-game panels and videos (say so in the caption, never invent it).

**Correction 2026-11-30:** P_key-frames DOES have a shell-game run (sg04s_sd3fm_pkeyframes_s0, 60k steps, evaluated on
wait04 / v2 / infer, not on the lift stores); only P_key-frames* / +ft lack one. `--pres` swaps in the talk names
(exp_models.PRES_NAMES; flag exists in `plot_exp1_recall.py` only); `--envs dc,dcn` adds the cube-count panel;
`--sg-split --sg-side unseen` draws one side only.

**More sets exist than the table above (checked 2026-12-08)**; read `EXPERIMENTS` in `scripts/exp_models.py` for their
members: `h2d` (h2 + DreamerV3), `h2r`, `h3kf`, `h4b`, `h4c`, `h4r`, `h4ft`, `h4ft2`, `latent`, `inf_latent`, `inf_sg`,
`gen_mini`, `gen_minI`, `gen_hist`, `gen_states`, `gen_h5`, `gen_h5_og`, `gen_og`, `gen_og_a4rr`, `gen_og_a4rr3`,
`rec_dc_reward`, `rec_og_a4`, `rec_og_a4full`, `rec_og_a4rr`, `rec_og_a4rr3`. The carried-b / min-information models are
the keys `min_i*` (labels $P_{z\rightarrow\mathrm{future+reward}+\min\,I(\cdot)}$ plus a variant tag); `oracle_c` =
privileged true CoM given.

## 2. Quantitative figures (no new model runs; all evals already exist)

```bash
pixi run python scripts/plot_exp1_recall.py --exp h4 --envs sg --sg-split --xi-min-range 10,40   # H4 (user): shell game, seen + unseen panels, 10 <= xi_min <= 40
pixi run python scripts/plot_exp1_recall.py --exp h2
pixi run python scripts/plot_exp1_generalisation.py --exp h2
pixi run python scripts/plot_exp1_generalisation.py --exp h4b --envs dc,sg   # subset of panels (file gets _dc_sg)
pixi run python scripts/plot_exp1_inference.py --exp h2
pixi run python scripts/plot_exp1_recall.py --exp h2r --envs dc,og   # subset of panels (file gets _dc_og)
```
-> `figures/official_figs/<exp>_{recall,generalisation,inference}_<suffix>.{png,pdf,csv}`.

What each panel scores (per episode, %, averaged over noise draws first):

| env | y-axis label | score | x (recall) |
|---|---|---|---|
| `cube-drawer` | drawer contents exact (%) | all 4 slots of the imagined first_open frame right (slot reader), 500 held-out eps, 4 draws | $\xi$ = t_open - t_close |
| `shell-game` | exact find (%) | every cup's answer right (ball iff >= 8 of 16 rollouts), eval-wait store 167 eps | $\xi_\min$ bottom axis, $\xi_\max$ top axis of the same groups |
| `unknown-com-bar` | tilt within 5° (%) | imagined image tilt within 5° (tilt reader, last 10 hold frames), 660 held-out probes / 404 eps, each episode weighted once | $\xi_\min$ = since previous probe's hold |

- Generalisation: seen = training episodes 0-499 vs unseen = held-out 4500-4999 (cube-drawer, CoM bar); shell game
  seen = (ball start, swap sequence) in that model's training set (eval v2). Line plot seen -> unseen per model.
- Inference: line plot before -> after with $\Delta$ (after - before, paired per episode). Shell game: infer store,
  before = one cup shown empty at the start (3 cups asked), after = a second cup shown empty right before imagining
  (2 cups asked), 120 eps; CoM bar: first probe vs later probes (404 eps). Known weakness (user called the shell-game
  version wrong once): "before" is not "no cup shown" (no such store exists) and the question changes 3 -> 2 cups.

Inputs the scripts read (rerun the evals only if a CSV is missing): `figures/drawercube_recall/{,seen,seen_b}/`,
`figures/ogbar_recall/{,seen,seen_b}/recall_<run>{,_first}.csv`, `logdir/sd3fm/<run>/eval_shellgame/{wait04,v2_n0-4,
infer_a,infer_b}_k16*/per_question.csv`. Producers: `scripts/axes_evals.sh`, `scripts/axes_evals_seen2.sh`
(and `--probes first` of `scripts/ogbar_recall_eval.py`); new runs: `scripts/og_pkf_extra_evals.sh` (CoM bar first
probe + seen), the eval tail of `scripts/dc_pkf_chain.sh` (cube-drawer held-out + seen).

**unknown-com-bar = OGBar v4 (one-tone bar) only.** The plot scripts read `figures/ogbar_recall/` (v4 runs). The v5
(two-tone) recall CSVs live in `figures/ogbar_recall_v5/{,seen,seen_b}` and are not wired into these scripts. For an
OGBar world-model TABLE (not these figures) the user's standard is the first / level / tilted split
(`scripts/ogbar_probe_split.py`, skill `ogbar` "Standard evaluation"), held-out first.

## 3. Plot method and style (user-approved 2026-11-17 — this is THE method, do not change it)

Always make the figures with the three scripts above; never hand-roll a new plot for a write-up. What they do:

- One figure per axis, one panel per env (cube-drawer, shell-game, unknown-com-bar; inference has only shell-game and
  CoM bar). 14-18 in wide x 6.6 in tall.
- **Lines with markers only** (no bars): recall = score vs xi groups; generalisation = seen -> unseen per model;
  inference = before -> after per model, with a "Δ +x.x" label at the after point. Value / Δ labels in the model's
  colour, nudged apart vertically (min 6 points) when close. No x dodge: every model sits exactly on seen / unseen (user, 2026-11-18).
- Heading (Temporal Recall / Generalisation / Inference) at top left, 42 pt, **not bold**; legend on the **same line**
  at top right, not bold: 32 pt for <= 3 models, 24 pt for 4, 20 pt for 5+ (so it never runs into the heading).
  The legend collects handles from all panels in the experiment's model order (a model missing from one panel, e.g.
  key-frames on the shell game, still appears).
- Env titles in monospace (`cube-drawer`, `shell-game`, `unknown-com-bar`), 26 pt, **not bold**.
- Axis labels bold ~17 pt; ticks 14 pt; y in %, 0-100; y labels: "drawer contents exact (%)", "exact find (%)",
  "tilt within 5° (%)"; x labels xi (cube-drawer), xi_min (shell bottom, xi_max top of the same groups), xi_min (CoM).
- A grey "better" arrow to the right of every panel (up is good).
- **No 95% CI** (no bands, no error bars), **no chance / reference lines**, **no ideal observer**.
- Colours: `exp_models.py` (P_ctx red, P_ctx=h_t dark blue, P_txt / P_txt* purple, P_key-frames / P_key-frames* teal,
  +ft models dotted in the parent's colour). Grey caption under the figure defines every score, set and model
  (model lines come from `MODELS[...]["desc"]`).
- Models not evaluated in an env (missing CSVs) are skipped in that panel, not faked; redraw when the evals land.
- Outputs `figures/official_figs/<exp>_<axis>_<suffix>.{png,pdf,csv}`; check the PNGs by eye (legend vs heading,
  label overlap) before reporting.

## 4. Qualitative rollouts (8 draws per model) — always the same three videos, small only

```bash
pixi run python scripts/exp_rollouts.py --exp h2           # runs missing evals (--save-video / shell gallery), draws
pixi run python scripts/exp_rollouts.py --exp h2 --no-eval # redraw only
```
Output, and nothing else (user rule): `figures/qualitative_checks/<exp>/<exp>-cube-drawer.mp4`,
`<exp>-shell-game.mp4`, `<exp>-unknown-com-bar.mp4` (+ `.png` still of the scored frame each), all **small** (ffmpeg
CRF 30, < 1 MB; Notion needs < 5 MB). Same names for every experiment. Intermediate full-size videos are deleted;
frame dumps under `<exp>/<env>/frames/` are kept for redraws. Grid: real row on top, one row per model, 8 draw columns;
scored frame held at the end with the reader's read (green right / red wrong). The episodes are ALWAYS these (picked on
content / geometry, never on model scores):

- cube-drawer: held-out episode **4512**, no cube left outside the drawer (otherwise P_ctx can count the cubes outside
  and guess the contents without memory).
- shell-game: eval v2 episode **103 (4 swaps)**; only the cup that holds the ball is lifted.
- unknown-com-bar: held-out episode **4881, its second probe** (the first probe's tilt was seen); the bar is nearly
  parallel to the camera so the tilt is easy to see.

Models without a run in an env (P_key-frames on the shell game) are left out of that video. Composer pieces:
`scripts/qualitative_checks.py` (Grid, cube_drawer, com_bar), `scripts/exp1_rollouts.py` (shell_game).

## 5. Report back

One line per figure / video with a clickable link, the headline numbers per env (define the score), and anything
missing (e.g. P_key-frames on the shell game). Give the three `<exp>-<env>.mp4` links.

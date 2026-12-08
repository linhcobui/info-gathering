"""Shell-game memory benchmark eval: F1 score by swap count (0-30), first end lift and all end lifts.

For each eval episode the frozen world model observes the real frames up to the frame before the first
end-lift onset, imagines forward from the logged actions through every end lift, and decodes the imagined
frames with its own jointly trained decoder (DreamerV3, rep_loss "dreamer"). A ball-colour pixel detector
in the lifted cup's image region, at the lift's fully-shown frames, says "ball" or "empty"
(info_gathering.shellgame_score). The same detector on the real frames (`gt`) is its validation: F1 = 1.

    pixi run python scripts/eval_shellgame.py --checkpoint logdir/.../checkpoints/wm_latest.pt
    pixi run python scripts/eval_shellgame.py --checkpoint ... --per-swap 8          # the cheap subset
    pixi run python scripts/eval_shellgame.py --detector-only --zarr data/shellgame_train.zarr  # validate

Writes to <run dir>/eval_shellgame/<tag>/ (or --out): f1_by_swaps.csv, per_lift.csv, summary.json,
f1_by_swaps.png, examples.mp4. Logs the table, plot and summary scalars to the training run's wandb run
(resumed from the checkpoint's wandb_run_id) unless --wandb off.

Standard scoring for --v2, --fit3 and --infer (docs/SHELLGAME_DATA.md section 5): every question's branch is
imagined K = 16 times from the same posterior state; p_hat = fraction of the 16 rollouts whose decoded frames show a
ball; the answer is "ball" iff p_hat >= 1/2 (8 of 16 counts as ball). Rollout 0 alone (the old K = 1 score) stays
in every CSV as the k1_* / sample0 columns. Imagination seed: --seed (0 = official), set right after the model is
loaded. --K 1 gives the old one-rollout score. Outputs go to <run>/eval_shellgame/<eval>_k<K>[_seed<s>]/; figures to
figures/shellgame/ only for the official run (no --out, seed 0, all episodes), else to <out>/figures/; wandb keys
k<K>/eval_v2/*, k<K>/fit3/*, k<K>/infer/* in the training run.

--v2: the eval-v2 design (sections 3 and 5) on data/shellgame_eval_v2.zarr. The model observes the real context
(ending on the last swap frame), then imagines three branches from that one state, one single-cup end lift per cup;
each is a question "ball under this cup?". Primary: F1 on yes, pooled over all questions; secondary: exact find rate
per episode; 95% CIs by bootstrap over episodes. Writes v2_all_k16/: f1_by_swaps.csv, buckets.csv, per_question.csv
(p_hat per question), f1_exact_by_swaps.{png,pdf}, summary.json, examples.mp4.

    CUDA_VISIBLE_DEVICES=1 pixi run python scripts/eval_shellgame.py --v2 --checkpoint logdir/.../checkpoints/wm_latest.pt
    pixi run python scripts/eval_shellgame.py --v2 --detector-only        # the detector on the real branches

5 cups (docs/SHELLGAME5_DATA.md): --v2 --zarr data/shellgame5_eval.zarr with a 5-action-dim checkpoint. Everything
follows the store (attrs n_cups): 5 branches (questions) per episode, the model built with action_dim 5, the
detector's column bands from attrs detector_slot_cols, references always-yes F1 = 1/3 and exact find 1/5. The
trained swap count is shaded in the figure (--trained-swaps, default: read off the checkpoint's training store).
Decoding and detection run 128 rollouts at a time (imagine_detect), so peak memory does not grow with 5 x K.

    pixi run python scripts/eval_shellgame.py --v2 --zarr data/shellgame5_eval.zarr --checkpoint .../wm_latest.pt \
        --figure-name dreamerv3_5cups_k3
    pixi run python scripts/eval_shellgame.py --v2 --zarr data/shellgame5_eval.zarr --detector-only

--fit3: eval v2's protocol on data/shellgame_fit3.zarr (every 3-swap training prefix x both revealing starts, 162
episodes); results also split by start type. Writes fit3_k16/: by_start.csv, per_question.csv, summary.json,
examples.mp4; figures/shellgame/dreamerv3_fit3.{png,pdf}. Needs v2_all_k16/ (its reference columns).

--infer: data/shellgame_infer.zarr (section 7; the ball is never shown at the start). Variant A: context to the last
swap, every cup's lift imagined K times; Brier of p_hat vs the ideal belief (0 at the eliminated cup, 1/2 at the
others). Variant B: context through one real end lift; the 2 cups not yet lifted are imagined; exact find, F1 and
accuracy by case (inferred / seen) and n, majority of K (headline) and rollout 0. Writes infer_k16/: a_by_n.csv,
b_by_n_case.csv, per_question.csv, summary.json, examples.mp4 (B), examples_a.mp4;
figures/shellgame/dreamerv3_infer_{a,b}.{png,pdf}. Needs v2_all_k16/ (the control line).

    pixi run python scripts/eval_shellgame.py --fit3 --checkpoint logdir/.../checkpoints/wm_latest.pt
    pixi run python scripts/eval_shellgame.py --infer --checkpoint logdir/.../checkpoints/wm_latest.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

# allocator layout only (numbers unchanged): the eval shares GPUs with training runs; with expandable segments the
# 5-cup --v2 run holds 3.2 GB on the GPU (nvidia-smi) instead of 4.7 GB, for 2.74 GB allocated
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from info_gathering.shellgame_score import (DETECTOR, ShellgameEval, plot_f1_by_swaps, summarize,  # noqa: E402
                                            write_csv)

V2_ZARR = "data/shellgame_eval_v2.zarr"
FIT3_ZARR = "data/shellgame_fit3.zarr"
INFER_ZARR = "data/shellgame_infer.zarr"
FIGURES = ROOT / "figures" / "shellgame"


def load_model(checkpoint, device, action_dim=3):
    """action_dim: one lift bit per cup (3; 5 for the 5-cup stores); must match the checkpoint."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from world_model.utils.checkpoint import CheckpointManager

    state = CheckpointManager.load(checkpoint)
    cfg = OmegaConf.create(state["config"])
    cfg.model.native.overrides.compile = False          # inference only; skip torch.compile
    model = instantiate(cfg.model, action_dim=int(action_dim), device=device, _recursive_=False)
    model.load_train_state_dict(state["model"])
    model.requires_grad_(False).eval()
    return model, state, cfg


def detector_only(ev):
    """Score the real frames as both sources (the gt column), with no model: the detector's validation."""
    from info_gathering import shellgame_score

    rows = []
    by_episode = {}
    for i, e in enumerate(ev.lifts["episode"]):
        by_episode.setdefault(int(e), []).append(i)
    d = ev.data
    for e in ev.episodes:
        frames = torch.from_numpy(d.rgb[d.starts[e]:d.starts[e] + d.lengths[e]]).float() / 255.0
        for i in by_episode[int(e)]:
            o, slot = int(ev.lifts["onset"][i]), int(ev.lifts["slot"][i])
            shown = frames[o + ev.up:o + ev.up + ev.shown]
            px = shellgame_score.slot_ball_pixels(shown, slot, ev.threshold)
            others = [shellgame_score.slot_ball_pixels(shown, s, ev.threshold).float().mean().item()
                      for s in range(3) if s != slot]
            rows.append({"episode": int(e), "n_swaps": int(d.n_swaps[e]), "k": int(ev.lifts["k"][i]), "slot": slot,
                         "label": bool(ev.lifts["ball_here"][i]), "gt_pixels": px.float().mean().item(),
                         "gt_min_pixels": int(px.min()), "gt_ball": px.float().mean().item() >= ev.min_pixels,
                         "other_slots_max_pixels": max(others)})
    return rows


def write_examples(path, examples, fps=10, scale=3):
    import imageio.v2 as imageio

    if not examples:
        return None
    clips = []
    T = max(len(x["real"]) for x in examples)
    for x in examples:
        pad = T - len(x["real"])
        both = np.concatenate([x["real"], x["imagined"]], axis=1)              # real above imagined
        if pad:
            both = np.concatenate([both, np.repeat(both[-1:], pad, 0)])
        clips.append(both)
    grid = np.concatenate(clips, axis=2)                                      # episodes side by side
    grid = grid.repeat(scale, 1).repeat(scale, 2)
    imageio.mimwrite(path, grid, fps=fps, macro_block_size=1)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="world-model checkpoint (wm_latest.pt / wm_step*.pt)")
    p.add_argument("--zarr", default=None, help=f"default data/shellgame_eval.zarr ({V2_ZARR} with --v2)")
    p.add_argument("--v2", action="store_true", help="the eval-v2 design: three single-cup branches per episode")
    p.add_argument("--fit3", action="store_true", help="eval v2's protocol on every 3-swap training prefix")
    p.add_argument("--infer", action="store_true", help="the inference evals A and B (ball never shown at the start)")
    p.add_argument("--K", type=int, default=16,
                   help="--v2 / --fit3 / --infer: imagined rollouts per branch (default 16, the standard); the answer "
                        "is the majority (ball iff p_hat >= 1/2). --K 1 = one rollout per branch (the old score)")
    p.add_argument("--wandb-id", default=None, help="wandb run to resume (default: the checkpoint's)")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--image-size", type=int, default=None, help="default: the model's (64)")
    p.add_argument("--per-swap", type=int, default=None, help="episodes per swap count (default: all)")
    p.add_argument("--seed", type=int, default=0, help="imagination seed: torch.manual_seed right before the first "
                                                         "rollout (0 = the official seed); also the --per-swap draw")
    p.add_argument("--batch-size", type=int, default=64,
                   help="episodes per batch for K = 1; batch_size // 4 episodes when K > 1")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    p.add_argument("--figure-name", default="dreamerv3",
                   help="figure file prefix in figures/shellgame/ (e.g. dreamerv3_05 for the 0-5 run)")
    p.add_argument("--tag", default=None)
    p.add_argument("--examples", type=int, default=8, help="episodes in examples.mp4 (v2 default 5)")
    p.add_argument("--wandb", choices=["resume", "new", "off"], default="resume")
    p.add_argument("--detector-only", action="store_true", help="validate the detector on real frames, no model")
    p.add_argument("--trained-swaps", default=None,
                   help="--v2 figure: swap counts to shade as trained, 'lo-hi' or 'none' (default: 0-3 for a 3-cup "
                        "store; for a 5-cup store, the k of the checkpoint's data/shellgame5_train_k<k>.zarr)")
    args = p.parse_args()
    if args.v2:
        return main_v2(args)
    if args.fit3:
        return main_fit3(args)
    if args.infer:
        return main_infer(args)
    args.zarr = args.zarr or "data/shellgame_eval.zarr"

    if args.detector_only:
        ev = ShellgameEval(args.zarr, args.image_size or 64, args.cache_dir, per_swap=args.per_swap, seed=args.seed)
        rows = detector_only(ev)
        pred, label = np.array([r["gt_ball"] for r in rows]), np.array([r["label"] for r in rows])
        pos = np.array([r["gt_pixels"] for r in rows])
        report = {
            "store": args.zarr, "image_size": ev.data.image_size, "lifts": len(rows), "detector": DETECTOR,
            "correct": int((pred == label).sum()), "accuracy": float((pred == label).mean()),
            "ball_lifts_min_mean_pixels": float(pos[label].min()) if label.any() else None,
            "ball_lifts_min_frame_pixels": int(min(r["gt_min_pixels"] for r in rows if r["label"])) if label.any() else None,
            "empty_lifts_max_mean_pixels": float(pos[~label].max()) if (~label).any() else None,
            "other_slots_max_pixels": float(max(r["other_slots_max_pixels"] for r in rows)),
        }
        print(json.dumps(report, indent=1))
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / f"detector_{Path(args.zarr).stem}.json").write_text(json.dumps(report, indent=1))
        sys.exit(0 if report["accuracy"] == 1.0 else 1)

    model, state, cfg = load_model(args.checkpoint, args.device)
    image_size = args.image_size or int(cfg.model.image_size)
    ev = ShellgameEval(args.zarr, image_size, args.cache_dir, per_swap=args.per_swap, seed=args.seed)
    step = int(state["step"])
    tag = args.tag or (f"step{step:07d}_" + ("all" if args.per_swap is None else f"per{args.per_swap}"))
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parents[1] / "eval_shellgame" / tag
    out.mkdir(parents=True, exist_ok=True)

    rows, examples = ev.run(model, batch_size=args.batch_size, keep_frames=0)
    table, overall = summarize(rows)
    write_csv(out / "per_lift.csv", rows)
    write_csv(out / "f1_by_swaps.csv", table)
    title = (f"DreamerV3 (64 px) on the shell game, step {step}: F1 by swap count "
             f"(first lift {overall['first_imagined_overall_f1']:.3f}, all {overall['all_imagined_overall_f1']:.3f})")
    plot_f1_by_swaps(out / "f1_by_swaps.png", table, title)

    # example strips: one episode per few swap counts
    if args.examples:
        picks = []
        for n in np.linspace(0, ev.data.n_swaps[ev.episodes].max(), args.examples).round().astype(int):
            cand = ev.episodes[ev.data.n_swaps[ev.episodes] == n]
            if len(cand):
                picks.append(int(cand[0]))
        sub = ShellgameEval.__new__(ShellgameEval)
        sub.__dict__.update(ev.__dict__)
        keep = np.isin(ev.episodes, picks)
        sub.episodes, sub.first_onset, sub.end = ev.episodes[keep], ev.first_onset[keep], ev.end[keep]
        _, examples = sub.run(model, batch_size=1, keep_frames=len(picks))
        write_examples(out / "examples.mp4", examples)

    summary = {"checkpoint": str(Path(args.checkpoint).resolve()), "step": step, "eval_zarr": args.zarr,
               "episodes": int(len(ev.episodes)), "lifts": len(rows), "image_size": image_size,
               "detector": {"threshold": ev.threshold, "min_pixels": ev.min_pixels, "up": ev.up, "shown": ev.shown},
               "overall": overall, "git": state["config"].get("git")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\n{len(ev.episodes)} episodes, {len(rows)} lifts | step {step} | {out}")
    print(f"{'n':>3s} {'F1 first':>9s} {'F1 all':>7s} {'gt first':>9s} {'gt all':>7s}")
    for r in table:
        print(f"{r['n_swaps']:3d} {r['first_imagined_f1']:9.3f} {r['all_imagined_f1']:7.3f} "
              f"{r['first_gt_f1']:9.3f} {r['all_gt_f1']:7.3f}")
    print(json.dumps(overall, indent=1))
    if overall.get("first_gt_overall_f1", 1.0) < 1.0 or overall.get("all_gt_overall_f1", 1.0) < 1.0:
        print("WARNING: the detector is not perfect on the real frames; check DETECTOR / slot regions")

    if args.wandb != "off":
        import wandb

        wcfg = state["config"].get("wandb", {})
        kwargs = dict(project=wcfg.get("project", "info-gathering-wm"), entity=wcfg.get("entity"))
        if args.wandb == "resume" and state.get("wandb_run_id"):
            run = wandb.init(id=state["wandb_run_id"], resume="allow", **kwargs)
        else:
            run = wandb.init(job_type="eval", name=f"eval_shellgame/{tag}", group=wcfg.get("group"),
                             config=summary, **kwargs)
        prefix = f"final_eval_{'all' if args.per_swap is None else f'per{args.per_swap}'}"
        run.log({f"{prefix}/f1_by_swaps": wandb.Table(dataframe=__import__("pandas").DataFrame(table)),
                 f"{prefix}/f1_by_swaps_plot": wandb.Image(str(out / "f1_by_swaps.png")),
                 **{f"{prefix}/{k}": v for k, v in overall.items()}})
        if (out / "examples.mp4").exists():
            run.log({f"{prefix}/examples": wandb.Video(str(out / "examples.mp4"), format="mp4")})
        for k, v in overall.items():
            run.summary[f"{prefix}/{k}"] = v
        run.summary[f"{prefix}/step"] = step
        run.finish()


# ================================================================ eval v2

def git_state():
    import subprocess

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "src", "scripts",
                                                                    "configs", "tests"))}


def write_examples_v2(path, examples, fps=10, scale=3, hold=10):
    """Per episode, played one after another: the real context in all six cells, then the three imagined branches
    (top row) above the three real branches (bottom row), with the detector's verdict at the shown frames."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    sys.path.insert(0, str(ROOT / "scripts"))
    from figure_style import FAINT, HIGHLIGHT

    if not examples:
        return None
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/urw-base35/P052-Roman.otf", 15)
    except OSError:
        font = ImageFont.load_default()
    h = examples[0]["real"].shape[-3]
    nb = examples[0]["real"].shape[0]                       # branches = cups (3, or 5)
    scale = scale if nb == 3 else 2
    cell = h * scale
    top, gap, label = 52, 4, 20
    W = nb * cell + (nb + 1) * gap
    H = top + 2 * (label + cell) + 3 * gap
    names = ("left", "middle", "right") if nb == 3 else tuple(f"slot {s}" for s in range(nb))
    out = []

    def frame(ex, cells, header, verdicts=None):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for i, line in enumerate([header] if isinstance(header, str) else header):
            d.text((gap, 6 + 18 * i), line, fill=(0, 0, 0), font=font)
        for r in range(2):
            for c in range(nb):
                x, y = gap + c * (cell + gap), top + r * (label + cell + gap)
                txt, colour = cells[r][c][1], (0, 0, 0)
                if verdicts is not None:
                    v = verdicts[r][c]
                    txt += f": {'ball' if v else 'empty'}"
                    colour = HIGHLIGHT if v else "#6b6b6b"
                d.text((x, y + 1), txt, fill=colour, font=font)
                img.paste(Image.fromarray(cells[r][c][0]).resize((cell, cell), Image.NEAREST), (x, y + label))
        return np.asarray(img)

    for ex in examples:
        head = (f"episode {ex['episode']}: {ex['n_swaps']} swaps, ball starts under the {names[ex['ball_start']]} cup, "
                f"ends under the {names[ex['final_slot']]}")
        for t, f in enumerate(ex["context"]):
            cells = [[(f, f"real context t={t}")] * nb] * 2
            out.append(frame(ex, cells, head))
        up, shown = ex["up"], ex["shown"]
        L = ex["real"].shape[1]
        votes = ""
        if "p_hat" in ex:
            votes = (f"p̂ over K = {ex['K']}: " + ", ".join(f"{names[s]} {ex['p_hat'][s]:.2f}" for s in range(nb))
                     + "; majority: " + (", ".join(names[s] for s in range(nb) if ex["majority_ball"][s]) or "no ball"))
        for j in list(range(L)) + [up + shown - 1] * hold:
            cells = [[(ex["imagined"][s, j], f"rollout 0, {names[s]}") for s in range(nb)],
                     [(ex["real"][s, j], f"real, lift {names[s]}") for s in range(nb)]]
            v = [ex["imagined_ball"], ex["real_ball"]] if up <= j < up + shown else None
            out.append(frame(ex, cells, [head, f"branch frame {j}" + (" (scored)" if v is not None else "")
                                         + (f"  | {votes}" if votes else "")], v))
        out += [np.full_like(out[-1], 255)] * 3
    imageio.mimwrite(path, out, fps=fps, macro_block_size=1)
    return path


V2_KEYS = ("n_episodes", "n_questions", "f1", "f1_lo", "f1_hi", "exact_find", "exact_find_lo", "exact_find_hi",
           "accuracy", "accuracy_lo", "accuracy_hi", "precision", "recall", "tp", "fp", "fn", "tn")
K1_KEYS = ("f1", "f1_lo", "f1_hi", "exact_find", "exact_find_lo", "exact_find_hi", "accuracy", "accuracy_lo",
           "accuracy_hi")


def widen(records, by, K):
    """Long records (one per source, from summarize_v2 / summarize_fit3) -> one row per `by` value: the majority-of-K
    columns unprefixed (the standard score), k1_* = rollout 0 alone (the old K = 1 score), real_* = the real frames."""
    idx = {(r["source"], r[by]): r for r in records}
    out = []
    for r in records:
        if r["source"] != "majority":
            continue
        row = {by: r[by], **({"lo": r["lo"], "hi": r["hi"]} if by == "bucket" else {}), "K": K,
               "vote": f"majority of {K} (p_hat >= 1/2)", **{c: r[c] for c in V2_KEYS}}
        s0, real = idx[("sample0", r[by])], idx[("real", r[by])]
        row.update({f"k1_{c}": s0[c] for c in K1_KEYS})
        row.update({"real_f1": real["f1"], "real_exact_find": real["exact_find"]})
        out.append(row)
    return out


def default_tag(base, K, seed):
    """<base>_k<K>, plus _seed<seed> unless it is the official imagination seed."""
    from info_gathering.shellgame_score import IMAGINATION_SEED

    return f"{base}_k{K}" + ("" if seed == IMAGINATION_SEED else f"_seed{seed}")


def figure_paths(args, out, name, K):
    """figures/shellgame/<figure_name>_<name>[_k<K>] for the official run (no --out, the official seed, all episodes);
    otherwise <out>/figures/, so a side run never overwrites the shared figures."""
    from info_gathering.shellgame_score import IMAGINATION_SEED, STANDARD_K

    official = args.out is None and args.seed == IMAGINATION_SEED and getattr(args, "per_swap", None) is None
    name = f"{args.figure_name}_{name}"
    return (FIGURES if official else out / "figures") / (name if K == STANDARD_K else f"{name}_k{K}")


def seed_imagination(seed):
    """The imagination seed: set right before the first rollout (after the model is loaded)."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def device_name():
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def imagination_text(K, seed, bs):
    return (f"sample: the posterior at the last context frame is one sampled state per episode (r2dreamer obs_step "
            f"rsample); from that same state every branch is rolled out K = {K} times with the prior (a sampled "
            f"categorical latent per step, independent across rollouts); frames are the decoder's mode. Answer per "
            f"question: ball iff p_hat = (rollouts whose frames show a ball) / K >= 1/2 (a tie counts as ball); "
            f"rollout 0 alone = the K = 1 columns. torch.manual_seed({seed}) right after loading the model, then "
            f"batches of {bs} episodes in context-length order")


def main_v2(args):
    import shutil

    import zarr

    from info_gathering.shellgame_score import (N_BOOT, V2_HEADLINE, ShellgameEvalV2, episodes_per_batch,
                                                plot_f1_exact, slot_regions, summarize_v2, v2_reference)

    zarr_path = args.zarr or V2_ZARR
    n_cups = int(zarr.open_group(zarr_path, mode="r").attrs.get("n_cups", 3))
    if args.detector_only:
        ev = ShellgameEvalV2(zarr_path, args.image_size or 64, args.cache_dir)
        px = ev.real_pixels()
        pred, lab = px >= ev.min_pixels, ev.ball_here[ev.episodes]
        ex = (pred & lab).any(1) & ~(pred & ~lab).any(1)
        report = {"store": zarr_path, "n_cups": n_cups, "image_size": ev.data.image_size, "episodes": int(len(pred)),
                  "questions": int(pred.size), "correct": int((pred == lab).sum()),
                  "accuracy": float((pred == lab).mean()), "exact_find": float(ex.mean()),
                  "ball_min_mean_pixels": float(px[lab].min()), "ball_mean_mean_pixels": float(px[lab].mean()),
                  "empty_max_mean_pixels": float(px[~lab].max()), "detector": DETECTOR,
                  "regions_px": slot_regions(ev.data.image_size, ev.cols), "column_bands": [list(c) for c in ev.cols]}
        print(json.dumps(report, indent=1))
        sys.exit(0 if report["accuracy"] == 1.0 else 1)

    K = args.K
    model, state, cfg = load_model(args.checkpoint, args.device, action_dim=n_cups)
    image_size = args.image_size or int(cfg.model.image_size)
    episodes = None
    if args.per_swap is not None:
        import zarr
        n = zarr.open_group(zarr_path, mode="r")["n_swaps"][:]
        rng = np.random.default_rng(args.seed)
        episodes = np.sort(np.concatenate([rng.choice(np.flatnonzero(n == k), min(args.per_swap, int((n == k).sum())),
                                                      replace=False) for k in np.unique(n)]))
    ev = ShellgameEvalV2(zarr_path, image_size, args.cache_dir, episodes=episodes)
    step = int(state["step"])
    tag = args.tag or default_tag("v2_all" if args.per_swap is None else f"v2_per{args.per_swap}", K, args.seed)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parents[1] / "eval_shellgame" / tag
    out.mkdir(parents=True, exist_ok=True)
    bs = episodes_per_batch(args.batch_size, K)

    n_of = ev.n_swaps[ev.episodes]
    n_examples = 5 if args.examples == 8 else args.examples
    picks = []
    for k in (0, 3, 4, 10, 30)[:n_examples]:
        cand = ev.episodes[n_of == k]
        if len(cand):
            picks.append(int(cand[0]))
    seed_imagination(args.seed)
    rows, examples = ev.run(model, K=K, batch_size=bs, example_episodes=picks)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    per_n, buckets = summarize_v2(rows)
    write_csv(out / "per_question.csv", rows)
    table = widen(per_n, "n_swaps", K)
    write_csv(out / "f1_by_swaps.csv", table)
    btable = widen(buckets, "bucket", K)
    write_csv(out / "buckets.csv", btable)
    hl = next(r for r in btable if r["bucket"] == f"{V2_HEADLINE[0]}-{V2_HEADLINE[1]}")
    vote = f"majority of K = {K}" if K > 1 else "K = 1"
    trained = trained_swaps(args, state, n_cups)
    title = (f"DreamerV3 (64 px{'' if n_cups == 3 else f', {n_cups} cups'}), step {step:,}, {vote}: "
             f"{'unseen ' if n_cups == 3 else ''}4–30 swaps F1 {hl['f1']:.3f}, exact find {hl['exact_find']:.3f}")
    words = {3: "three", 5: "five"}.get(n_cups, str(n_cups))
    n_counts = sorted({int(r["n_episodes"]) for r in table})
    counts_txt = ("3, 9, 27, then 64" if n_cups == 3 else
                  ", ".join(str(int(r["n_episodes"])) for r in table if r["n_episodes"] < max(n_counts))
                  + f", then {max(n_counts)}")
    subtitle = ("Per episode the model observes the real frames up to the last swap, then imagines each of the "
                f"{words} single-cup lifts (one per cup) K = {K} times from that one state (sampled latents). A "
                "ball-colour pixel detector looks in the lifted cup's region (mean over the 4 fully raised decoded "
                f"frames, >= 10 pixels at 64 px); p̂ = fraction of the {K} rollouts showing a ball; the answer to 'is "
                "the ball under this cup?' is yes iff p̂ >= 1/2 (a tie counts as yes). Left: F1 on 'yes', pooled over "
                f"the {n_cups} questions of every episode. Right: exact find rate = fraction of episodes where the "
                f"ball's cup is yes and no other cup is. N = {counts_txt} episodes per n ({len(ev.episodes):,}). "
                f"Whiskers: 95% bootstrap over episodes ({N_BOOT:,} resamples; they do not include rollout noise). "
                "Grey open circles: rollout 0 alone (the old K = 1 score). The detector on the real frames scores 1.0 "
                "on both.")
    plot_f1_exact(out / "f1_exact_by_swaps.png", per_n, title, subtitle, K=K, n_cups=n_cups, trained=trained)
    fig = figure_paths(args, out, "eval_v2_f1_exact_by_swaps", K)
    fig.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        shutil.copy(out / f"f1_exact_by_swaps.{ext}", fig.with_suffix(f".{ext}"))
    if examples:
        examples.sort(key=lambda x: x["n_swaps"])
        write_examples_v2(out / "examples.mp4", examples)

    scalars = {f"{src}_{r['bucket']}_{m}": r[f"{pre}{m}"] for src, pre in (("majority", ""), ("k1", "k1_"))
               for r in btable for m in ("f1", "exact_find", "accuracy")}
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()), "step": step, "eval_zarr": zarr_path,
        "design": "eval v2: real context to the last swap frame; 3 single-cup imagined branches per episode",
        "episodes": int(len(ev.episodes)), "questions": len(rows), "image_size": image_size,
        "K": K, "vote": "ball iff p_hat >= 1/2 (2 * count >= K; a tie counts as ball)", "seed": args.seed,
        "episodes_per_batch": bs, "device": device_name(), "n_cups": n_cups, "trained_swaps": trained,
        "peak_vram_allocated_gb": peak_gb,
        "imagination": imagination_text(K, args.seed, bs),
        "detector": {"rule": "mean over the branch's 4 fully shown frames (branch frames 4..7) of ball-coloured "
                             "pixels (min(R, G) - B > threshold, RGB in [0, 1]) inside the lifted cup's region; "
                             "ball if >= min_pixels", "threshold": ev.threshold, "min_pixels": ev.min_pixels,
                     "up": ev.up, "shown": ev.shown, "regions_px": slot_regions(image_size, ev.cols)},
        "bootstrap": {"resamples": N_BOOT, "unit": f"episode (all {n_cups} questions together)",
                      "interval": "percentile 95%", "seed": 0},
        "reference": v2_reference(n_cups), "overall": scalars, "figure": str(fig.with_suffix(".png")),
        "git": git_state(), "checkpoint_git": state["config"].get("git"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\n{len(ev.episodes)} episodes, {len(rows)} questions | step {step} | {vote} | seed {args.seed} | "
          f"{device_name()} | {out}")
    if peak_gb is not None:
        print(f"peak VRAM allocated (imagination and scoring): {peak_gb:.2f} GB")
    print(f"{'n':>3s} {'eps':>4s} {'F1':>6s} {'95% CI':>15s} {'exact':>6s} {'95% CI':>15s} {'acc':>6s} "
          f"{'k1 F1':>6s} {'k1 ex':>6s} {'realF1':>6s}")
    for r in table:
        print(f"{r['n_swaps']:3d} {r['n_episodes']:4d} {r['f1']:6.3f} [{r['f1_lo']:.3f}, {r['f1_hi']:.3f}] "
              f"{r['exact_find']:6.3f} [{r['exact_find_lo']:.3f}, {r['exact_find_hi']:.3f}] {r['accuracy']:6.3f} "
              f"{r['k1_f1']:6.3f} {r['k1_exact_find']:6.3f} {r['real_f1']:6.3f}")
    for r in btable:
        print(f"{r['bucket']:>6s} {r['n_episodes']:5d} F1 {r['f1']:.3f} [{r['f1_lo']:.3f}, {r['f1_hi']:.3f}]  exact "
              f"{r['exact_find']:.3f} [{r['exact_find_lo']:.3f}, {r['exact_find_hi']:.3f}] | K=1: F1 {r['k1_f1']:.3f} "
              f"[{r['k1_f1_lo']:.3f}, {r['k1_f1_hi']:.3f}] exact {r['k1_exact_find']:.3f} [{r['k1_exact_find_lo']:.3f}, "
              f"{r['k1_exact_find_hi']:.3f}] | real F1 {r['real_f1']:.3f}")
    real_all = next(r for r in btable if r["bucket"] == f"0-{int(n_of.max())}")
    if real_all["real_f1"] < 1.0 or real_all["real_exact_find"] < 1.0:
        print("WARNING: the detector is not perfect on the real branch frames")

    if args.wandb != "off":
        import pandas as pd
        import wandb

        run = wandb_run(args, state, tag, summary)
        pre = f"k{K}/eval_v2"
        heads = {f"{pre}/f1_4_30": hl["f1"], f"{pre}/exact_find_4_30": hl["exact_find"],
                 f"{pre}/k1_f1_4_30": hl["k1_f1"], f"{pre}/k1_exact_find_4_30": hl["k1_exact_find"]}
        small = [{k: r[k] for k in ("bucket", "n_episodes", "f1", "f1_lo", "f1_hi", "exact_find", "exact_find_lo",
                                    "exact_find_hi", "k1_f1", "k1_exact_find")} for r in btable]
        run.log({f"{pre}/f1_exact_by_swaps": wandb.Image(str(out / "f1_exact_by_swaps.png")),
                 f"{pre}/buckets": wandb.Table(dataframe=pd.DataFrame(small)), **heads})
        for k, v in heads.items():
            run.summary[k] = v
        run.summary[f"{pre}/step"] = step
        run.finish()
        print(f"wandb: logged {pre}/f1_exact_by_swaps, {pre}/buckets, {', '.join(heads)} to run {run.id}")



def trained_swaps(args, state, n_cups):
    """(lo, hi) swap counts to shade as trained in the --v2 figure, or None. --trained-swaps 'lo-hi' / 'none'; else
    0-3 for 3 cups, and for 5 cups the k of a data/shellgame5_train_k<k>.zarr named in the checkpoint's config."""
    import re

    if args.trained_swaps:
        if args.trained_swaps == "none":
            return None
        lo, hi = (int(v) for v in args.trained_swaps.split("-"))
        return lo, hi
    if n_cups == 3:
        return 0, 3
    found = set(re.findall(r"shellgame5_train_k(\d+)", json.dumps(state.get("config", {}), default=str)))
    if len(found) == 1:
        k = int(found.pop())
        return k, k
    return None


# ================================================================ fit3 and inference

def wandb_run(args, state, tag, summary):
    import wandb

    wcfg = state["config"].get("wandb", {})
    kwargs = dict(project=wcfg.get("project", "info-gathering-wm"), entity=wcfg.get("entity"))
    run_id = args.wandb_id or state.get("wandb_run_id")
    if args.wandb == "resume" and run_id:
        return wandb.init(id=run_id, resume="allow", **kwargs)
    return wandb.init(job_type="eval", name=f"eval_shellgame/{tag}", group=wcfg.get("group"), config=summary, **kwargs)


def write_csv_union(path, records):
    """CSV with the union of the records' keys (rows of different variants carry different label columns)."""
    import csv

    keys = []
    for r in records:
        keys += [k for k in r if k not in keys]
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(records)


def write_examples_branches(path, examples, fps=10, scale=3, hold=10):
    """Per episode: the real context in every cell, then imagined (top row) above real (bottom row) for each branch,
    with the detector's verdict (and p_hat over the K rollouts) at the scored frames. Branch count per episode
    may be 2 (inference B) or 3."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    sys.path.insert(0, str(ROOT / "scripts"))
    from figure_style import HIGHLIGHT

    if not examples:
        return None
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/urw-base35/P052-Roman.otf", 14)
    except OSError:
        font = ImageFont.load_default()
    names = ("left", "middle", "right")
    h = examples[0]["real"].shape[-3]
    cell, top, gap, label = h * scale, 70, 4, 34
    W = 3 * cell + 4 * gap
    H = top + 2 * (label + cell) + 3 * gap
    out = []

    def frame(header, cells, verdicts=None):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for i, line in enumerate(header):
            d.text((gap, 4 + 16 * i), line, fill=(0, 0, 0), font=font)
        for r in range(2):
            for c, (im, txt) in enumerate(cells[r]):
                x, y = gap + c * (cell + gap), top + r * (label + cell + gap)
                colour, second = (0, 0, 0), ""
                if verdicts is not None:
                    v, extra = verdicts[r][c]
                    second = f"{'ball' if v else 'empty'}{extra}"
                    colour = HIGHLIGHT if v else "#6b6b6b"
                d.text((x, y + 1), txt, fill=colour, font=font)
                d.text((x, y + 16), second, fill=colour, font=font)
                img.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (x, y + label))
        return np.asarray(img)

    for ex in examples:
        lab, slots = ex["labels"], ex["slots"]
        nb = len(slots)
        head = [f"{ex['variant']} episode {ex['episode']}: {ex['n_swaps']} swaps; ball starts {names[lab['ball_start']]}, "
                f"ends {names[lab['final_slot']]}",
                f"empty start lift: {names[lab['elim_start_slot']]} (after the swaps: {names[lab['elim_slot']]})"]
        if ex["variant"] == "B":
            head.append(f"real end lift: {names[lab['end_slot']]}, "
                        f"{'shows the ball (seen)' if lab['end_ball'] else 'empty (inferred)'}")
        for t, f in enumerate(ex["context"]):
            out.append(frame(head, [[(f, f"real context t={t}")] * nb] * 2))
        up, shown = ex["up"], ex["shown"]
        L = ex["real"].shape[1]
        for j in list(range(L)) + [up + shown - 1] * hold:
            cells = [[(ex["imagined"][b, 0, j], f"imagined {names[s]}") for b, s in enumerate(slots)],
                     [(ex["real"][b, j], f"real {names[s]}") for b, s in enumerate(slots)]]
            v = None
            if up <= j < up + shown:
                v = [[(ex["imagined_ball"][b], f" (rollout 0); p = {ex['p_hat'][b]:.2f} over {ex['K']}")
                      for b in range(nb)],
                     [(ex["real_ball"][b], "") for b in range(nb)]]
            out.append(frame(head + [f"branch frame {j}" + (" (scored)" if v is not None else "")], cells, v))
        out += [np.full_like(out[-1], 255)] * 3
    imageio.mimwrite(path, out, fps=fps, macro_block_size=1)
    return path


def v2_reference(run_dir, K):
    """Eval v2 scored with the same K, from <run>/eval_shellgame/v2_all_k<K>/ (the official seed): its n = 3 row and
    0-3 bucket (majority of K), and the 0-3 bucket of rollout 0 alone (K = 1 columns)."""
    import pandas as pd

    v2 = Path(run_dir) / "eval_shellgame" / default_tag("v2_all", K, __import__(
        "info_gathering.shellgame_score", fromlist=["IMAGINATION_SEED"]).IMAGINATION_SEED)
    if not (v2 / "buckets.csv").exists():
        raise SystemExit(f"{v2} is missing: run eval v2 with --K {K} first (scripts/eval_shellgame.py --v2 --K {K})")
    by_n = pd.read_csv(v2 / "f1_by_swaps.csv").set_index("n_swaps")
    b = pd.read_csv(v2 / "buckets.csv").set_index("bucket")
    n3 = by_n.loc[3].to_dict() | {"n_episodes": int(by_n.loc[3, "n_episodes"])}
    b03 = b.loc["0-3"].to_dict() | {"n_episodes": int(b.loc["0-3", "n_episodes"])}
    k1 = {c: b03[f"k1_{c}"] for c in ("exact_find", "exact_find_lo", "exact_find_hi", "f1", "f1_lo", "f1_hi")}
    return n3, b03, k1 | {"n_episodes": b03["n_episodes"]}


def main_fit3(args):
    import shutil

    from info_gathering.shellgame_score import (N_BOOT, ShellgameEvalV2, episodes_per_batch, plot_fit3,
                                                summarize_fit3)

    K = args.K
    zarr_path = args.zarr or FIT3_ZARR
    model, state, cfg = load_model(args.checkpoint, args.device)
    image_size = args.image_size or int(cfg.model.image_size)
    ev = ShellgameEvalV2(zarr_path, image_size, args.cache_dir)
    step = int(state["step"])
    run_dir = Path(args.checkpoint).resolve().parents[1]
    tag = args.tag or default_tag("fit3", K, args.seed)
    out = Path(args.out) if args.out else run_dir / "eval_shellgame" / tag
    out.mkdir(parents=True, exist_ok=True)
    bs = episodes_per_batch(args.batch_size, K)
    picks = [0, 1, 2, 3]                       # pairs 0 and 1, each with the lift-all and the single start
    seed_imagination(args.seed)
    rows, examples = ev.run(model, K=K, batch_size=bs, example_episodes=picks)
    by_start = summarize_fit3(rows)
    write_csv(out / "per_question.csv", rows)
    table = widen(by_start, "start", K)
    write_csv(out / "by_start.csv", table)
    v2_n3, v2_03, _ = v2_reference(run_dir, K)
    figs = plot_fit3(figure_paths(args, out, "fit3", K), by_start, v2_n3, v2_03, step, K)
    shutil.copy(figs[0], out / "fit3.png")
    if examples:
        write_examples_v2(out / "examples.mp4", sorted(examples, key=lambda x: x["episode"]))
    head = next(r for r in table if r["start"] == "all starts")
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()), "step": step, "store": zarr_path,
        "design": "fit3: eval v2's protocol (real context to the last swap; 3 single-cup imagined branches, K rollouts "
                  "each, majority vote) on every (ball_start, 3-swap sequence) pair x both revealing starts = 162 "
                  "training prefixes",
        "episodes": int(len(ev.episodes)), "questions": len(rows), "image_size": image_size,
        "K": K, "vote": "ball iff p_hat >= 1/2 (2 * count >= K; a tie counts as ball)", "seed": args.seed,
        "episodes_per_batch": bs, "device": device_name(), "n_cups": n_cups, "trained_swaps": trained,
        "peak_vram_allocated_gb": peak_gb, "imagination": imagination_text(K, args.seed, bs),
        "detector": {"threshold": ev.threshold, "min_pixels": ev.min_pixels, "up": ev.up, "shown": ev.shown},
        "bootstrap": {"resamples": N_BOOT, "unit": "episode", "interval": "percentile 95%", "seed": 0},
        "by_start": table, "eval_v2_reference": {"n3": v2_n3, "0-3": v2_03},
        "figures": [str(f) for f in figs],
        "git": git_state(), "checkpoint_git": state["config"].get("git"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nfit3: {len(ev.episodes)} episodes, {len(rows)} questions | step {step} | K {K} | seed {args.seed} | "
          f"{device_name()} | {out}")
    if torch.cuda.is_available():
        print(f"peak VRAM allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    for r in table:
        print(f"{r['start']:>10s} N={r['n_episodes']:3d} F1 {r['f1']:.3f} [{r['f1_lo']:.3f}, {r['f1_hi']:.3f}]  exact "
              f"{r['exact_find']:.3f} [{r['exact_find_lo']:.3f}, {r['exact_find_hi']:.3f}] | K=1: F1 {r['k1_f1']:.3f} "
              f"[{r['k1_f1_lo']:.3f}, {r['k1_f1_hi']:.3f}] exact {r['k1_exact_find']:.3f} [{r['k1_exact_find_lo']:.3f}, "
              f"{r['k1_exact_find_hi']:.3f}] | real F1 {r['real_f1']:.3f}")
    if args.wandb != "off":
        import pandas as pd
        import wandb

        run = wandb_run(args, state, tag, summary)
        pre = f"k{K}/fit3"
        heads = {f"{pre}/exact_find": head["exact_find"], f"{pre}/f1": head["f1"],
                 f"{pre}/k1_exact_find": head["k1_exact_find"], f"{pre}/k1_f1": head["k1_f1"]}
        small = [{k: r[k] for k in ("start", "n_episodes", "f1", "f1_lo", "f1_hi", "exact_find", "exact_find_lo",
                                    "exact_find_hi", "k1_f1", "k1_exact_find")} for r in table]
        run.log({f"{pre}/figure": wandb.Image(str(figs[0])), f"{pre}/summary": wandb.Table(dataframe=pd.DataFrame(small)),
                 **heads})
        for k, v in heads.items():
            run.summary[k] = v
        run.summary[f"{pre}/step"] = step
        run.finish()
        print(f"wandb: logged {pre}/figure, {pre}/summary, {', '.join(heads)} to run {run.id}")


def main_infer(args):
    import shutil

    from info_gathering.shellgame_score import (BRIER_REFERENCE, N_BOOT, ShellgameInfer, episodes_per_batch,
                                                plot_infer_a, plot_infer_b, summarize_infer_a, summarize_infer_b)

    K = args.K
    zarr_path = args.zarr or INFER_ZARR
    model, state, cfg = load_model(args.checkpoint, args.device)
    image_size = args.image_size or int(cfg.model.image_size)
    step = int(state["step"])
    run_dir = Path(args.checkpoint).resolve().parents[1]
    tag = args.tag or default_tag("infer", K, args.seed)
    out = Path(args.out) if args.out else run_dir / "eval_shellgame" / tag
    out.mkdir(parents=True, exist_ok=True)
    bs = episodes_per_batch(args.batch_size, K)

    ev_a = ShellgameInfer(zarr_path, "A", image_size, args.cache_dir)
    ev_b = ShellgameInfer(zarr_path, "B", image_size, args.cache_dir)
    pick_a = [int(ev_a.episodes[ev_a.n_swaps == n][0]) for n in (0, 3)]
    case = ev_b.labels["case"]
    pick_b = [int(ev_b.episodes[(ev_b.n_swaps == n) & (case == c)][0]) for n in (1, 3) for c in (0, 1)]
    seed_imagination(args.seed)
    rows_a, ex_a = ev_a.run(model, K=K, batch_size=bs, example_episodes=pick_a)
    rows_b, ex_b = ev_b.run(model, K=K, batch_size=bs, example_episodes=pick_b)

    a_table = summarize_infer_a(rows_a)
    b_table = summarize_infer_b(rows_b)
    write_csv_union(out / "per_question.csv", rows_a + rows_b)
    write_csv_union(out / "a_by_n.csv", a_table)
    write_csv_union(out / "b_by_n_case.csv", b_table)
    _, v2_03, v2_03_k1 = v2_reference(run_dir, K)
    fa = plot_infer_a(figure_paths(args, out, "infer_a", K), a_table, step, K)
    fb = plot_infer_b(figure_paths(args, out, "infer_b", K), b_table,
                      {"majority of K": v2_03, "K=1 (sample 0)": v2_03_k1}, step, K)
    shutil.copy(fa[0], out / "infer_a.png")
    shutil.copy(fb[0], out / "infer_b.png")
    for x in ex_a + ex_b:
        x["K"] = K
    write_examples_branches(out / "examples.mp4", sorted(ex_b, key=lambda x: (x["n_swaps"], x["labels"]["case"])))
    write_examples_branches(out / "examples_a.mp4", sorted(ex_a, key=lambda x: x["n_swaps"]))

    a_pool = next(r for r in a_table if r["source"] == "model (imagined)" and "-" in r["n_swaps"])
    b_pool = {(r["vote"], r["case"]): r for r in b_table if "-" in r["n_swaps"]}
    maj, k1 = "majority of K", "K=1 (sample 0)"
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()), "step": step, "store": zarr_path,
        "design": {"A": "empty one-cup start lift, n = 0..3 swaps; context to the last swap; 3 single-cup branches, "
                        "K rollouts each; p_hat vs the ideal belief (0 eliminated, 1/2 others)",
                   "B": "A's context + one real end lift of a cup != eliminated; 2 branches (cups not yet lifted); "
                        "majority of K (the standard) and K = 1 (sample 0); exact find by case (inferred / seen)"},
        "episodes": {"A": int(len(ev_a.episodes)), "B": int(len(ev_b.episodes))},
        "questions": {"A": len(rows_a), "B": len(rows_b)}, "image_size": image_size,
        "imagination": imagination_text(K, args.seed, bs) + " (A, then B)",
        "K": K, "vote": "ball iff p_hat >= 1/2 (2 * count >= K; a tie counts as ball)", "seed": args.seed,
        "episodes_per_batch": bs, "device": device_name(), "n_cups": n_cups, "trained_swaps": trained,
        "peak_vram_allocated_gb": peak_gb,
        "detector": {"threshold": ev_a.threshold, "min_pixels": ev_a.min_pixels, "up": ev_a.up, "shown": ev_a.shown},
        "bootstrap": {"resamples": N_BOOT, "unit": "episode", "interval": "percentile 95%", "seed": 0},
        "brier_reference": BRIER_REFERENCE,
        "headline": {"infer_a_brier": a_pool["brier"], "infer_a_brier_ci": [a_pool["brier_lo"], a_pool["brier_hi"]],
                     "infer_b_inferred_exact_find_majority": b_pool[(maj, "inferred")]["exact_find"],
                     "infer_b_seen_exact_find_majority": b_pool[(maj, "seen")]["exact_find"],
                     "infer_b_inferred_exact_find_k1": b_pool[(k1, "inferred")]["exact_find"],
                     "infer_b_seen_exact_find_k1": b_pool[(k1, "seen")]["exact_find"]},
        "a_by_n": a_table, "b_by_n_case": b_table, "eval_v2_control_0_3": {"majority": v2_03, "k1": v2_03_k1},
        "figures": [str(f) for f in fa + fb],
        "git": git_state(), "checkpoint_git": state["config"].get("git"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    print(f"\ninference | step {step} | K {K} | seed {args.seed} | {device_name()} | {out}")
    if torch.cuda.is_available():
        print(f"peak VRAM allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("A: mean p_hat by role and Brier vs the ideal belief")
    for r in a_table:
        print(f"  n={r['n_swaps']:>4s} {r['source']:>22s} N={r['n_episodes']:3d} elim {r['p_eliminated']:.3f} "
              f"ball {r['p_ball']:.3f} other {r['p_other']:.3f} Brier {r['brier']:.4f} [{r['brier_lo']:.4f}, "
              f"{r['brier_hi']:.4f}]")
    print("B: exact find / F1 / accuracy")
    for r in b_table:
        print(f"  {r['vote']:>18s} {r['case']:>8s} n={r['n_swaps']:>4s} N={r['n_episodes']:3d} exact {r['exact_find']:.3f} "
              f"[{r['exact_find_lo']:.3f}, {r['exact_find_hi']:.3f}] F1 {r['f1']:.3f} acc {r['accuracy']:.3f}")
    if args.wandb != "off":
        import pandas as pd
        import wandb

        run = wandb_run(args, state, tag, summary)
        pre = f"k{K}/infer"
        heads = {f"{pre}/a_brier": a_pool["brier"],
                 f"{pre}/b_inferred_exact_find": b_pool[(maj, "inferred")]["exact_find"],
                 f"{pre}/b_seen_exact_find": b_pool[(maj, "seen")]["exact_find"],
                 f"{pre}/k1_b_inferred_exact_find": b_pool[(k1, "inferred")]["exact_find"],
                 f"{pre}/k1_b_seen_exact_find": b_pool[(k1, "seen")]["exact_find"]}
        a_small = [{k: r[k] for k in ("n_swaps", "source", "n_episodes", "p_eliminated", "p_ball", "p_other", "brier",
                                      "brier_lo", "brier_hi")} for r in a_table]
        b_small = [{k: r[k] for k in ("vote", "case", "n_swaps", "n_episodes", "exact_find", "exact_find_lo",
                                      "exact_find_hi", "f1", "accuracy")} for r in b_table if "-" in r["n_swaps"]]
        run.log({f"{pre}/a_figure": wandb.Image(str(fa[0])), f"{pre}/b_figure": wandb.Image(str(fb[0])),
                 f"{pre}/a_summary": wandb.Table(dataframe=pd.DataFrame(a_small)),
                 f"{pre}/b_summary": wandb.Table(dataframe=pd.DataFrame(b_small)), **heads})
        for k, v in heads.items():
            run.summary[k] = v
        run.summary[f"{pre}/step"] = step
        run.finish()
        print(f"wandb: logged {pre}/a_figure, {pre}/b_figure, {pre}/a_summary, {pre}/b_summary, {', '.join(heads)} "
              f"to run {run.id}")



if __name__ == "__main__":
    main()

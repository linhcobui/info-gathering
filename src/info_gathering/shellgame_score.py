"""Shell-game score (docs/SHELLGAME_DATA.md section 5): F1 on "ball under the lifted cup" at each end lift.

For every eval episode the frozen world model observes the real frames up to the frame before the first
end-lift onset, then imagines the rest from the logged actions alone, through every end lift. The imagined
latents are decoded, and a frozen ball-colour pixel detector looks for the ball in the lifted slot's image
region at the lift's fully-shown frames. The label is `lifts/ball_here`.

Detector (the frozen classifier): yellowness = min(R, G) - B, as in info_gathering.ball_detector. A pixel is
ball-coloured when yellowness > `threshold`; a lift says "ball" when the mean count of ball-coloured pixels
inside the lifted slot's region, over the lift's `shown` frames, is >= `min_pixels`. Regions are fixed
column bands (one per slot) inside a row band around the floor, in fractions of the image so they scale
with resolution. On the real 64 px frames the ball covers >= 52 pixels per shown frame and empty lifts
have none (the red cups and the blue floor score <= 0), so the detector is validated by scoring the real
frames themselves (`gt` source), which must give F1 = 1.

Primary score: the first end lift. Also: all end lifts. Both by swap count 0..30.
"""
import csv
from pathlib import Path

import numpy as np
import torch
import zarr

from .dataset_shellgame import ShellgameEpisodes

# slot regions as fractions of the image: column bands split halfway between the slots' ball centres
# (64 px: balls at columns 11-19, 28-35, 44-52 -> bands [0, 24), [24, 40), [40, 64)), rows around the floor.
# These are the 3-cup bands. An n-cup store carries its own bands in attrs['detector_slot_cols'] (the boundaries
# halfway between slots projected through its camera, shellgame.slot_column_fracs); store_slot_cols() reads them.
SLOT_COLS = ((0.0, 0.375), (0.375, 0.625), (0.625, 1.0))
ROWS = (0.25, 0.75)
DETECTOR = {"threshold": 0.15, "min_pixels": 10.0}
TRAINED_SWAPS = (0, 3)


def store_slot_cols(attrs):
    """The detector's column bands for a store: attrs['detector_slot_cols'] if present (n-cup stores), else SLOT_COLS
    (the 3-cup stores). Checked against attrs['n_cups'] (default 3)."""
    cols = attrs.get("detector_slot_cols")
    cols = SLOT_COLS if cols is None else tuple(tuple(float(v) for v in c) for c in cols)
    n = int(attrs.get("n_cups", 3))
    if len(cols) != n:
        raise ValueError(f"{len(cols)} detector column bands for a {n}-cup store")
    return cols


def slot_regions(size, cols=SLOT_COLS):
    """[(r0, r1, c0, c1)] per slot, in pixels."""
    r0, r1 = (int(round(f * size)) for f in ROWS)
    return [(r0, r1, int(round(a * size)), int(round(b * size))) for a, b in cols]


def slot_ball_pixels(frames, slot, threshold=DETECTOR["threshold"], cols=SLOT_COLS):
    """Ball-coloured pixels inside `slot`'s region: frames (..., H, W, 3) float in [0, 1] -> (...)."""
    r0, r1, c0, c1 = slot_regions(frames.shape[-2], cols)[int(slot)]
    region = frames[..., r0:r1, c0:c1, :]
    yellow = torch.minimum(region[..., 0], region[..., 1]) - region[..., 2]
    return (yellow > threshold).flatten(-2).sum(-1)


def lift_frame_counts(lifts, starts, action):
    """(up, shown) frames of an end lift, read off the actions.

    The lift action is held for the whole rise and the shown hold (spec: 4 up + 4 shown), so its run length
    R is up + shown; the shown frames are the last R // 2 of the run (the cup is fully up for all of them).
    The store's own config is not trusted for this: it also carries memtest0's unrelated lift_*_frames keys.
    """
    runs = set()
    for e, o, slot in zip(lifts["episode"], lifts["onset"], lifts["slot"]):
        a = action[starts[e] + o:, slot]
        runs.add(int(np.argmin(a)) if not a.all() else len(a))
    if len(runs) != 1:
        raise ValueError(f"end-lift actions are held for different numbers of frames: {sorted(runs)}")
    R = runs.pop()
    return R - R // 2, R // 2


def load_lifts(zarr_path, starts, lengths, action):
    """lifts/ as a dict of int arrays with a within-episode `onset` (validated against the actions)."""
    z = zarr.open_group(str(zarr_path), mode="r")
    g = z["lifts"]
    lifts = {k: g[k][:].astype(np.int64) for k in ("episode", "k", "slot", "onset_frame", "ball_here")}
    e, raw = lifts["episode"], lifts["onset_frame"]

    def valid(onset):
        inside = (onset >= 1) & (onset < lengths[e])
        if not inside.all():
            return False
        frame = starts[e] + onset
        hot = action[frame].astype(bool)
        want = np.zeros_like(hot)
        want[np.arange(len(e)), lifts["slot"]] = True
        return bool((hot == want).all() and (action[frame - 1].sum(-1) == 0).all())

    # onset_frame may be stored within the episode or as a flat frame index; accept whichever matches the actions
    for onset in (raw, raw - starts[e]):
        if valid(onset):
            lifts["onset"] = onset
            break
    else:
        raise ValueError(f"{zarr_path}: lifts/onset_frame does not point at the lift actions, read either way")
    if not set(np.unique(lifts["k"])) <= {1, 2, 3}:
        raise ValueError("lifts/k must be 1..3")
    return lifts


class ShellgameEval:
    """Eval episodes of a store (all, or `per_swap` per swap count with a fixed seed) and their lifts."""

    def __init__(self, zarr_path, image_size=64, cache_dir="data/cache", per_swap=None, seed=0,
                 threshold=DETECTOR["threshold"], min_pixels=DETECTOR["min_pixels"]):
        self.zarr_path = str(zarr_path)
        self.data = ShellgameEpisodes(zarr_path, image_size, cache_dir)
        d = self.data
        lifts = load_lifts(zarr_path, d.starts, d.lengths, d.action)
        self.up, self.shown = lift_frame_counts(lifts, d.starts, d.action)
        episodes = np.arange(len(d.lengths))
        if per_swap is not None:
            rng = np.random.default_rng(seed)
            episodes = np.sort(np.concatenate([
                rng.choice(np.flatnonzero(d.n_swaps == n), min(int(per_swap), int((d.n_swaps == n).sum())),
                           replace=False) for n in np.unique(d.n_swaps)]))
        keep = np.isin(lifts["episode"], episodes)
        self.lifts = {k: v[keep] for k, v in lifts.items()}
        self.episodes = episodes
        self.threshold, self.min_pixels = float(threshold), float(min_pixels)
        first = {int(e): int(o) for e, o, k in zip(self.lifts["episode"], self.lifts["onset"], self.lifts["k"]) if k == 1}
        self.first_onset = np.array([first[int(e)] for e in episodes])
        last_shown = {}
        for e, o in zip(self.lifts["episode"], self.lifts["onset"]):
            last_shown[int(e)] = max(last_shown.get(int(e), 0), int(o) + self.up + self.shown)
        self.end = np.array([min(last_shown[int(e)], int(d.lengths[e])) for e in episodes])

    def groups(self, batch_size):
        """Episodes sharing (first onset, end), so one batch has one context length and one horizon."""
        keys = sorted(set(zip(self.first_onset.tolist(), self.end.tolist())))
        for onset, end in keys:
            members = self.episodes[(self.first_onset == onset) & (self.end == end)]
            for i in range(0, len(members), batch_size):
                yield int(onset), int(end), members[i:i + batch_size]

    def batch(self, episodes, end, device):
        d = self.data
        image = np.stack([d.rgb[d.starts[e]:d.starts[e] + end] for e in episodes])
        action = np.stack([d.action[d.starts[e]:d.starts[e] + end] for e in episodes])
        prev_action = np.zeros_like(action)
        prev_action[:, 1:] = action[:, :-1]
        is_first = np.zeros(action.shape[:2], dtype=bool)
        is_first[:, 0] = True
        return {"image": torch.from_numpy(image).to(device), "prev_action": torch.from_numpy(prev_action).to(device),
                "is_first": torch.from_numpy(is_first).to(device)}

    @torch.no_grad()
    def run(self, model, batch_size=64, keep_frames=0):
        """Score every lift. Returns (rows, examples): one row per lift; up to `keep_frames` example strips."""
        device = model.device
        rows, examples = [], []
        by_episode = {}
        for i, e in enumerate(self.lifts["episode"]):
            by_episode.setdefault(int(e), []).append(i)
        for onset, end, members in self.groups(batch_size):
            batch = self.batch(members, end, device)
            # the frames before the first end-lift onset are real; everything from the onset on is imagined
            post = model.observe({k: v[:, :onset] for k, v in batch.items()})
            imag = model.imagine(post, batch["prev_action"][:, onset:end])
            imagined = model.render(imag)                      # (B, end - onset, H, W, 3) in [0, 1]
            real = batch["image"][:, onset:end].float() / 255.0
            for b, e in enumerate(members):
                for i in by_episode[int(e)]:
                    o, slot = int(self.lifts["onset"][i]), int(self.lifts["slot"][i])
                    shown = slice(o + self.up - onset, o + self.up + self.shown - onset)
                    px = {name: slot_ball_pixels(src[b, shown], slot, self.threshold).float().mean().item()
                          for name, src in (("imagined", imagined), ("gt", real))}
                    rows.append({
                        "episode": int(e), "n_swaps": int(self.data.n_swaps[e]), "k": int(self.lifts["k"][i]),
                        "slot": slot, "onset": o, "context": onset, "label": bool(self.lifts["ball_here"][i]),
                        "imagined_pixels": px["imagined"], "gt_pixels": px["gt"],
                        "imagined_ball": px["imagined"] >= self.min_pixels, "gt_ball": px["gt"] >= self.min_pixels,
                        "imagined_mse": float((imagined[b] - real[b]).pow(2).mean()),
                    })
                if len(examples) < keep_frames:
                    examples.append({"episode": int(e), "n_swaps": int(self.data.n_swaps[e]), "context": onset,
                                     "real": (real[b] * 255).byte().cpu().numpy(),
                                     "imagined": (imagined[b] * 255).byte().cpu().numpy()})
        return rows, examples


def summarize(rows):
    """F1 (and the confusion counts) by swap count for the first lift and all lifts, real and imagined frames."""
    from world_model.utils.classification import binary_metrics

    table, overall = [], {}
    for n in sorted({r["n_swaps"] for r in rows}):
        line = {"n_swaps": n}
        for scope, keep in (("first", lambda r: r["k"] == 1), ("all", lambda r: True)):
            sel = [r for r in rows if r["n_swaps"] == n and keep(r)]
            for src in ("imagined", "gt"):
                m = binary_metrics([r[f"{src}_ball"] for r in sel], [r["label"] for r in sel])
                for key in ("f1", "precision", "recall", "accuracy", "mcc", "n", "tp", "fp", "tn", "fn"):
                    line[f"{scope}_{src}_{key}"] = m[key]
        table.append(line)
    lo, hi = TRAINED_SWAPS
    for scope, keep in (("first", lambda r: r["k"] == 1), ("all", lambda r: True)):
        for src in ("imagined", "gt"):
            for part, inside in (("overall", lambda n: True), ("seen", lambda n: lo <= n <= hi),
                                 ("unseen", lambda n: n > hi)):
                sel = [r for r in rows if keep(r) and inside(r["n_swaps"])]
                if sel:
                    m = binary_metrics([r[f"{src}_ball"] for r in sel], [r["label"] for r in sel])
                    overall[f"{scope}_{src}_{part}_f1"] = m["f1"]
                    overall[f"{scope}_{src}_{part}_accuracy"] = m["accuracy"]
    return table, overall


def write_csv(path, records):
    records = list(records)
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_f1_by_swaps(path, table, title):
    """F1 score against swap count: first end lift (primary) and all end lifts, training range shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, second, muted, grid, axis = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    blue, orange = "#2a78d6", "#eb6834"
    n = [r["n_swaps"] for r in table]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    lo, hi = TRAINED_SWAPS
    ax.axvspan(lo - 0.5, hi + 0.5, color=grid, alpha=0.6, zorder=0, linewidth=0)
    ax.text(lo - 0.3, 1.09, "trained on 0-3 swaps", ha="left", va="top", color=muted, fontsize=9)
    for key, colour, label in (("first_imagined_f1", blue, "first end lift"), ("all_imagined_f1", orange, "all end lifts")):
        y = [r[key] for r in table]
        ax.plot(n, y, color=colour, linewidth=2, marker="o", markersize=4.5, label=label, zorder=3)
    ax.set_xlim(min(n) - 0.7, max(n) + 0.7)
    ax.set_ylim(-0.02, 1.12)
    ax.set_xlabel("swaps in the episode", color=second, fontsize=10)
    ax.set_ylabel("F1 score (ball = yes)", color=second, fontsize=10)
    ax.set_title(title, color=ink, fontsize=12, loc="left", pad=10)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=grid, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis)
    ax.tick_params(colors=muted, length=0, labelsize=9)
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=second, ncol=2)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)
    return path


def periodic_eval_fn(zarr_path, image_size=64, cache_dir="data/cache", per_swap=8, seed=0, batch_size=64):
    """A cheap in-training eval: fixed `per_swap` episodes per swap count. Returns fn(model) -> (scalars, table)."""
    evaluator = ShellgameEval(zarr_path, image_size, cache_dir, per_swap=per_swap, seed=seed)

    def fn(model):
        was_training = model.training
        model.eval()
        rows, _ = evaluator.run(model, batch_size=batch_size)
        model.train(was_training)
        table, overall = summarize(rows)
        scalars = {f"shellgame_eval/{k}": v for k, v in overall.items()}
        for r in table:
            scalars[f"shellgame_eval_by_n/first_f1_n{r['n_swaps']:02d}"] = r["first_imagined_f1"]
            scalars[f"shellgame_eval_by_n/all_f1_n{r['n_swaps']:02d}"] = r["all_imagined_f1"]
        return scalars, table

    fn.evaluator = evaluator
    return fn


# ================================================================ eval v2 (docs/SHELLGAME_DATA.md sections 3 and 5)
#
# Store: data/shellgame_eval_v2.zarr. Per episode the model observes the real context (settle, start lift, start
# lower, every swap; it ends on the last swap frame) and, from that one state, imagines three branches, one per cup:
# lift that cup ([1,0,0] / [0,1,0] / [0,0,1]) for 8 frames, then [0,0,0] for 4, exactly a training end lift. Each
# branch is one yes/no question, "is the ball under this cup?", answered by the detector above on the branch's fully
# shown frames (4..7). Exactly one of the three answers is yes.
#
#   F1 (primary)      F1 on "yes", pooled over every question (3 per episode). Always-yes scores exactly 0.5.
#   exact find rate   per episode: the ball's branch shows the ball and neither other branch shows one.
#                     A memoryless model that draws one ball under a random cup scores 1/3.
#   accuracy          per question (always-no scores 2/3); CSV only.
#   95% CIs           percentile bootstrap over EPISODES (each resample keeps an episode's 3 questions together).

V2_BUCKETS = ((0, 3), (4, 10), (11, 20), (21, 30))
V2_HEADLINE = (4, 30)
V2_REFERENCE = {"f1": 0.5, "exact_find": 1 / 3, "accuracy": 2 / 3}


def v2_reference(n_cups=3):
    """References with n questions per episode (one yes): always yes F1 = 2 / (n + 1); one random ball exact find
    = 1 / n; always no accuracy = (n - 1) / n. n = 3 gives V2_REFERENCE."""
    n = int(n_cups)
    return {"f1": 2 / (n + 1), "exact_find": 1 / n, "accuracy": (n - 1) / n}
N_BOOT, BOOT_SEED = 2000, 0


RENDER_CHUNK = 128                 # rollouts per decoder call (128 x 12 frames): fits an 8 GB GPU


def render_chunked(model, latents, chunk=RENDER_CHUNK):
    """model.render over the leading (rollout) axis in chunks: the decoder is deterministic (its mode), so the frames
    equal one big call; only peak memory changes."""
    n = latents.batch_size[0]
    return torch.cat([model.render(latents[i:i + chunk]) for i in range(0, n, chunk)], dim=0)


def branch_lift_frames(branch_action):
    """(up, shown) of the branches' lift, read off branch actions (E, n, L, n) (one branch per cup), which are
    validated: branch s holds the one-hot of s for R frames from frame 0, then zeros; up = R - R // 2, shown = R // 2."""
    a = np.asarray(branch_action).astype(bool)
    E, S, L, A = a.shape
    if S != A:
        raise ValueError(f"expected one branch per cup ({A}), got {S}")
    runs = set()
    for s in range(S):
        hot = a[:, s, :, s]
        R = int(np.argmin(hot[0])) if not hot[0].all() else L
        want = np.zeros((L, A), bool)
        want[:R, s] = True
        if not (a[:, s] == want).all():
            raise ValueError(f"branch {s}: actions are not one-hot of slot {s} for {R} frames then no-ops")
        runs.add(R)
    if len(runs) != 1:
        raise ValueError(f"branches hold their lift for different numbers of frames: {sorted(runs)}")
    R = runs.pop()
    return R - R // 2, R // 2


def branch_prev_actions(last_context_action, branch_action):
    """The action leading into each branch frame: prev[0] = the last context frame's action (a no-op),
    prev[j] = branch_action[j - 1]. Shapes (..., A), (..., L, A) -> (..., L, A)."""
    return torch.cat([last_context_action.unsqueeze(-2), branch_action[..., :-1, :]], dim=-2)


# ---------------------------------------------------------------- the standard score: majority of K = 16 rollouts
#
# Every shell-game eval (v2, fit3, inference; docs/SHELLGAME_DATA.md section 5) imagines each question's branch
# K = 16 times from the same posterior state (one posterior sample per episode at the last context frame; then
# independent sampled prior rollouts). p_hat = fraction of the K rollouts in which the detector sees a ball. The
# model's answer is "ball" iff p_hat >= 1/2: a tie (8 of 16) counts as ball, as inference B always did. Rollout 0
# alone is the old K = 1 score, kept in every CSV as the `sample0` / `k1_*` columns. The imagination seed is
# torch.manual_seed(IMAGINATION_SEED) right before the first rollout (after the model is loaded); batches of
# episodes_per_batch(...) episodes in context-length order.

STANDARD_K = 16
IMAGINATION_SEED = 0


def majority_vote(ball):
    """(..., K) per-rollout verdicts -> (...) bool: ball iff at least half of the K rollouts show one
    (2 * count >= K, so a tie counts as ball; with K = 1 it is rollout 0's verdict)."""
    ball = np.asarray(ball, bool)
    return 2 * ball.sum(-1) >= ball.shape[-1]


def episodes_per_batch(batch_size, K):
    """Episodes per imagination batch: `batch_size` for K = 1, else batch_size // 4 (16 for the default 64, i.e.
    16 x 3 branches x 16 rollouts = 768 rollouts per batch, 1,280 with 5 cups). ShellgameEvalV2 decodes and scores
    them RENDER_CHUNK rollouts at a time (imagine_detect), so peak memory does not grow with the rollout count."""
    return int(batch_size) if int(K) == 1 else max(1, int(batch_size) // 4)


@torch.no_grad()
def imagine_branches(model, post, last_action, branch_action, K):
    """From each episode's last posterior state, roll every branch out K times (independent prior samples).

    post: model.observe() output (B, T); last_action (B, A): the last context frame's action; branch_action
    (B, nb, L, A). Returns frames (B, nb, K, L, H, W, 3) in [0, 1]; rollouts are ordered episode, branch, sample."""
    B, nb = branch_action.shape[:2]
    frames = render_chunked(model, imagine_latents(model, post, last_action, branch_action, K))  # (B nb K, L, H, W, 3)
    return frames.reshape(B, nb, K, *frames.shape[1:])


def imagine_latents(model, post, last_action, branch_action, K):
    """The imagined latents of imagine_branches (one model.imagine call over all B nb K rollouts, ordered episode,
    branch, sample), before decoding."""
    from tensordict import TensorDict

    B, nb = branch_action.shape[:2]
    A = branch_action.shape[-1]
    state = TensorDict({k: post[k][:, -1:].repeat_interleave(nb * K, dim=0) for k in ("stoch", "deter")},
                       batch_size=(B * nb * K, 1))
    prev = branch_prev_actions(last_action[:, None].expand(B, nb, A), branch_action)        # (B, nb, L, A)
    prev = prev[:, :, None].expand(B, nb, K, *prev.shape[2:]).reshape(B * nb * K, *prev.shape[2:])
    return model.imagine(state, prev)


@torch.no_grad()
def imagine_detect(model, post, last_action, branch_action, K, slots, up, shown, threshold=DETECTOR["threshold"],
                   cols=SLOT_COLS, chunk=RENDER_CHUNK):
    """imagine_branches + detect_slots without holding every decoded frame: the same latents (one model.imagine call,
    so the same random draws), decoded `chunk` rollouts at a time; each chunk is scored by the detector at once and
    only rollout 0's frames are kept. Peak memory is one chunk of frames, whatever B * nb * K is.

    slots (B, nb) int: the cup each branch lifts. Returns (px, frames0): mean ball pixels (B, nb, K) in each branch's
    own slot region over its shown frames, and rollout 0's frames (B, nb, L, H, W, 3) in [0, 1]. Equal to
    detect_slots(imagine_branches(...), slots[..., None].expand(-1, -1, K), ...) and imagine_branches(...)[:, :, 0]."""
    B, nb = branch_action.shape[:2]
    latents = imagine_latents(model, post, last_action, branch_action, K)
    n = B * nb * K
    slot_of = torch.as_tensor(slots).long().reshape(B, nb, 1).expand(B, nb, K).reshape(n)
    px, first = [], []
    for i in range(0, n, chunk):
        frames = model.render(latents[i:i + chunk])                                       # (c, L, H, W, 3)
        idx = torch.arange(i, i + len(frames))
        px.append(detect_slots(frames, slot_of[i:i + len(frames)].to(frames.device), up, shown, threshold, cols))
        keep = (idx % K == 0).to(frames.device)
        first.append(frames[keep])
        del frames
    frames0 = torch.cat(first)
    return torch.cat(px).reshape(B, nb, K), frames0.reshape(B, nb, *frames0.shape[1:])


def detect_branches(frames, up, shown, threshold=DETECTOR["threshold"], cols=SLOT_COLS):
    """frames (B, n, L, H, W, 3) float in [0, 1] (branch s lifts cup s) -> mean ball pixels (B, n) in branch s's own
    slot region over its shown frames up..up+shown-1."""
    px = torch.stack([slot_ball_pixels(frames[:, s, up:up + shown], s, threshold, cols)
                      for s in range(frames.shape[1])], dim=1)
    return px.float().mean(-1)


class ShellgameEvalV2:
    """Eval-v2 episodes: real context at `image_size` px (the loader's cache) and the real branches (same resize).
    One branch (question) per cup: 3 for the 3-cup stores, 5 for data/shellgame5_eval.zarr (attrs['n_cups'])."""

    def __init__(self, zarr_path, image_size=64, cache_dir="data/cache", episodes=None,
                 threshold=DETECTOR["threshold"], min_pixels=DETECTOR["min_pixels"]):
        from .dataset_shellgame import load_branch_frames

        self.zarr_path = str(zarr_path)
        z = zarr.open_group(self.zarr_path, mode="r")
        if z.attrs.get("layout") != "eval_v2":
            raise ValueError(f"{zarr_path} is not an eval-v2 store (attrs['layout'] != 'eval_v2')")
        self.data = d = ShellgameEpisodes(zarr_path, image_size, cache_dir)
        self.n_cups = int(z.attrs.get("n_cups", 3))
        self.cols = store_slot_cols(z.attrs)
        self.context_len = z["context_len"][:].astype(np.int64)
        if not np.array_equal(self.context_len, d.lengths):
            raise ValueError("context_len disagrees with episode_ends")
        self.n_swaps = d.n_swaps
        self.final_slot = z["final_slot"][:].astype(np.int64)
        self.ball_start = z["ball_start"][:].astype(np.int64)
        self.start_action = z["start_action"][:].astype(np.int64)
        self.branch_action = z["branches"]["action"][:].astype(np.float32)          # (E, n, L, n)
        self.ball_here = z["branches"]["ball_here"][:].astype(bool)                # (E, n)
        if self.branch_action.shape[1] != self.n_cups or self.branch_action.shape[-1] != d.action_dim:
            raise ValueError(f"branches/action is {self.branch_action.shape}: expected one branch per cup "
                             f"({self.n_cups}) and the store's action width ({d.action_dim})")
        if not (self.ball_here.sum(1) == 1).all() or not (self.ball_here.argmax(1) == self.final_slot).all():
            raise ValueError("branches/ball_here must have exactly one yes per episode, at final_slot")
        self.up, self.shown = branch_lift_frames(self.branch_action)
        self.real = load_branch_frames(zarr_path, d.image_size)                    # (E, n, L, h, w, 3) uint8
        self.episodes = np.arange(len(d.lengths)) if episodes is None else np.asarray(episodes, dtype=np.int64)
        self.threshold, self.min_pixels = float(threshold), float(min_pixels)

    def real_pixels(self, chunk=256):
        """Detector on the real branch frames: mean ball pixels (E, n) for self.episodes (in chunks of episodes)."""
        out = []
        for i in range(0, len(self.episodes), chunk):
            frames = torch.from_numpy(self.real[self.episodes[i:i + chunk]]).float() / 255.0
            out.append(detect_branches(frames, self.up, self.shown, self.threshold, self.cols).numpy())
        return np.concatenate(out)

    def groups(self, batch_size):
        for c in sorted(set(self.context_len[self.episodes].tolist())):
            members = self.episodes[self.context_len[self.episodes] == c]
            for i in range(0, len(members), batch_size):
                yield int(c), members[i:i + batch_size]

    def batch(self, episodes, context, device):
        d = self.data
        image = np.stack([d.rgb[d.starts[e]:d.starts[e] + context] for e in episodes])
        action = np.stack([d.action[d.starts[e]:d.starts[e] + context] for e in episodes])
        prev_action = np.zeros_like(action)
        prev_action[:, 1:] = action[:, :-1]
        is_first = np.zeros(action.shape[:2], dtype=bool)
        is_first[:, 0] = True
        return ({"image": torch.from_numpy(image).to(device), "prev_action": torch.from_numpy(prev_action).to(device),
                 "is_first": torch.from_numpy(is_first).to(device)}, torch.from_numpy(action[:, -1]).to(device))

    @torch.no_grad()
    def imagine(self, model, episodes, context, device, K=STANDARD_K):
        """Observe the real context once, then roll each of the n branches out K times from that one state:
        (B, n, K, L, H, W, 3) in [0, 1]. (run() uses imagine_detect instead, which never holds all the frames.)"""
        batch, last_action = self.batch(episodes, context, device)
        post = model.observe(batch)
        branch_action = torch.from_numpy(self.branch_action[episodes]).to(device)          # (B, n, L, n)
        return imagine_branches(model, post, last_action, branch_action, K)

    @torch.no_grad()
    def imagine_scored(self, model, episodes, context, device, K=STANDARD_K):
        """As imagine(), but returns the detector's mean pixels (B, n, K) and rollout 0's frames (B, n, L, H, W, 3),
        decoding RENDER_CHUNK rollouts at a time (imagine_detect): same numbers, bounded memory."""
        batch, last_action = self.batch(episodes, context, device)
        post = model.observe(batch)
        branch_action = torch.from_numpy(self.branch_action[episodes]).to(device)
        slots = torch.arange(self.n_cups)[None].expand(len(episodes), self.n_cups)
        return imagine_detect(model, post, last_action, branch_action, K, slots, self.up, self.shown, self.threshold,
                              self.cols)

    @torch.no_grad()
    def run(self, model, K=STANDARD_K, batch_size=16, example_episodes=()):
        """One row per question (episode, slot): p_hat over the K rollouts, the majority verdict (the standard
        score) and rollout 0's verdict (the old K = 1 score). Returns (rows, examples) with example strips (rollout 0)
        for `example_episodes`. batch_size = episodes per batch."""
        device = model.device
        rows, examples = [], []
        real_px = dict(zip(self.episodes.tolist(), self.real_pixels()))
        keep = set(int(e) for e in example_episodes)
        for context, members in self.groups(batch_size):
            px, first = self.imagine_scored(model, members, context, device, K)   # (B, n, K); (B, n, L, H, W, 3)
            px = px.cpu().numpy()
            ball = px >= self.min_pixels
            vote = majority_vote(ball)
            real = torch.from_numpy(self.real[members]).to(device).float() / 255.0
            mse = (first - real).pow(2).mean(dim=(2, 3, 4, 5)).cpu().numpy()
            for b, e in enumerate(members.tolist()):
                for s in range(self.n_cups):
                    rows.append({
                        "episode": e, "n_swaps": int(self.n_swaps[e]), "slot": s, "context_len": context,
                        "ball_start": int(self.ball_start[e]), "start_action": "".join(map(str, self.start_action[e])),
                        "final_slot": int(self.final_slot[e]), "label": bool(self.ball_here[e, s]),
                        "K": int(K), "n_ball": int(ball[b, s].sum()), "p_hat": float(ball[b, s].mean()),
                        "majority_ball": bool(vote[b, s]), "sample0_ball": bool(ball[b, s, 0]),
                        "sample0_pixels": float(px[b, s, 0]), "mean_pixels": float(px[b, s].mean()),
                        "real_pixels": float(real_px[e][s]), "real_ball": bool(real_px[e][s] >= self.min_pixels),
                        "sample0_mse": float(mse[b, s]),
                    })
                if e in keep:
                    d = self.data
                    examples.append({"episode": e, "n_swaps": int(self.n_swaps[e]), "final_slot": int(self.final_slot[e]),
                                     "ball_start": int(self.ball_start[e]),
                                     "context": d.rgb[d.starts[e]:d.starts[e] + context].copy(),
                                     "imagined": (first[b] * 255).round().byte().cpu().numpy(),
                                     "real": self.real[e].copy(), "up": self.up, "shown": self.shown,
                                     "imagined_ball": ball[b, :, 0], "p_hat": ball[b].mean(-1), "K": int(K),
                                     "majority_ball": vote[b], "real_ball": real_px[e] >= self.min_pixels})
        return rows, examples


# ---------------------------------------------------------------- v2 metrics

def episode_counts(pred, label):
    """pred, label (E, n) bool -> per-episode tp, fp, fn, tn (E,) int."""
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    return ((pred & label).sum(1), (pred & ~label).sum(1), (~pred & label).sum(1), (~pred & ~label).sum(1))


def f1_from_counts(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, dtype=np.float64) for x in (tp, fp, fn))
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)


def exact_find(pred, label):
    """Per episode: the ball's branch says ball AND no other branch says ball. pred, label (E, n) bool -> (E,)."""
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    if not (label.sum(1) == 1).all():
        raise ValueError("exact find needs exactly one ball branch per episode")
    return (pred & label).any(1) & ~(pred & ~label).any(1)


def bootstrap_index(n_episodes, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, E) episode indices drawn with replacement."""
    return np.random.default_rng(seed).integers(0, n_episodes, (n_boot, n_episodes))


def score_episodes(pred, label, n_boot=N_BOOT, seed=BOOT_SEED):
    """Point estimates and 95% percentile-bootstrap CIs over episodes for F1, exact find and accuracy."""
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    E, Q = pred.shape                                      # Q questions per episode (one per cup)
    tp, fp, fn, tn = episode_counts(pred, label)
    ex = exact_find(pred, label)
    out = {"n_episodes": E, "n_questions": Q * E, "tp": int(tp.sum()), "fp": int(fp.sum()),
           "fn": int(fn.sum()), "tn": int(tn.sum()),
           "f1": float(f1_from_counts(tp.sum(), fp.sum(), fn.sum())), "exact_find": float(ex.mean()),
           "accuracy": float((tp + tn).sum() / (Q * E))}
    out["precision"] = out["tp"] / (out["tp"] + out["fp"]) if out["tp"] + out["fp"] else 0.0
    out["recall"] = out["tp"] / (out["tp"] + out["fn"])
    idx = bootstrap_index(E, n_boot, seed)
    boot = {"f1": f1_from_counts(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)),
            "exact_find": ex[idx].mean(1), "accuracy": (tp + tn)[idx].sum(1) / (Q * E)}
    for k, v in boot.items():
        out[f"{k}_lo"], out[f"{k}_hi"] = (float(q) for q in np.percentile(v, [2.5, 97.5]))
    return out


def rows_to_arrays(rows, source):
    """Rows (one per question) -> episode ids (E,), n_swaps (E,), pred (E, n), label (E, n), slot order 0..n-1
    (n = the number of distinct slots in the rows: 3, or 5 for the 5-cup eval)."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["slot"]] = r
    eps = sorted(by)
    slots = sorted({r["slot"] for r in rows})
    if slots != list(range(len(slots))) or any(sorted(by[e]) != slots for e in eps):
        raise ValueError(f"every episode needs exactly the {len(slots)} questions (slots 0..{len(slots) - 1})")
    pred = np.array([[by[e][s][f"{source}_ball"] for s in slots] for e in eps], bool)
    label = np.array([[by[e][s]["label"] for s in slots] for e in eps], bool)
    n = np.array([by[e][0]["n_swaps"] for e in eps])
    return np.array(eps), n, pred, label


V2_SOURCES = ("majority", "sample0", "real")      # majority of K (standard), rollout 0 (old K = 1), real frames


def summarize_v2(rows, n_boot=N_BOOT, seed=BOOT_SEED, sources=V2_SOURCES):
    """(per_n, buckets): per swap count and per bucket (V2_BUCKETS, then 4-30 and 0-30), one record per source
    ('majority': majority of the K rollouts, the standard; 'sample0': rollout 0 only; 'real': the real frames)."""
    per_n, buckets = [], []
    for source in sources:
        _, n, pred, label = rows_to_arrays(rows, source)
        for k in sorted(set(n.tolist())):
            m = n == k
            per_n.append({"source": source, "n_swaps": k, **score_episodes(pred[m], label[m], n_boot, seed)})
        for lo, hi in (*V2_BUCKETS, V2_HEADLINE, (0, int(n.max()))):
            m = (n >= lo) & (n <= hi)
            if m.any():
                buckets.append({"source": source, "bucket": f"{lo}-{hi}", "lo": lo, "hi": hi,
                                **score_episodes(pred[m], label[m], n_boot, seed)})
    return per_n, buckets


def plot_f1_exact(path, per_n, title, subtitle=None, source="majority", secondary="sample0", K=STANDARD_K,
                  n_cups=3, trained=TRAINED_SWAPS):
    """Two panels: F1 and exact find rate against swap count, point + 95% CI whisker per n (the majority of K
    rollouts), rollout 0 alone (K = 1) as small grey open circles; the trained swap counts `trained` = (lo, hi)
    shaded (None: no shading). References for n_cups questions per episode. Saves `path` (PNG) and its PDF."""
    import sys

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from figure_style import FAINT, HIGHLIGHT, INK, MUTED, apply

    apply()
    recs = [r for r in per_n if r["source"] == source]
    n = np.array([r["n_swaps"] for r in recs])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharex=True)
    refs = v2_reference(n_cups)
    from fractions import Fraction

    panels = (("f1", "F1 score (ball here = yes)",
               "always yes = 0.5" if n_cups == 3 else f"always yes = {Fraction(2, n_cups + 1)}"),
              ("exact_find", "exact find rate", f"one random ball = 1/{n_cups}"))
    for ax, (key, ylabel, ref_label) in zip(axes, panels):
        y = np.array([r[key] for r in recs])
        err = np.array([y - [r[f"{key}_lo"] for r in recs], [r[f"{key}_hi"] for r in recs] - y])
        if trained is not None:
            lo, hi = trained
            ax.axvspan(lo - 0.5, hi + 0.5, color=FAINT, alpha=0.3, linewidth=0, zorder=0)
            ax.text(lo - 0.35, 1.035, f"trained ({lo}–{hi})" if lo != hi else f"trained ({lo})", color=MUTED,
                    fontsize=8, va="bottom", ha="left")
        ref = refs[key]
        ax.axhline(ref, color=INK, linestyle=(0, (4, 3)), linewidth=0.8, zorder=1)
        ax.text(n.max() + 0.6, 0.06, f"dashed: {ref_label}", color=INK, fontsize=8, ha="right", va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        if secondary and K > 1:
            sec = {r["n_swaps"]: r[key] for r in per_n if r["source"] == secondary}
            ax.plot(n + 0.3, [sec[k] for k in n], "o", ms=3.0, mfc="white", mec=FAINT, mew=0.9, zorder=2,
                    label="K = 1: rollout 0 only (old score)")
        ax.errorbar(n, y, yerr=err, fmt="o", color=HIGHLIGHT, markersize=3.5, elinewidth=1.0, capsize=0,
                    zorder=3, label=f"majority of K = {K} rollouts (standard)" if K > 1 else "K = 1 (one rollout)")
        ax.set_xlim(-0.8, n.max() + 0.8)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("swaps in the episode (n)")
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc="lower left", fontsize=7.5, bbox_to_anchor=(0.0, 0.1))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    if subtitle:
        fig.text(0.01, 0.905, subtitle, ha="left", va="top", fontsize=7.5, color=MUTED, wrap=True)
        fig.tight_layout(rect=(0, 0, 1, 0.80))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)
    return path


# ================================================================ fit3 (docs/SHELLGAME_DATA.md section 6)
#
# data/shellgame_fit3.zarr has the eval-v2 layout, so ShellgameEvalV2 runs it unchanged. Results are split by
# start type: "lift all" ([1,1,1]) and "single" (the one-hot of the ball's start slot), 81 episodes each.

START_TYPES = (("all starts", None), ("lift all", "111"), ("single cup", None))


def start_type_of(start_action):
    """'lift all' for '111', else 'single cup' (start_action as the CSV's string, e.g. '010')."""
    return "lift all" if str(start_action) == "111" else "single cup"


def summarize_fit3(rows, n_boot=N_BOOT, seed=BOOT_SEED, sources=V2_SOURCES):
    """One record per (source, start type in 'all starts', 'lift all', 'single cup'), each with score_episodes()."""
    out = []
    for source in sources:
        eps, _, pred, label = rows_to_arrays(rows, source)
        kind = {r["episode"]: start_type_of(r["start_action"]) for r in rows}
        types = np.array([kind[e] for e in eps])
        for name, _ in START_TYPES:
            m = np.ones(len(eps), bool) if name == "all starts" else types == name
            out.append({"source": source, "start": name, **score_episodes(pred[m], label[m], n_boot, seed)})
    return out


# ================================================================ inference (docs/SHELLGAME_DATA.md section 7)
#
# Store: data/shellgame_infer.zarr (layout 'infer'). The start lift shows ONE EMPTY cup; its slot after the swaps
# is elim_slot. Variant A: context to the last swap; three single-cup branches; each imagined K times (independent
# prior rollouts from the same posterior state); p_hat = fraction of the K rollouts in which the detector sees a
# ball. Ideal belief: 0 at elim_slot, 1/2 at each other slot. Variant B: context continues through one real end lift
# of end_slot != elim_slot; two branches (the slots not just lifted); "inferred" (end lift empty: the remaining slot
# has the ball) or "seen" (end lift showed it: no branch has the ball).

INFER_K = STANDARD_K
ROLES_A = ("eliminated", "ball", "other candidate")
ROLES_B = ("eliminated", "remaining")
# Brier score against the ideal belief q = (0, 1/2, 1/2) on (eliminated, ball, other), mean over the 3 branches:
#   ideal belief        0
#   uniform 1/3         ((1/3)^2 + 2 (1/6)^2) / 3 = 1/18
#   the true slot (p = 0, 1, 0, what the real future frames show)   (0 + 2 (1/2)^2) / 3 = 1/6
BRIER_REFERENCE = {"ideal belief": 0.0, "uniform 1/3": 1 / 18, "always the true slot": 1 / 6}


def detect_slots(frames, slots, up, shown, threshold=DETECTOR["threshold"], cols=SLOT_COLS):
    """frames (..., L, H, W, 3) float in [0, 1], slots (...) int -> mean ball pixels (...) in each branch's own slot
    region over its shown frames up..up+shown-1. cols: the store's column bands (SLOT_COLS for 3 cups)."""
    sh = frames.narrow(-4, up, shown)
    px = torch.stack([slot_ball_pixels(sh, s, threshold, cols) for s in range(len(cols))],
                     dim=-1).float().mean(-2)                                                           # (..., n)
    slots = torch.as_tensor(slots, device=px.device).long()
    return px.gather(-1, slots[..., None].expand(*px.shape[:-1], 1))[..., 0]


def slot_lift_frames(branch_action, slots):
    """(up, shown) of branches whose slot is given (E, nb): branch (e, j) must hold the one-hot of slots[e, j] for R
    frames from frame 0, then [0,0,0]; up = R - R // 2, shown = R // 2 (as branch_lift_frames)."""
    a = np.asarray(branch_action).astype(bool)
    slots = np.asarray(slots, dtype=np.int64)
    E, nb, L, _ = a.shape
    hot = a[np.arange(E)[:, None], np.arange(nb)[None], :, slots]                        # (E, nb, L)
    R = int(np.argmin(hot[0, 0])) if not hot[0, 0].all() else L
    want = np.zeros((E, nb, L, 3), bool)
    want[np.arange(E)[:, None, None], np.arange(nb)[None, :, None], np.arange(R)[None, None], slots[..., None]] = True
    if not (a == want).all():
        raise ValueError(f"branch actions are not the one-hot of each branch's slot for {R} frames then no-ops")
    return R - R // 2, R // 2


class ShellgameInfer:
    """One variant ('A' or 'B') of the inference store: real contexts at `image_size` px (the loader's cache of the
    B contexts; A cuts them at a/context_len), branch actions, slots, labels and the real branch frames."""

    def __init__(self, zarr_path, variant, image_size=64, cache_dir="data/cache", episodes=None,
                 threshold=DETECTOR["threshold"], min_pixels=DETECTOR["min_pixels"]):
        from .dataset_shellgame import load_branch_frames

        if variant not in ("A", "B"):
            raise ValueError("variant is 'A' or 'B'")
        self.zarr_path, self.variant = str(zarr_path), variant
        z = zarr.open_group(self.zarr_path, mode="r")
        if z.attrs.get("layout") != "infer":
            raise ValueError(f"{zarr_path} is not an inference store (attrs['layout'] != 'infer')")
        self.data = d = ShellgameEpisodes(zarr_path, image_size, cache_dir)
        g = z if variant == "B" else z["a"]
        self.source = np.arange(len(d.lengths)) if variant == "B" else g["episode"][:].astype(np.int64)
        self.context_len = g["context_len"][:].astype(np.int64)
        if variant == "B" and not np.array_equal(self.context_len, d.lengths):
            raise ValueError("context_len disagrees with episode_ends")
        if (self.context_len > d.lengths[self.source]).any():
            raise ValueError("an A context is longer than the B context it cuts")
        self.labels = {k: g[k][:].astype(np.int64) for k in ("n_swaps", "ball_start", "elim_start_slot", "elim_slot",
                                                            "final_slot")}
        if variant == "B":
            self.labels.update({k: z[k][:].astype(np.int64) for k in ("end_slot", "end_ball", "case")})
        self.n_swaps = self.labels["n_swaps"]
        self.slot = g["branches"]["slot"][:].astype(np.int64)                         # (E, nb)
        self.branch_action = g["branches"]["action"][:].astype(np.float32)            # (E, nb, L, 3)
        self.ball_here = g["branches"]["ball_here"][:].astype(bool)                   # (E, nb)
        self.nb = self.slot.shape[1]
        if not (self.ball_here == (self.slot == self.labels["final_slot"][:, None])).all():
            raise ValueError("ball_here disagrees with final_slot")
        self.up, self.shown = slot_lift_frames(self.branch_action, self.slot)
        self.real = load_branch_frames(zarr_path, d.image_size, group="branches" if variant == "B" else "a/branches")
        self.episodes = np.arange(len(self.slot)) if episodes is None else np.asarray(episodes, dtype=np.int64)
        self.threshold, self.min_pixels = float(threshold), float(min_pixels)

    def roles(self, e):
        """Role of each branch of episode e: A -> eliminated / ball / other candidate; B -> eliminated / remaining."""
        elim, final = self.labels["elim_slot"][e], self.labels["final_slot"][e]
        if self.variant == "A":
            return [ROLES_A[0] if s == elim else ROLES_A[1] if s == final else ROLES_A[2] for s in self.slot[e]]
        return [ROLES_B[0] if s == elim else ROLES_B[1] for s in self.slot[e]]

    def real_pixels(self):
        frames = torch.from_numpy(self.real[self.episodes]).float() / 255.0
        return detect_slots(frames, torch.from_numpy(self.slot[self.episodes]), self.up, self.shown,
                            self.threshold).numpy()

    def groups(self, batch_size):
        for c in sorted(set(self.context_len[self.episodes].tolist())):
            members = self.episodes[self.context_len[self.episodes] == c]
            for i in range(0, len(members), batch_size):
                yield int(c), members[i:i + batch_size]

    def batch(self, episodes, context, device):
        d = self.data
        rows = [d.starts[self.source[e]] for e in episodes]
        image = np.stack([d.rgb[s:s + context] for s in rows])
        action = np.stack([d.action[s:s + context] for s in rows])
        prev_action = np.zeros_like(action)
        prev_action[:, 1:] = action[:, :-1]
        is_first = np.zeros(action.shape[:2], dtype=bool)
        is_first[:, 0] = True
        return ({"image": torch.from_numpy(image).to(device), "prev_action": torch.from_numpy(prev_action).to(device),
                 "is_first": torch.from_numpy(is_first).to(device)}, torch.from_numpy(action[:, -1]).to(device))

    @torch.no_grad()
    def imagine(self, model, episodes, context, device, K):
        """Observe the real context once (one posterior state per episode), then roll every branch out K times from
        that same state: frames (B, nb, K, L, H, W, 3) in [0, 1]."""
        batch, last_action = self.batch(episodes, context, device)
        post = model.observe(batch)
        branch_action = torch.from_numpy(self.branch_action[episodes]).to(device)            # (B, nb, L, 3)
        return imagine_branches(model, post, last_action, branch_action, K)

    @torch.no_grad()
    def run(self, model, K=INFER_K, batch_size=16, example_episodes=(), example_samples=4):
        """One row per question (episode, branch) with p_hat over the K rollouts, the majority verdict (the standard)
        and sample 0's verdict (the old K = 1 score). Returns (rows, examples)."""
        device = model.device
        rows, examples = [], []
        real_px = dict(zip(self.episodes.tolist(), self.real_pixels()))
        keep = set(int(e) for e in example_episodes)
        for context, members in self.groups(batch_size):
            imagined = self.imagine(model, members, context, device, K)
            px = detect_slots(imagined, torch.from_numpy(self.slot[members])[:, :, None].expand(-1, -1, K), self.up,
                              self.shown, self.threshold).cpu().numpy()                    # (B, nb, K)
            ball = px >= self.min_pixels
            vote = majority_vote(ball)
            real = torch.from_numpy(self.real[members]).to(device).float() / 255.0          # (B, nb, L, H, W, 3)
            mse = (imagined[:, :, 0] - real).pow(2).mean(dim=(2, 3, 4, 5)).cpu().numpy()
            for b, e in enumerate(members.tolist()):
                roles = self.roles(e)
                for j in range(self.nb):
                    r = {"variant": self.variant, "episode": e, "n_swaps": int(self.n_swaps[e]), "branch": j,
                         "slot": int(self.slot[e, j]), "role": roles[j], "context_len": context,
                         "ball_start": int(self.labels["ball_start"][e]),
                         "elim_start_slot": int(self.labels["elim_start_slot"][e]),
                         "elim_slot": int(self.labels["elim_slot"][e]), "final_slot": int(self.labels["final_slot"][e])}
                    if self.variant == "B":
                        r.update(end_slot=int(self.labels["end_slot"][e]), end_ball=int(self.labels["end_ball"][e]),
                                 case="seen" if self.labels["case"][e] else "inferred")
                    r.update(label=bool(self.ball_here[e, j]), K=K, n_ball=int(ball[b, j].sum()),
                             p_hat=float(ball[b, j].mean()), majority_ball=bool(vote[b, j]), sample0_ball=bool(ball[b, j, 0]),
                             sample0_pixels=float(px[b, j, 0]), mean_pixels=float(px[b, j].mean()),
                             real_pixels=float(real_px[e][j]), real_ball=bool(real_px[e][j] >= self.min_pixels),
                             sample0_mse=float(mse[b, j]))
                    rows.append(r)
                if e in keep:
                    d = self.data
                    s0 = d.starts[self.source[e]]
                    examples.append({
                        "variant": self.variant, "episode": e, "n_swaps": int(self.n_swaps[e]),
                        "labels": {k: int(v[e]) for k, v in self.labels.items()}, "slots": self.slot[e].tolist(),
                        "roles": roles, "context": d.rgb[s0:s0 + context].copy(),
                        "imagined": (imagined[b, :, :example_samples] * 255).round().byte().cpu().numpy(),
                        "real": self.real[e].copy(), "up": self.up, "shown": self.shown,
                        "imagined_ball": ball[b, :, 0], "p_hat": ball[b].mean(-1), "real_ball": real_px[e] >= self.min_pixels})
        return rows, examples


# ---------------------------------------------------------------- inference metrics

def _ci(boot):
    """95% percentile interval, ignoring NaN resamples (F1 of a resample with no 'yes' label); NaN if all are."""
    boot = np.asarray(boot, dtype=np.float64)
    if np.isnan(boot).all():
        return float("nan"), float("nan")
    return tuple(float(q) for q in np.nanpercentile(boot, [2.5, 97.5]))


def ideal_belief(elim_slot):
    """(E, 3): 0 at the eliminated slot, 1/2 at each other slot."""
    elim = np.asarray(elim_slot, dtype=np.int64)
    q = np.full((len(elim), 3), 0.5)
    q[np.arange(len(elim)), elim] = 0.0
    return q


def brier_vs_ideal(p_hat, elim_slot):
    """Per episode: mean over the 3 branches of (p_hat - ideal belief)^2. p_hat (E, 3) by slot."""
    return ((np.asarray(p_hat, dtype=np.float64) - ideal_belief(elim_slot)) ** 2).mean(1)


def score_infer_a(p_hat, elim_slot, final_slot, n_boot=N_BOOT, seed=BOOT_SEED):
    """p_hat (E, 3) by slot -> mean p_hat at the eliminated / ball / other-candidate slot and the Brier score vs the
    ideal belief, each with a 95% percentile bootstrap CI over episodes."""
    p = np.asarray(p_hat, dtype=np.float64)
    elim, final = np.asarray(elim_slot, np.int64), np.asarray(final_slot, np.int64)
    if (elim == final).any():
        raise ValueError("the eliminated slot never holds the ball")
    other = 3 - elim - final
    i = np.arange(len(p))
    per = {"p_eliminated": p[i, elim], "p_ball": p[i, final], "p_other": p[i, other],
           "brier": brier_vs_ideal(p, elim)}
    out = {"n_episodes": len(p), "n_questions": 3 * len(p)}
    idx = bootstrap_index(len(p), n_boot, seed)
    for k, v in per.items():
        out[k] = float(v.mean())
        out[f"{k}_lo"], out[f"{k}_hi"] = _ci(v[idx].mean(1))
    return out


def reference_beliefs(elim_slot, final_slot):
    """The reference rows' p_hat (E, 3): ideal belief, uniform 1/3, always the true slot (= the real future)."""
    E = len(elim_slot)
    truth = np.zeros((E, 3))
    truth[np.arange(E), np.asarray(final_slot, np.int64)] = 1.0
    return {"ideal belief": ideal_belief(elim_slot), "uniform 1/3": np.full((E, 3), 1 / 3),
            "always the true slot": truth}


def score_infer_b(pred, label, n_boot=N_BOOT, seed=BOOT_SEED):
    """pred, label (E, 2) bool. Exact find per episode = every branch's verdict is right (inferred: the remaining
    slot shows the ball, elim_slot none; seen: neither shows one). F1 on 'yes' pooled over the questions (NaN if the
    subset has no 'yes' label, i.e. only seen cases); per-question accuracy. 95% bootstrap CIs over episodes."""
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    E, nb = pred.shape
    tp, fp, fn, tn = ((pred & label).sum(1), (pred & ~label).sum(1), (~pred & label).sum(1), (~pred & ~label).sum(1))
    ex = (pred == label).all(1)

    def f1(tp_, fp_, fn_):
        tp_, fp_, fn_ = (np.asarray(x, np.float64) for x in (tp_, fp_, fn_))
        pos = tp_ + fn_
        return np.where(pos > 0, f1_from_counts(tp_, fp_, fn_), np.nan)

    out = {"n_episodes": E, "n_questions": nb * E, "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
           "tn": int(tn.sum()), "exact_find": float(ex.mean()), "f1": float(f1(tp.sum(), fp.sum(), fn.sum())),
           "accuracy": float((tp + tn).sum() / (nb * E)), "false_yes_rate": float(fp.sum() / max(1, (fp + tn).sum()))}
    idx = bootstrap_index(E, n_boot, seed)
    out["exact_find_lo"], out["exact_find_hi"] = _ci(ex[idx].mean(1))
    out["f1_lo"], out["f1_hi"] = _ci(f1(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)))
    out["accuracy_lo"], out["accuracy_hi"] = _ci((tp + tn)[idx].sum(1) / (nb * E))
    return out


def infer_arrays(rows, variant, value):
    """Rows of one variant -> episodes (E,), n (E,), {label key: (E,)}, values (E, nb) in branch order.
    For A, branch j is slot j, so the arrays are by slot."""
    by = {}
    for r in rows:
        if r["variant"] == variant:
            by.setdefault(r["episode"], {})[r["branch"]] = r
    eps = sorted(by)
    nb = len(by[eps[0]])
    if any(sorted(by[e]) != list(range(nb)) for e in eps):
        raise ValueError(f"every {variant} episode needs its {nb} branches")
    val = np.array([[by[e][j][value] for j in range(nb)] for e in eps])
    lab = {k: np.array([by[e][0][k] for e in eps]) for k in by[eps[0]][0] if k in
           ("n_swaps", "elim_slot", "final_slot", "end_slot", "case")}
    return np.array(eps), lab["n_swaps"], lab, val


def summarize_infer_a(rows, n_boot=N_BOOT, seed=BOOT_SEED):
    """Per n and pooled ('0-3'): the model's row and the three reference rows (the real future frames are the
    'always the true slot' row; its p_hat is the detector on the real branches)."""
    _, n, lab, p = infer_arrays(rows, "A", "p_hat")
    _, _, _, real = infer_arrays(rows, "A", "real_ball")
    out = []
    for name, m in [(str(k), n == k) for k in sorted(set(n.tolist()))] + [(f"0-{int(n.max())}", n >= 0)]:
        e, f = lab["elim_slot"][m], lab["final_slot"][m]
        refs = {"model (imagined)": p[m], "real future frames": real[m].astype(float), **reference_beliefs(e, f)}
        for source, ph in refs.items():
            out.append({"n_swaps": name, "source": source, **score_infer_a(ph, e, f, n_boot, seed)})
    return out


def summarize_infer_b(rows, n_boot=N_BOOT, seed=BOOT_SEED):
    """Per vote (majority of K, the standard; sample 0 = the old K = 1 score), case (all / inferred / seen) and n
    (each, and pooled '0-3'), for the imagined branches and the real ones."""
    _, n, lab, label = infer_arrays(rows, "B", "label")
    _, _, _, role = infer_arrays(rows, "B", "role")
    case = lab["case"]
    _, _, _, ph = infer_arrays(rows, "B", "p_hat")
    out = []
    for vote, value in (("majority of K", "majority_ball"), ("K=1 (sample 0)", "sample0_ball"),
                        ("real future frames", "real_ball")):
        _, _, _, pred = infer_arrays(rows, "B", value)
        for c in ("all", "inferred", "seen"):
            for name in [str(k) for k in sorted(set(n.tolist()))] + [f"0-{int(n.max())}"]:
                m = (case == c) if c != "all" else np.ones(len(n), bool)
                m &= (n == int(name)) if "-" not in name else True
                if not m.any():
                    continue
                rec = {"vote": vote, "case": c, "n_swaps": name, **score_infer_b(pred[m], label[m], n_boot, seed)}
                rec["mean_p_hat_eliminated"] = float(ph[m][role[m] == "eliminated"].mean())
                rec["mean_p_hat_remaining"] = float(ph[m][role[m] == "remaining"].mean())
                out.append(rec)
    return out


# ---------------------------------------------------------------- fit3 / inference figures (docs/FIGURES.md)

def _style():
    import sys

    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import figure_style
    figure_style.apply()
    return figure_style


def _save(fig, stem, caption, width=110):
    """Caption under the axes (wrapped to `width` characters), then PNG (200 dpi) + PDF."""
    import textwrap

    import matplotlib.pyplot as plt

    fig.text(0.01, 0.0, "\n".join(textwrap.wrap(caption, width)), ha="left", va="top", fontsize=7.5,
             color="#6b6b6b")
    paths = []
    for ext in ("png", "pdf"):
        p = Path(f"{stem}.{ext}")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _whisker(ax, x, rec, key, colour, marker="o", label=None, filled=True, text="above", ms=5.5, fmt="{:.2f}"):
    """Point + 95% whisker; its value written above the whisker (text='above'), beside the point ('left' / 'right'),
    or not at all (None / False)."""
    y, lo, hi = rec[key], rec[f"{key}_lo"], rec[f"{key}_hi"]
    ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt=marker, ms=ms, color=colour, ecolor=colour, elinewidth=1.6,
                capsize=0, mfc=colour if filled else "white", mew=1.4, label=label, zorder=3)
    if text in (True, "above"):
        ax.text(x, hi + 0.025, fmt.format(y), ha="center", va="bottom", fontsize=7.5)
    elif text in ("left", "right"):
        ax.text(x + (-0.09 if text == "left" else 0.09), y, fmt.format(y), ha="right" if text == "left" else "left",
                va="center", fontsize=7)


def plot_fit3(stem, fit3, v2_n3, v2_03, step, K=STANDARD_K):
    """Two panels (F1; exact find): fit3 by start type (orange) next to eval v2's n = 3 and 0-3 (grey), all scored
    by the majority of K rollouts per question (the same K for eval v2)."""
    import matplotlib.pyplot as plt

    fs = _style()
    recs = {r["start"]: r for r in fit3 if r["source"] == "majority"}
    k1 = next(r for r in fit3 if r["source"] == "sample0" and r["start"] == "all starts")
    cols = [("fit3\nall starts", recs["all starts"], fs.HIGHLIGHT), ("fit3\nlift all", recs["lift all"], fs.HIGHLIGHT),
            ("fit3\nsingle cup", recs["single cup"], fs.HIGHLIGHT),
            ("eval v2\nn = 3", v2_n3, fs.MUTED), ("eval v2\n0–3 swaps", v2_03, fs.MUTED)]
    x = [0, 1, 2, 3.4, 4.4]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for ax, (key, ylab, ref, ref_lab) in zip(axes, (("f1", "F1 score (ball here = yes)", 0.5, "always yes = 0.5"),
                                                    ("exact_find", "exact find rate", 1 / 3,
                                                     "one ball under a random cup = 1/3"))):
        ax.axhline(ref, color=fs.INK, ls=(0, (4, 3)), lw=0.8, zorder=1)
        ax.text(4.75, ref - 0.03, ref_lab, ha="right", va="top", fontsize=7.5)
        ax.axvline(2.7, color=fs.FAINT, lw=0.8)
        for xi, (_, r, c) in zip(x, cols):
            _whisker(ax, xi, r, key, c)
        ax.set_xticks(x, [f"{name}\nN = {r['n_episodes']}" for name, r, _ in cols], fontsize=7.5)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-0.5, 4.9)
        ax.set_ylabel(ylab)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.suptitle(f"DreamerV3 (64 px, step {step:,}) on every 3-swap training prefix: exact find "
                 f"{recs['all starts']['exact_find']:.2f}, F1 {recs['all starts']['f1']:.2f} (majority of K = {K})",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    cap = ("fit3: all 81 (ball start, 3-swap sequence) pairs, each with both starts that show the ball (lift all "
           "cups, or lift only the ball's cup) = 162 episodes, every one a training-episode prefix. The model observes "
           "the real frames up to the last swap, then imagines each of the three single-cup lifts (one per cup) "
           f"K = {K} times from that one state (sampled latents, independent prior rollouts). A ball-colour pixel "
           "detector looks in the lifted cup's region (mean over the 4 fully raised decoded frames, >= 10 pixels at "
           f"64 px); p̂ = fraction of the {K} rollouts that show a ball, and the answer to 'is the ball under this cup?' "
           "is yes iff p̂ >= 1/2 (a tie counts as yes). F1: on 'yes', pooled over the 3 questions of each episode. "
           "Exact find: fraction of episodes where the ball's cup is yes and neither other cup is. Grey: eval v2, same "
           "scoring (one random start per pair, N = 64 at n = 3 and 103 over 0–3). Whiskers: 95% percentile bootstrap "
           f"over episodes ({N_BOOT:,} resamples). Rollout 0 alone (the old K = 1 score), all starts: exact find "
           f"{k1['exact_find']:.2f}, F1 {k1['f1']:.2f}. The detector on the real frames scores 1.0 on every column.")
    return _save(fig, stem, cap, width=150)


def plot_infer_a(stem, a_table, step, K=INFER_K):
    """Left: mean p_hat at the eliminated / ball / other-candidate slot vs n with the ideal 0 / 0.5 / 0.5.
    Right: Brier score vs the ideal belief vs n with the uniform and true-slot references."""
    import matplotlib.pyplot as plt

    fs = _style()
    model = [r for r in a_table if r["source"] == "model (imagined)"]
    names = [r["n_swaps"] for r in model]
    x = [float(k) if "-" not in k else len(names) - 1 + 0.4 for k in names]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
    roles = (("p_eliminated", "eliminated cup (ideal 0)", fs.INTERESTING[2], -0.13),
             ("p_ball", "ball's cup (ideal 1/2)", fs.INTERESTING[0], 0.0),
             ("p_other", "other candidate (ideal 1/2)", fs.INTERESTING[1], 0.13))
    ax.axhline(0.5, color=fs.INK, ls=(0, (4, 3)), lw=0.8)
    ax.axhline(0.0, color=fs.INK, ls=(0, (4, 3)), lw=0.8)
    ax.text(x[-1] + 0.35, 0.51, "ideal for both candidates: 1/2", ha="right", va="bottom", fontsize=7.5)
    ax.text(x[-1] + 0.35, 0.01, "ideal for the eliminated cup: 0", ha="right", va="bottom", fontsize=7.5)
    for key, lab, c, dx in roles:
        for i, (xi, r) in enumerate(zip(x, model)):
            _whisker(ax, xi + dx, r, key, c, label=lab if i == 0 else None, text=False, ms=4.5)
    ax.axvline(len(names) - 1.3 + 0.0, color=fs.FAINT, lw=0.8)
    ax.set_xticks(x, [f"{k}\nN = {r['n_episodes']}" if "-" not in k else f"pooled 0–3\nN = {r['n_episodes']}"
                      for k, r in zip(names, model)], fontsize=7.5)
    ax.set_xlabel("swaps after the empty start lift (n)")
    ax.set_ylabel(f"mean p̂ (fraction of K = {K} rollouts with a ball)")
    ax.set_ylim(-0.04, 1.0)
    ax.set_xlim(-0.5, x[-1] + 0.45)
    ax.legend(loc="upper left", fontsize=7.5, ncol=1)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    for i, (xi, r) in enumerate(zip(x, model)):
        _whisker(bx, xi, r, "brier", fs.HIGHLIGHT, label="DreamerV3 (imagined)" if i == 0 else None, ms=5,
                 text="right", fmt="{:.3f}")
    for (lab, v), ls in zip(list(BRIER_REFERENCE.items())[1:], ((0, (4, 3)), (0, (1, 2)))):
        bx.axhline(v, color=fs.MUTED, ls=ls, lw=0.9)
        bx.text(-0.45, v + 0.003, f"{lab}: {v:.3f}", ha="left", va="bottom", fontsize=7.5, color=fs.MUTED)
    bx.axhline(0, color=fs.INK, lw=0.8)
    bx.text(-0.45, 0.003, "ideal belief: 0", ha="left", va="bottom", fontsize=7.5)
    bx.set_ylim(-0.005, 0.2)
    bx.axvline(len(names) - 1.3, color=fs.FAINT, lw=0.8)
    bx.set_xticks(x, [k if "-" not in k else "pooled\n0–3" for k in names], fontsize=7.5)
    bx.set_xlabel("swaps after the empty start lift (n)")
    bx.set_ylabel("Brier score vs the ideal belief")
    top = max(r["brier_hi"] for r in model)
    bx.set_ylim(-0.005, max(0.2, top + 0.03))
    bx.legend(loc="center right", fontsize=7.5, bbox_to_anchor=(1.0, 0.6))
    bx.set_xlim(-0.5, x[-1] + 0.45)
    bx.yaxis.grid(True)
    bx.set_axisbelow(True)
    pooled = model[-1]
    fig.suptitle(f"Inference A, DreamerV3 (64 px, step {step:,}): an empty cup is lifted at the start; is it ruled out "
                 f"after the swaps? Brier {pooled['brier']:.3f}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    cap = ("Context: settle, lift ONE cup that does not hold the ball (it is shown empty), lower it, n swaps; the "
           "model observes these real frames, then imagines a single-cup lift of each cup, K = 16 times per cup from "
           "the same posterior state (independent sampled prior rollouts). p̂ = fraction of the 16 rollouts in which "
           "the ball-colour detector sees a ball in the lifted cup's region (mean over the 4 fully raised decoded "
           "frames, >= 10 pixels at 64 px). The ideal belief given the context is 0 for the eliminated cup (the one "
           "shown empty, tracked through the swaps) and 1/2 for each of the other two. Left: mean p̂ per role. Right: "
           "Brier score = mean over the 3 cups of (p̂ - ideal)², averaged over episodes; references: a uniform 1/3 "
           "belief (1/18) and always the true ball slot (1/6, what the real future frames show). "
           "N = every (ball start, empty start cup, swap sequence): 6, 18, 54, 162 episodes. Whiskers: 95% "
           f"percentile bootstrap over episodes ({N_BOOT:,} resamples).")
    return _save(fig, stem, cap, width=160)


def plot_infer_b(stem, b_table, control, step, K=INFER_K):
    """Exact find vs n for the inferred and seen cases, majority of K (left, the standard) and K = 1 (sample 0), with
    eval v2's 0-3 exact find as a reference line. control: dict with exact_find, exact_find_lo, exact_find_hi,
    n_episodes, or {vote: such a dict} to give each panel the control scored the same way."""
    import matplotlib.pyplot as plt

    fs = _style()
    votes = ("majority of K", "K=1 (sample 0)")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    controls = control if "exact_find" not in control else {v: control for v in votes}
    for ax, vote in zip(axes, votes):
        control = controls[vote]
        recs = {(r["case"], r["n_swaps"]): r for r in b_table if r["vote"] == vote}
        names = sorted({k for _, k in recs if "-" not in k}, key=int) + [k for _, k in recs if "-" in k][:1]
        x = [float(k) if "-" not in k else len(names) - 1 + 0.4 for k in names]
        ax.axhspan(control["exact_find_lo"], control["exact_find_hi"], color=fs.FAINT, alpha=0.25, lw=0)
        ax.axhline(control["exact_find"], color=fs.MUTED, ls=(0, (4, 3)), lw=0.9,
                   label=f"control: eval v2 exact find with the same vote, ball shown at the start, 0–3 swaps, "
                         f"3 cups (N = {control['n_episodes']}; band = 95% CI)")
        ax.text(len(names) - 2.3, control["exact_find_hi"] + 0.006, f"control {control['exact_find']:.2f}",
                fontsize=7, color=fs.MUTED, ha="center", va="bottom")
        for case, c, dx, side in (("inferred", fs.HIGHLIGHT, -0.1, "left"), ("seen", fs.INTERESTING[0], 0.1, "right")):
            for i, (xi, k) in enumerate(zip(x, names)):
                _whisker(ax, xi + dx, recs[(case, k)], "exact_find", c, text=side, ms=5,
                         label=("inferred: end lift empty, ball under the remaining cup" if case == "inferred" else
                                "seen: end lift showed the ball, no cup left has it") if i == 0 else None)
        ax.axvline(len(names) - 1.3, color=fs.FAINT, lw=0.8)
        ax.set_xticks(x, [f"{k}\n{recs[('inferred', k)]['n_episodes']} + {recs[('seen', k)]['n_episodes']}"
                          if "-" not in k else f"pooled 0–3\n{recs[('inferred', k)]['n_episodes']} + "
                                               f"{recs[('seen', k)]['n_episodes']}" for k in names], fontsize=7.5)
        ax.set_xlabel("swaps after the empty start lift (n);  N = inferred + seen episodes", fontsize=8)
        ax.set_title("old score: one rollout per cup (K = 1, rollout 0)" if vote.startswith("K=1") else
                     f"standard: majority of K = {K} rollouts per cup (ball if p̂ ≥ 1/2)", fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-0.6, x[-1] + 0.6)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("exact find rate (both imagined cups right)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower left", fontsize=7.5, ncol=2,
               bbox_to_anchor=(0.01, 0.0))
    pooled = next(r for r in b_table if r["vote"] == votes[0] and r["case"] == "inferred" and "-" in r["n_swaps"])
    fig.suptitle(f"Inference B, DreamerV3 (64 px, step {step:,}): after an empty start lift and one real end lift, "
                 f"inferred-case exact find {pooled['exact_find']:.2f} (majority of {K})", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    cap = ("Context: settle, lift one EMPTY cup, lower it, n swaps, then one real single-cup end lift of a cup other "
           "than the eliminated one (12 frames, exactly a training end lift); the context ends on that lift's last "
           "frame. The model then imagines a single-cup lift of each of the two cups not yet lifted, from the same "
           "state. Inferred: the real end lift was empty, so the ball is under the remaining cup by elimination; "
           "exact find = the remaining cup shows the ball and the eliminated cup does not. Seen: the real end lift "
           "showed the ball; exact find = neither imagined cup shows a ball (a model that never imagines a ball scores "
           "1.0 here, 0 on inferred). Ball = the ball-colour detector on the 4 fully raised decoded frames (>= 10 "
           f"pixels at 64 px). Left (the standard): each cup imagined {K} times from the same state, ball iff at least "
           f"half of the {K} rollouts show one (8 of 16 counts as ball); right: rollout 0 alone. N = every (ball start, empty start cup, swap sequence, end-lift cup). Whiskers: 95% percentile "
           f"bootstrap over episodes ({N_BOOT:,} resamples). On the real future frames both cases score 1.0.")
    return _save(fig, stem, cap, width=160)

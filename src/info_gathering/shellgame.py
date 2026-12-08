"""Shell game episodes and stores for the world-model memory benchmark (docs/SHELLGAME_DATA.md).

Three identical cups, one ball. Every episode is the same fixed sequence of phases, with no random timing:

    settle       settle_frames               [0,0,0]          cups stand down over the ball (closed start)
    start_lift   lift_up + lift_shown        start action     the lifted cups rise and stay up
    start_lower  lift_down                   [0,0,0]          they come back down
    swap         swap_frames per swap        [0,0,0]          n swaps of slot pairs, back to back
    end_lift k   lift_up + lift_shown        one-hot slot     one cup rises and stays up (k = 1..L)
    end_lower k  lift_down                   [0,0,0]          it comes back down
    tail         tail_frames                 [0,0,0]

Actions are 3 bits, one per slot, left to right. A lift's action lands on the first frame of the rise,
while the cup is still down (vertical_move's first frame is at the start height), as in memtest4.
Swaps and lifts are given by SLOT (where a cup stands now), not by cup identity.

Per-frame ball_slot follows memtest4: during a swap it holds the start slot and switches to the final slot
on the swap's last frame, when the ball has arrived.
"""
import itertools
import json

import numpy as np
import zarr

from .choreography import hold, slot_positions, swap_arc, vertical_move

PHASES = {"settle": 0, "start_lift": 1, "start_lower": 2, "swap": 3, "end_lift": 4, "end_lower": 5, "tail": 6,
          "wait": 7,                                  # wait: still cups after the swaps (eval-wait store only)
          "slack": 8}                                 # slack: still cups between two swaps (variable-slack stores)
MAX_END_LIFTS = 3


# ---------------------------------------------------------------- n cups (cfg["n_cups"], default 3)
#
# Everything below takes the number of cups n from the config (key n_cups, default 3). The module constants
# SLOT_PAIRS, START_ACTIONS, END_SEQUENCES, NOOP are the 3-cup values; the functions give them for any n.
# 5 cups: docs/SHELLGAME5_DATA.md (10 slot pairs, 6 start actions, 5 + 20 + 60 = 85 end sequences, 5-bit actions).

def n_cups_of(cfg):
    """Number of cups in a config (or store attrs / config dict); 3 when the key is absent."""
    return int(cfg.get("n_cups", 3))


def one_hot(slot, n_cups=3):
    return tuple(int(k == int(slot)) for k in range(int(n_cups)))


def slot_pairs(n_cups=3):
    """Unordered slot pairs (a, b), a < b, in lexicographic order: C(n, 2) of them."""
    return tuple(itertools.combinations(range(int(n_cups)), 2))


def start_actions(n_cups=3):
    """Lift all, then the one-hot of each slot: n + 1 start actions."""
    return ((1,) * int(n_cups),) + tuple(one_hot(s, n_cups) for s in range(int(n_cups)))


def end_sequences(n_cups=3, max_lifts=MAX_END_LIFTS):
    """1..max_lifts single-cup lifts of distinct slots, in order (3 cups: 3 + 6 + 6 = 15; 5 cups: 5 + 20 + 60 = 85)."""
    return tuple(p for L in range(1, int(max_lifts) + 1) for p in itertools.permutations(range(int(n_cups)), L))


SLOT_PAIRS = slot_pairs(3)                     # ((0, 1), (0, 2), (1, 2))
START_ACTIONS = start_actions(3)               # ((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1))
END_SEQUENCES = end_sequences(3)               # 3 + 6 + 6 = 15
NOOP = (0, 0, 0)


def frame_counts(cfg):
    return {k: int(cfg[f"{k}_frames"]) for k in ("settle", "lift_up", "lift_shown", "lift_down", "swap", "tail")}


def episode_length(cfg, n_swaps, n_end_lifts, wait=0, gaps=()):
    """Frames in an episode; with the default counts 16 + 6 n + 12 L (+ wait + sum of the between-swap gaps)."""
    f = frame_counts(cfg)
    lift = f["lift_up"] + f["lift_shown"] + f["lift_down"]
    return (f["settle"] + lift + f["swap"] * int(n_swaps) + int(sum(gaps)) + int(wait) + lift * int(n_end_lifts)
            + f["tail"])


def draw_gaps(rng, n_swaps, lo, hi):
    """Slack between consecutive swaps: n_swaps - 1 independent integers uniform in [lo, hi] (frames)."""
    return tuple(int(g) for g in rng.integers(int(lo), int(hi) + 1, size=max(0, int(n_swaps) - 1)))


def start_shown(ball_start, start_action):
    """1 if the start lift reveals the ball's slot: lift all, or a single lift of the ball's cup."""
    return int(bool(start_action[int(ball_start)]))


def track_ball(ball_start, swap_pairs):
    """Slot of the ball after each prefix of the swaps (slot pairs)."""
    s = int(ball_start)
    for a, b in swap_pairs:
        s = b if s == a else a if s == b else s
    return s


def build_episode(cfg, ball_start, start_action, swap_pairs, end_lifts, wait=0, gaps=None):
    """Per-frame poses, actions, phases and labels; fully determined by the arguments (no rng).

    ball_start   slot 0..n-1 the ball starts in (n = cfg["n_cups"], default 3)
    start_action one of start_actions(n)
    swap_pairs   sequence of slot pairs (a, b), a < b, from slot_pairs(n)
    end_lifts    1..3 distinct slots lifted one at a time at the end
    wait         still frames (no-op action, cups at rest) between the last swap and the first end lift; 0 in every
                 training store (eval-wait store only, scripts/generate_shellgame_eval_wait.py)
    gaps         n_swaps - 1 still-frame counts (no-op action, cups at rest, phase "slack") inserted between
                 consecutive swaps; None = back to back (every store before the variable-slack one)
    """
    f = frame_counts(cfg)
    n_cups = n_cups_of(cfg)
    noop = (0,) * n_cups
    rest, up = cfg["cup_rest_z"], cfg["cup_up_z"]
    xs = slot_positions(cfg["cup_spacing"], n_cups)
    ball_start, start_action = int(ball_start), tuple(int(v) for v in start_action)
    swap_pairs = [tuple(sorted((int(a), int(b)))) for a, b in swap_pairs]
    end_lifts = [int(s) for s in end_lifts]
    gaps = [0] * max(0, len(swap_pairs) - 1) if gaps is None else [int(g) for g in gaps]
    if len(gaps) != max(0, len(swap_pairs) - 1) or min(gaps, default=0) < 0:
        raise ValueError(f"gaps {gaps} must be {max(0, len(swap_pairs) - 1)} non-negative ints")
    if start_action not in start_actions(n_cups) and not (cfg.get("allow_no_start_lift") and start_action == noop):
        raise ValueError(f"start action {start_action} not in {start_actions(n_cups)}")   # no-op start: no-lift store only
    if any(p not in slot_pairs(n_cups) for p in swap_pairs):
        raise ValueError(f"swap pairs {swap_pairs} must come from {slot_pairs(n_cups)}")
    if tuple(end_lifts) not in end_sequences(n_cups):
        raise ValueError(f"end lifts {end_lifts} must be 1-{MAX_END_LIFTS} distinct slots of {n_cups}")
    if not 0 <= ball_start < n_cups:
        raise ValueError(f"ball_start {ball_start}")

    slot_of_identity = np.arange(n_cups)               # cup identity -> slot it stands in
    ball_identity = ball_start                         # the ball rides this cup
    cup_pos = np.stack([[xs[k], 0.0, rest] for k in range(n_cups)])
    ball_pos = np.array([xs[ball_start], 0.0, cfg["ball_z"]])

    C, B, A, PH, S = [], [], [], [], []
    lifts = []

    def ball_slot_now():
        return int(slot_of_identity[ball_identity])

    def identity_at(slot):
        return int(np.flatnonzero(slot_of_identity == slot)[0])

    def emit(cups, balls, action, phase, slots=None):
        C.append(cups)
        B.append(balls)
        A.append(np.repeat(np.array(action, dtype=np.uint8)[None], len(cups), axis=0))
        PH.append(np.full(len(cups), PHASES[phase], dtype=np.uint8))
        S.append(np.full(len(cups), ball_slot_now(), dtype=np.uint8) if slots is None else slots)

    def frames_so_far():
        return sum(len(c) for c in C)

    def lift(slots, action, ph_up, ph_down):
        nonlocal cup_pos
        ids = [identity_at(s) for s in slots]
        onset = frames_so_far()
        c1, b1 = vertical_move(f["lift_up"], cup_pos, ball_pos, ids, rest, up)
        c2, b2 = hold(f["lift_shown"], c1[-1], ball_pos)
        emit(np.concatenate([c1, c2]), np.concatenate([b1, b2]), action, ph_up)
        c3, b3 = vertical_move(f["lift_down"], c2[-1], ball_pos, ids, up, rest)
        emit(c3, b3, noop, ph_down)
        cup_pos = c3[-1].copy()
        return onset

    emit(*hold(f["settle"], cup_pos, ball_pos), noop, "settle")
    lift([s for s in range(n_cups) if start_action[s]], start_action, "start_lift", "start_lower")
    for i, (sa, sb) in enumerate(swap_pairs):
        if i > 0 and gaps[i - 1] > 0:
            emit(*hold(gaps[i - 1], cup_pos, ball_pos), noop, "slack")
        ia, ib = identity_at(sa), identity_at(sb)
        c, b = swap_arc(f["swap"], cup_pos, ball_pos, ia, ib, cfg["cup_spacing"],
                        cfg["arc_height_front"], cfg["arc_height_back"], ball_rides_id=ball_identity)
        cup_pos, ball_pos = c[-1].copy(), b[-1].copy()
        before = ball_slot_now()
        slot_of_identity[[ia, ib]] = slot_of_identity[[ib, ia]]
        emit(c, b, noop, "swap", np.array([before] * (f["swap"] - 1) + [ball_slot_now()], dtype=np.uint8))
    if int(wait) > 0:
        emit(*hold(int(wait), cup_pos, ball_pos), noop, "wait")
    for k, s in enumerate(end_lifts, start=1):
        onset = lift([s], one_hot(s, n_cups), "end_lift", "end_lower")
        lifts.append({"k": k, "slot": s, "onset_frame": onset, "ball_here": int(ball_slot_now() == s)})
    emit(*hold(f["tail"], cup_pos, ball_pos), noop, "tail")

    cup_xyz = np.concatenate(C).astype(np.float32)
    ball_xyz = np.concatenate(B).astype(np.float32)
    ball_slot = np.concatenate(S).astype(np.uint8)
    T = episode_length(cfg, len(swap_pairs), len(end_lifts), wait, gaps)
    if not len(cup_xyz) == len(ball_slot) == T:
        raise AssertionError(f"episode has {len(cup_xyz)} frames / {len(ball_slot)} labels, expected {T}")
    # wherever the ball is at rest (every frame except the middle of a swap), the tracked slot
    # must match the slot nearest its actual position
    nearest = np.argmin(np.abs(ball_xyz[:, :1] - xs[None, :]), axis=1)
    at_rest = np.isclose(ball_xyz[:, 0][:, None], xs[None, :], atol=1e-6).any(axis=1)
    if not (nearest[at_rest] == ball_slot[at_rest]).all():
        raise AssertionError("tracked ball_slot disagrees with the ball's resting position")
    if ball_slot[-1] != track_ball(ball_start, swap_pairs):
        raise AssertionError("final ball_slot disagrees with the swap sequence")
    return {
        "cup_xyz": cup_xyz,
        "ball_xyz": ball_xyz,
        "action": np.concatenate(A),
        "phase": np.concatenate(PH),
        "ball_slot": ball_slot,
        "ball_start": ball_start,
        "start_action": start_action,
        "swap_pairs": swap_pairs,
        "gaps": gaps,
        "end_lifts": end_lifts,
        "start_shown": start_shown(ball_start, start_action),
        "lifts": lifts,
    }


# ---------------------------------------------------------------- episode lists

def allowed_sequences(n, subset=None):
    """Swap sequences of length n allowed in a training space. subset = {"n": m, "k": k, "seed": s} (config key
    swap_subset) keeps only k of the 3^m sequences of length m, drawn without replacement with seed s; every other
    length keeps all of its sequences."""
    seqs = list(itertools.product(SLOT_PAIRS, repeat=n))
    if subset is None or int(subset["n"]) != n:
        return seqs
    pick = np.random.default_rng(int(subset["seed"])).choice(len(seqs), size=int(subset["k"]), replace=False)
    return [seqs[i] for i in sorted(pick)]


def train_episodes(max_swaps=3, subset=None):
    """Every (ball, start, swap sequence, end sequence) with 0..max_swaps swaps: 180 * 3^n per n (or 180 * k for
    the length restricted by `subset`, see allowed_sequences)."""
    out = []
    for n in range(max_swaps + 1):
        for seq in allowed_sequences(n, subset):
            for ball in range(3):
                for start in START_ACTIONS:
                    for end in END_SEQUENCES:
                        out.append((ball, start, seq, end))
    return out


def train_space_size(max_swaps, subset=None):
    """Number of (ball, start, swap sequence, end sequence) tuples with 0..max_swaps swaps: 180 * sum 3^n."""
    return 3 * len(START_ACTIONS) * len(END_SEQUENCES) * sum(len(allowed_sequences(n, subset))
                                                            for n in range(int(max_swaps) + 1))


def train_episode_list(seed, max_swaps=3, n_episodes=None, subset=None):
    """The training store's episodes, in store order.

    n_episodes None (or the whole space): every tuple of train_episodes(max_swaps), order shuffled with `seed`
    (the 0-3 store). Otherwise n_episodes tuples drawn uniformly WITHOUT replacement from that whole space with
    `seed`, in draw order (the 0-5 store: 7,200 of 65,520), so each swap count n appears in proportion to 3^n.
    """
    eps = train_episodes(int(max_swaps), subset)
    rng = np.random.default_rng(int(seed))
    if n_episodes is None or int(n_episodes) == len(eps):
        order = rng.permutation(len(eps))
    elif int(n_episodes) > len(eps):
        # more episodes than tuples (variable-slack / camera-yaw stores, where copies differ in timing and view):
        # every tuple floor(N / M) times plus N mod M tuples drawn without replacement, then the whole list shuffled
        copies, rest = divmod(int(n_episodes), len(eps))
        idx = np.concatenate([np.tile(np.arange(len(eps)), copies), rng.choice(len(eps), size=rest, replace=False)])
        order = idx[rng.permutation(len(idx))]
    else:
        if not 0 < int(n_episodes):
            raise ValueError(f"n_episodes {n_episodes} must be positive")
        order = rng.choice(len(eps), size=int(n_episodes), replace=False)
    return [eps[i] for i in order]


def episode_variations(cfg, episodes):
    """Per-episode timing and view for the variable-slack / camera-yaw stores: [(gaps, yaw_deg)] in store order.

    gaps     n_swaps - 1 ints uniform in cfg["slack_range"] = [lo, hi] (inclusive), one per pair of consecutive swaps
    yaw_deg  camera yaw uniform in cfg["camera_yaw_range_deg"] = [lo, hi], rounded to 0.01 deg
    Both drawn from np.random.default_rng([seed, 1]) in store order (the episode list itself uses seed alone), so the
    episode list is the same with or without variation. Without the config keys: no gaps, yaw 0 (every older store).
    """
    has_slack, has_yaw = "slack_range" in cfg, "camera_yaw_range_deg" in cfg
    rng = np.random.default_rng([int(cfg["seed"]), 1])
    out = []
    for spec in episodes:
        n = len(spec[2])
        gaps = draw_gaps(rng, n, *cfg["slack_range"]) if has_slack else (0,) * max(0, n - 1)
        yaw = round(float(rng.uniform(*cfg["camera_yaw_range_deg"])), 2) if has_yaw else 0.0
        out.append((tuple(gaps), yaw))
    return out


def pair_count(n_swaps, n_cups=3):
    """(ball_start, swap sequence) pairs with n_swaps swaps: n * C(n, 2)^n_swaps."""
    return int(n_cups) * len(slot_pairs(n_cups)) ** int(n_swaps)


def decode_pair_index(n_swaps, index, n_cups=3):
    """Index in [0, pair_count) -> (ball_start, swap sequence), mixed radix (ball most significant; swap i is digit i
    of the remainder in base C(n, 2), least significant first)."""
    pairs = slot_pairs(n_cups)
    ball, code = divmod(int(index), len(pairs) ** int(n_swaps))
    seq = []
    for _ in range(int(n_swaps)):
        code, d = divmod(code, len(pairs))
        seq.append(pairs[d])
    return ball, tuple(seq)


def uniform_int(rng, total):
    """One integer uniform in [0, total): rng.integers when total fits int64; otherwise (5 cups, 30 swaps: 5 x 10^30)
    exact rejection sampling on enough random 64-bit words (Python integers)."""
    total = int(total)
    if total < 2 ** 63:
        return int(rng.integers(0, total))
    words = (total.bit_length() + 63) // 64 + 1
    span = 1 << (64 * words)
    limit = span - span % total                  # largest multiple of total <= span: x % total is then uniform
    while True:
        x = 0
        for w in rng.integers(0, 2 ** 64, size=words, dtype=np.uint64):
            x = (x << 64) | int(w)
        if x < limit:
            return x % total


def draw_distinct(rng, total, k):
    """k distinct integers in [0, total), uniformly without replacement, in draw order (rejection; total may exceed
    int64, e.g. 5 x 10^30)."""
    if k > total:
        raise ValueError(f"cannot draw {k} distinct of {total}")
    picked, seen = [], set()
    while len(picked) < k:
        i = uniform_int(rng, total)
        if i not in seen:
            seen.add(i)
            picked.append(i)
    return picked


START_TYPES = ("all", "ball", "empty")         # lift all; single lift of the ball's cup; single lift of an empty cup


def balanced_labels(rng, n, k):
    """n labels in 0..k-1, as equal as possible (counts differ by at most 1; lower labels get the extra), in an order
    drawn with rng: rng.permutation(arange(n) % k)."""
    return rng.permutation(np.arange(int(n)) % int(k))


def fixed_swap_episode_list(seed, n_swaps, n_episodes, n_cups=5):
    """Training store with EXACTLY n_swaps swaps per episode (the 5-cup stores, docs/SHELLGAME5_DATA.md).

    (ball_start, swap sequence): every pair once when n_episodes = pair_count (5 cups, 3 swaps: 5 x 10^3 = 5,000),
    else n_episodes distinct pairs drawn uniformly without replacement. Then, independently, with a balanced
    (exact) assignment in a seeded order:
      start type   1/3 lift all, 1/3 single lift of the ball's cup, 1/3 single lift of an empty cup (counts differ
                   by at most 1: 1,667 / 1,667 / 1,666 of 5,000); the empty cup is ball + offset (mod n), offsets
                   1..n-1 balanced over the empty-start episodes
      end sequence balanced over end_sequences(n) (85 for 5 cups: 58 or 59 episodes each of 5,000)
    and the episode order is a seeded permutation. Streams: np.random.default_rng([seed, n_swaps, s]) with s = 0
    pairs, 1 start types, 2 empty offsets, 3 end sequences, 4 order.
    Returns [(ball_start, start_action, swap sequence, end sequence)] in store order.
    """
    n_swaps, n_episodes, n_cups = int(n_swaps), int(n_episodes), int(n_cups)
    rng = [np.random.default_rng([int(seed), n_swaps, s]) for s in range(5)]
    total = pair_count(n_swaps, n_cups)
    idx = list(range(total)) if n_episodes == total else draw_distinct(rng[0], total, n_episodes)
    pairs = [decode_pair_index(n_swaps, i, n_cups) for i in idx]
    types = balanced_labels(rng[1], n_episodes, 3)
    empty = np.flatnonzero(types == 2)
    offsets = np.zeros(n_episodes, np.int64)
    offsets[empty] = 1 + balanced_labels(rng[2], len(empty), n_cups - 1)
    ends = end_sequences(n_cups)
    end_idx = balanced_labels(rng[3], n_episodes, len(ends))
    out = []
    for (ball, seq), t, off, ei in zip(pairs, types, offsets, end_idx):
        if t == 0:
            start = (1,) * n_cups
        elif t == 1:
            start = one_hot(ball, n_cups)
        else:
            start = one_hot((ball + int(off)) % n_cups, n_cups)
        out.append((ball, start, seq, ends[ei]))
    order = rng[4].permutation(n_episodes)
    return [out[i] for i in order]


def start_type(ball_start, start_action):
    """'all', 'ball' (single lift of the ball's cup) or 'empty' (single lift of another cup)."""
    if all(start_action):
        return "all"
    return "ball" if start_action[int(ball_start)] else "empty"


def shown_starts():
    """The 6 (ball, start) pairs whose start lift shows the ball: lift all, or lift the ball's cup."""
    return [(b, s) for b in range(3) for s in START_ACTIONS if start_shown(b, s)]


def decode_eval_index(n, index):
    """Index in [0, 90 * 3^n) -> (ball, start, swap sequence, end sequence), mixed radix."""
    starts = shown_starts()
    index, swap_code = divmod(int(index), 3 ** n)
    start_i, end_i = divmod(index, len(END_SEQUENCES))
    ball, start = starts[start_i]
    seq = []
    for _ in range(n):
        swap_code, d = divmod(swap_code, 3)
        seq.append(SLOT_PAIRS[d])
    return ball, start, tuple(seq), END_SEQUENCES[end_i]


def eval_episodes(seed, per_n=64, max_swaps=30):
    """For each n in 0..max_swaps, per_n distinct episodes drawn without replacement from
    (6 shown starts x 15 end sequences x 3^n swap sequences). Ordered by n, then draw order."""
    rng = np.random.default_rng(seed)
    out = []
    for n in range(max_swaps + 1):
        total = len(shown_starts()) * len(END_SEQUENCES) * 3 ** n
        if total < per_n:
            raise ValueError(f"only {total} episodes with {n} swaps, cannot draw {per_n}")
        picked, seen = [], set()
        while len(picked) < per_n:
            i = int(rng.integers(0, total))
            if i not in seen:
                seen.add(i)
                picked.append(i)
        out += [decode_eval_index(n, i) for i in picked]
    return out


# ---------------------------------------------------------------- ball-pixel detection

def ball_mask(rgb, threshold):
    """rgb (..., H, W, 3) uint8 -> bool mask of ball-coloured pixels: min(R, G) - B > threshold (0..255).

    The orange ball (0.95, 0.6, 0.1) scores high; the red cups, their reflections and the blue floor score <= 0."""
    rgb = rgb.astype(np.int16)
    return np.minimum(rgb[..., 0], rgb[..., 1]) - rgb[..., 2] > threshold


def _project_u(model, data, cfg):
    """x (on the slot line y = 0, at the ball's height) -> image column in pixels at cfg['resolution']."""
    import mujoco

    mujoco.mj_forward(model, data)
    cam = model.camera(cfg["camera"]).id
    pos, mat = data.cam_xpos[cam], data.cam_xmat[cam].reshape(3, 3)   # columns: camera x, y, z (looks along -z)
    res = int(cfg["resolution"])
    focal = (res / 2) / np.tan(np.deg2rad(model.cam_fovy[cam]) / 2)

    def u(x):
        p = mat.T @ (np.array([x, 0.0, cfg["ball_z"]]) - pos)
        return res / 2 + focal * p[0] / -p[2]

    return u


def slot_midpoints(cfg):
    """x of the boundaries halfway between neighbouring slots (n - 1 of them)."""
    xs = slot_positions(cfg["cup_spacing"], n_cups_of(cfg))
    return [(xs[i] + xs[i + 1]) / 2 for i in range(len(xs) - 1)]


def slot_columns(model, data, cfg):
    """Image column ranges [lo, hi) of the n slots: boundaries halfway between slots, projected
    through the camera at the ball's height on the slot line (y = 0)."""
    u = _project_u(model, data, cfg)
    res = int(cfg["resolution"])
    edges = [0] + [int(round(u(x))) for x in slot_midpoints(cfg)] + [res]
    return [(edges[s], edges[s + 1]) for s in range(n_cups_of(cfg))]


def slot_column_fracs(model, data, cfg):
    """The same boundaries as fractions of the image width, unrounded: [(lo, hi)] per slot, 0 and 1 at the ends.
    The scoring detector's column bands for an n-cup store (attrs['detector_slot_cols']; resolution-free)."""
    u = _project_u(model, data, cfg)
    res = float(cfg["resolution"])
    edges = [0.0] + [float(u(x)) / res for x in slot_midpoints(cfg)] + [1.0]
    return [(round(edges[s], 6), round(edges[s + 1], 6)) for s in range(n_cups_of(cfg))]


# ---------------------------------------------------------------- store

PER_FRAME = {"action": ("uint8", (3,)), "phase": ("uint8", ()), "ball_slot": ("uint8", ())}


def per_frame_spec(n_cups=3):
    """PER_FRAME with the action width = n_cups (one lift bit per slot)."""
    return {**PER_FRAME, "action": ("uint8", (int(n_cups),))}


class ShellgameRecorder:
    """Flattened zarr v2 store as in docs/SHELLGAME_DATA.md section 4.

    rgb is preallocated (total frames are known from the episode list) and written in whole chunks by the caller
    (write_rgb_chunk), possibly from other processes; everything else is buffered here and written in finalize().
    """

    def __init__(self, path, res, total_frames, max_swaps, compressor, chunk_frames=512, n_cups=3):
        z = self.root = zarr.open_group(str(path), mode="w-")      # never overwrite an existing store
        self.res, self.total_frames, self.max_swaps = int(res), int(total_frames), int(max_swaps)
        self.chunk_frames = int(chunk_frames)
        self.n_cups, self.spec = int(n_cups), per_frame_spec(n_cups)
        z.create_dataset("rgb", shape=(self.total_frames, res, res, 3), chunks=(self.chunk_frames, res, res, 3),
                         dtype="uint8", compressor=compressor, fill_value=0)
        self.frames = 0
        self.per_frame = {k: [] for k in PER_FRAME}
        self.episodes = {k: [] for k in ("episode_ends", "ball_start", "start_action", "n_swaps", "swap_pairs",
                                         "end_lifts", "start_shown")}
        self.lifts = {k: [] for k in ("episode", "k", "slot", "onset_frame", "ball_here")}
        self.variation = {"gaps": [], "camera_yaw_deg": []}

    def add_episode(self, ep, yaw_deg=None):
        """ep: dict from build_episode(). Labels and actions only; rgb goes through write_rgb_chunk."""
        e = len(self.episodes["episode_ends"])
        T = len(ep["action"])
        for k in PER_FRAME:
            self.per_frame[k].append(ep[k])
        self.frames += T
        if self.frames > self.total_frames:
            raise ValueError(f"{self.frames} frames recorded, store holds {self.total_frames}")
        n = len(ep["swap_pairs"])
        pairs = np.full((self.max_swaps, 2), -1, dtype=np.int8)
        if n:
            pairs[:n] = ep["swap_pairs"]
        ends = np.full(MAX_END_LIFTS, -1, dtype=np.int8)
        ends[:len(ep["end_lifts"])] = ep["end_lifts"]
        for key, value in (("episode_ends", self.frames), ("ball_start", ep["ball_start"]),
                           ("start_action", ep["start_action"]), ("n_swaps", n), ("swap_pairs", pairs),
                           ("end_lifts", ends), ("start_shown", ep["start_shown"])):
            self.episodes[key].append(value)
        if yaw_deg is not None:                       # variable-slack / camera-yaw store
            gaps = np.full(max(1, self.max_swaps - 1), -1, dtype=np.int16)
            gaps[:len(ep["gaps"])] = ep["gaps"]
            self.variation["gaps"].append(gaps)
            self.variation["camera_yaw_deg"].append(float(yaw_deg))
        for lift in ep["lifts"]:
            self.lifts["episode"].append(e)
            for key in ("k", "slot", "onset_frame", "ball_here"):
                self.lifts[key].append(lift[key])

    def finalize(self, attrs):
        z = self.root
        if self.frames != self.total_frames:
            raise ValueError(f"{self.frames} frames recorded, store was allocated for {self.total_frames}")
        for key, (dtype, shape) in self.spec.items():
            data = np.concatenate(self.per_frame[key]).astype(dtype)
            if data.shape[1:] != shape:
                raise ValueError(f"{key} has shape {data.shape[1:]} per frame, expected {shape}")
            z.create_dataset(key, data=data, chunks=(4096, *shape))
        dtypes = {"episode_ends": "int64", "ball_start": "uint8", "start_action": "uint8", "n_swaps": "uint8",
                  "swap_pairs": "int8", "end_lifts": "int8", "start_shown": "uint8"}
        for key, dtype in dtypes.items():
            z.create_dataset(key, data=np.array(self.episodes[key], dtype=dtype))
        g = z.create_group("lifts")
        for key, dtype in (("episode", "int32"), ("k", "uint8"), ("slot", "uint8"), ("onset_frame", "int32"),
                           ("ball_here", "uint8")):
            g.create_dataset(key, data=np.array(self.lifts[key], dtype=dtype))
        if self.variation["gaps"]:
            if len(self.variation["gaps"]) != len(self.episodes["episode_ends"]):
                raise ValueError("variation recorded for only some episodes")
            z.create_dataset("gaps", data=np.stack(self.variation["gaps"]))
            z.create_dataset("camera_yaw_deg", data=np.array(self.variation["camera_yaw_deg"], dtype="float64"))
        z.attrs.update({**attrs, "phases": PHASES, "n_episodes": len(self.episodes["episode_ends"]),
                        "n_frames": self.frames, "n_lifts": len(self.lifts["episode"]), "n_cups": self.n_cups})


def read_episode_spec(z, e):
    """(ball, start, swap sequence, end sequence) of stored episode e, from the per-episode arrays."""
    n = int(z["n_swaps"][e])
    pairs = z["swap_pairs"][e][:n]
    ends = z["end_lifts"][e]
    return (int(z["ball_start"][e]), tuple(int(v) for v in z["start_action"][e]),
            tuple((int(a), int(b)) for a, b in pairs), tuple(int(s) for s in ends if s >= 0))


def read_variation(z, e):
    """(gaps, yaw_deg) of stored episode e; no gaps and yaw 0 for stores without variation."""
    n = int(z["n_swaps"][e])
    if "gaps" not in z:
        return (0,) * max(0, n - 1), 0.0
    return tuple(int(g) for g in z["gaps"][e][:max(0, n - 1)]), float(z["camera_yaw_deg"][e])


def config_json(cfg):
    return json.dumps(cfg, sort_keys=True)


# ---------------------------------------------------------------- eval v2: three single-cup branches
#
# docs/SHELLGAME_DATA.md section 3. An eval-v2 episode is a unique (ball_start, swap sequence) pair; the start lift
# is noise ([1,1,1] or the one-hot of the ball's slot, so it always shows the ball). The real context is settle +
# start lift + start lower + every swap, ending on the last swap frame (the last start-lower frame for n = 0): in
# training the first end lift starts on the very next frame. From there, three branches, one per cup: that cup's
# one-hot lift for lift_up + lift_shown frames, then [0,0,0] for lift_down frames, exactly a training end lift.

BRANCH_SLOTS = (0, 1, 2)
CONTEXT_KEYS = ("cup_xyz", "ball_xyz", "action", "phase", "ball_slot")


def v2_pair_count(n, n_cups=3):
    """Unique (ball_start, swap sequence) pairs with n swaps: 3 * 3^n (5 cups: 5 * 10^n)."""
    return pair_count(n, n_cups)


def decode_v2_index(n, index, n_cups=3):
    """Index in [0, v2_pair_count(n)) -> (ball_start, swap sequence), mixed radix (ball most significant)."""
    return decode_pair_index(n, index, n_cups)


def eval_v2_episodes(seed, per_n=64, max_swaps=30, n_cups=3, start_split="coin"):
    """[(ball_start, start_action, swap sequence)], ordered by n.

    Per n: every (ball, sequence) pair when there are at most per_n of them (3 cups: n = 0, 1, 2: 3, 9, 27; 5 cups:
    n = 0, 1: 5, 50; in index order), else per_n distinct pairs drawn without replacement with `seed`, in draw order.
    The start action is [1,...,1] or the one-hot of the ball's slot (both show the ball):
      start_split 'coin'      a fair coin per episode from a separate stream of the same seed (the 3-cup eval v2)
      start_split 'balanced'  exactly half each within every n (lift all gets the extra one when the count is odd),
                              in an order drawn from np.random.default_rng([seed, 1, n]) (the 5-cup eval)
    """
    rng = np.random.default_rng(seed)
    pairs = []
    for n in range(int(max_swaps) + 1):
        total = v2_pair_count(n, n_cups)
        picked = list(range(total)) if total <= per_n else draw_distinct(rng, total, per_n)
        pairs += [decode_v2_index(n, i, n_cups) for i in picked]
    if start_split == "coin":
        coin = np.random.default_rng([int(seed), 1]).integers(0, 2, len(pairs))
    elif start_split == "balanced":
        n_of = np.array([len(q) for _, q in pairs])
        coin = np.zeros(len(pairs), np.int64)
        for n in np.unique(n_of):
            m = np.flatnonzero(n_of == n)
            coin[m] = balanced_labels(np.random.default_rng([int(seed), 1, int(n)]), len(m), 2)
    else:
        raise ValueError(f"start_split {start_split!r} is 'coin' or 'balanced'")
    out = []
    for (ball, seq), c in zip(pairs, coin):
        start = (1,) * int(n_cups) if c == 0 else one_hot(ball, n_cups)
        out.append((ball, start, seq))
    return out


def context_length(cfg, n_swaps, wait=0, gaps=None):
    """Frames of real context: settle + start lift + start lower + n swaps (+ slack gaps between swaps) (+ wait)
    (14 + 6 n with the defaults)."""
    f = frame_counts(cfg)
    return (f["settle"] + f["lift_up"] + f["lift_shown"] + f["lift_down"] + f["swap"] * int(n_swaps) + int(wait)
            + int(sum(gaps or ())))


def branch_length(cfg):
    """Frames per branch: one end lift, lift_up + lift_shown with the lift action, lift_down with [0,0,0]."""
    f = frame_counts(cfg)
    return f["lift_up"] + f["lift_shown"] + f["lift_down"]


def build_eval_v2_episode(cfg, ball_start, start_action, swap_pairs, wait=0, gaps=None):
    """Context and the three single-cup branches of one eval-v2 episode; no rng.

    Each branch is cut out of build_episode(..., end_lifts=(slot,)): frames [context_len, context_len + 12), so a
    branch is exactly a training episode's first end lift. The n rebuilt episodes (one per cup, n = cfg n_cups) must
    agree on the context.
    """
    slots = tuple(range(n_cups_of(cfg)))
    eps = [build_episode(cfg, ball_start, start_action, swap_pairs, (s,), wait, gaps) for s in slots]
    onset = int(eps[0]["lifts"][0]["onset_frame"])
    if onset != context_length(cfg, len(eps[0]["swap_pairs"]), wait, gaps):
        raise AssertionError(f"end-lift onset {onset} is not the context length")
    for ep in eps[1:]:
        if int(ep["lifts"][0]["onset_frame"]) != onset or not all(
                np.array_equal(ep[k][:onset], eps[0][k][:onset]) for k in CONTEXT_KEYS):
            raise AssertionError("the branches disagree on the context")
    L = branch_length(cfg)
    branches = []
    for s, ep in zip(slots, eps):
        b = {k: ep[k][onset:onset + L] for k in CONTEXT_KEYS}
        b.update(slot=s, ball_here=int(ep["lifts"][0]["ball_here"]))
        branches.append(b)
    final = track_ball(ball_start, eps[0]["swap_pairs"])
    if [b["ball_here"] for b in branches] != [int(s == final) for s in slots]:
        raise AssertionError("branch labels disagree with the final ball slot")
    return {
        "context": {k: eps[0][k][:onset] for k in CONTEXT_KEYS},
        "branches": branches,
        "context_len": onset,
        "final_slot": final,
        "ball_start": int(ball_start),
        "start_action": eps[0]["start_action"],
        "swap_pairs": eps[0]["swap_pairs"],
        "start_shown": eps[0]["start_shown"],
    }


class ShellgameEvalV2Recorder:
    """Eval-v2 store (docs/SHELLGAME_DATA.md section 4): flattened context frames + a `branches/` group.

    rgb (context frames) and branches/rgb are preallocated and written by the caller in whole chunks;
    labels are buffered here and written in finalize().
    """

    def __init__(self, path, res, total_frames, n_episodes, branch_len, max_swaps, compressor,
                 chunk_frames=512, branch_chunk_episodes=8, n_cups=3):
        z = self.root = zarr.open_group(str(path), mode="w-")      # never overwrite an existing store
        res = int(res)
        self.total_frames, self.n_episodes, self.max_swaps = int(total_frames), int(n_episodes), int(max_swaps)
        self.branch_len = int(branch_len)
        self.n_cups, self.spec = int(n_cups), per_frame_spec(n_cups)
        nb = self.n_cups                                           # one branch per cup
        z.create_dataset("rgb", shape=(self.total_frames, res, res, 3), chunks=(int(chunk_frames), res, res, 3),
                         dtype="uint8", compressor=compressor, fill_value=0)
        g = z.create_group("branches")
        g.create_dataset("rgb", shape=(self.n_episodes, nb, self.branch_len, res, res, 3),
                         chunks=(int(branch_chunk_episodes), nb, self.branch_len, res, res, 3), dtype="uint8",
                         compressor=compressor, fill_value=0)
        self.frames = 0
        self.per_frame = {k: [] for k in PER_FRAME}
        self.episodes = {k: [] for k in ("episode_ends", "context_len", "ball_start", "start_action", "n_swaps",
                                         "swap_pairs", "final_slot", "start_shown")}
        self.branch = {k: [] for k in ("action", "phase", "ball_slot", "ball_here", "slot")}

    def add_episode(self, v):
        """v: dict from build_eval_v2_episode(). Labels and actions only; frames go through the rgb arrays."""
        ctx = v["context"]
        for k in PER_FRAME:
            self.per_frame[k].append(ctx[k])
        self.frames += len(ctx["action"])
        if self.frames > self.total_frames:
            raise ValueError(f"{self.frames} frames recorded, store holds {self.total_frames}")
        n = len(v["swap_pairs"])
        pairs = np.full((self.max_swaps, 2), -1, dtype=np.int8)
        if n:
            pairs[:n] = v["swap_pairs"]
        for key, value in (("episode_ends", self.frames), ("context_len", v["context_len"]),
                           ("ball_start", v["ball_start"]), ("start_action", v["start_action"]), ("n_swaps", n),
                           ("swap_pairs", pairs), ("final_slot", v["final_slot"]),
                           ("start_shown", v["start_shown"])):
            self.episodes[key].append(value)
        for key in self.branch:
            self.branch[key].append(np.stack([np.asarray(b[key]) for b in v["branches"]]))

    def finalize(self, attrs):
        z = self.root
        E = len(self.episodes["episode_ends"])
        if self.frames != self.total_frames or E != self.n_episodes:
            raise ValueError(f"{E} episodes / {self.frames} frames recorded, store was allocated for "
                             f"{self.n_episodes} / {self.total_frames}")
        for key, (dtype, shape) in self.spec.items():
            data = np.concatenate(self.per_frame[key]).astype(dtype)
            if data.shape[1:] != shape:
                raise ValueError(f"{key} has shape {data.shape[1:]} per frame, expected {shape}")
            z.create_dataset(key, data=data, chunks=(4096, *shape))
        dtypes = {"episode_ends": "int64", "context_len": "int32", "ball_start": "uint8", "start_action": "uint8",
                  "n_swaps": "uint8", "swap_pairs": "int8", "final_slot": "uint8", "start_shown": "uint8"}
        for key, dtype in dtypes.items():
            z.create_dataset(key, data=np.array(self.episodes[key], dtype=dtype))
        g = z["branches"]
        for key in self.branch:
            g.create_dataset(key, data=np.stack(self.branch[key]).astype("uint8"))
        z.attrs.update({**attrs, "phases": PHASES, "n_episodes": E, "n_frames": self.frames,
                        "n_questions": self.n_cups * E, "layout": "eval_v2", "n_cups": self.n_cups})


def read_v2_spec(z, e):
    """(ball, start, swap sequence) of eval-v2 episode e, from the per-episode arrays."""
    n = int(z["n_swaps"][e])
    return (int(z["ball_start"][e]), tuple(int(v) for v in z["start_action"][e]),
            tuple((int(a), int(b)) for a, b in z["swap_pairs"][e][:n]))


# ---------------------------------------------------------------- fit3: every 3-swap training prefix
#
# docs/SHELLGAME_DATA.md section 6. Same protocol and store layout as eval v2 (layout 'eval_v2', split 'fit3'):
# every (ball_start, 3-swap sequence) pair (81) x both revealing starts ([1,1,1], then the one-hot of the ball's
# start slot) = 162 episodes, all training prefixes.

def fit3_episodes(n_swaps=3):
    """[(ball_start, start_action, swap sequence)]: every (ball, sequence) pair with n_swaps swaps in index order
    (decode_v2_index), each twice: start [1,1,1], then the ball's one-hot. 2 * 3 * 3^n (162 for n = 3)."""
    out = []
    for i in range(v2_pair_count(n_swaps)):
        ball, seq = decode_v2_index(n_swaps, i)
        out += [(ball, (1, 1, 1), seq), (ball, one_hot(ball), seq)]
    return out


# ---------------------------------------------------------------- inference: the ball is never shown at the start
#
# docs/SHELLGAME_DATA.md section 7. Context: settle, a start lift of ONE cup that does not hold the ball (one-hot,
# empty), start lower, n swaps (n = 0..3). The eliminated cup is tracked through the swaps: elim_slot.
#   A  context ends on the last swap frame (as eval v2); three single-cup branches; ideal belief 0 at elim_slot,
#      1/2 at each other slot. Episodes: (ball_start, elim_start != ball_start, sequence): 3 x 2 x 3^n.
#   B  context continues with ONE real end lift (12 frames, a training end lift) of end_slot != elim_slot, and ends
#      on its last frame; then two branches, the two slots not just lifted (elim_slot and the remaining one).
#      "seen": the end lift shows the ball (neither branch has it); "inferred": it is empty, so the ball is under
#      the remaining slot. Episodes: every A episode x the 2 end slots != elim_slot (3 x 2 x 3^n x 2).
# A's contexts are prefixes of B's: the store keeps B's context frames and A's branches; A episode a cuts the
# context of B episode 2a (and 2a + 1) at a_context_len = 14 + 6 n.

CASES = {"inferred": 0, "seen": 1}


def infer_a_episodes(max_swaps=3):
    """[(ball_start, elim_start, swap sequence)], ordered by n, then ball, elim_start, sequence index."""
    out = []
    for n in range(int(max_swaps) + 1):
        for ball in range(3):
            for elim in (s for s in range(3) if s != ball):
                for i in range(3 ** n):
                    out.append((ball, elim, decode_v2_index(n, i)[1]))
    return out


def infer_b_episodes(max_swaps=3):
    """[(ball_start, elim_start, swap sequence, end_slot)]: B episode 2a + j is A episode a with the j-th (ascending)
    slot != elim_slot as the real end lift."""
    out = []
    for ball, elim, seq in infer_a_episodes(max_swaps):
        e = track_ball(elim, seq)
        out += [(ball, elim, seq, s) for s in range(3) if s != e]
    return out


def build_infer_episode(cfg, ball_start, elim_start, swap_pairs, end_slot):
    """Variant-B context (with the A cut point) and its two branches; no rng.

    Branch s = frames [context_len, context_len + 12) of build_episode(cfg, ball, one_hot(elim_start), swaps,
    (end_slot, s)): exactly a training episode's SECOND end lift, right after a real first end lift of end_slot.
    """
    ball_start, elim_start, end_slot = int(ball_start), int(elim_start), int(end_slot)
    if elim_start == ball_start:
        raise ValueError("the start lift must be of a cup that does not hold the ball")
    start = one_hot(elim_start)
    elim, final = track_ball(elim_start, swap_pairs), track_ball(ball_start, swap_pairs)
    if end_slot == elim:
        raise ValueError("the real end lift must not be of the eliminated cup")
    rest = [s for s in range(3) if s != end_slot]                  # branch slots: elim_slot and the remaining one
    eps = [build_episode(cfg, ball_start, start, swap_pairs, (end_slot, s)) for s in rest]
    n = len(eps[0]["swap_pairs"])
    a_len, L = context_length(cfg, n), branch_length(cfg)
    first, second = eps[0]["lifts"]
    onset = int(second["onset_frame"])
    if int(first["onset_frame"]) != a_len or onset != a_len + L:
        raise AssertionError(f"end lifts at {first['onset_frame']}, {onset}; expected {a_len}, {a_len + L}")
    for ep in eps[1:]:
        if int(ep["lifts"][1]["onset_frame"]) != onset or not all(
                np.array_equal(ep[k][:onset], eps[0][k][:onset]) for k in CONTEXT_KEYS):
            raise AssertionError("the two branches disagree on the context")
    branches = []
    for s, ep in zip(rest, eps):
        b = {k: ep[k][onset:onset + L] for k in CONTEXT_KEYS}
        b.update(slot=s, ball_here=int(ep["lifts"][1]["ball_here"]))
        branches.append(b)
    end_ball = int(first["ball_here"])
    if end_ball != int(end_slot == final) or [b["ball_here"] for b in branches] != [int(s == final) for s in rest]:
        raise AssertionError("labels disagree with the final ball slot")
    if elim == final or elim not in rest:
        raise AssertionError("the eliminated cup holds the ball or is not a branch")
    return {
        "context": {k: eps[0][k][:onset] for k in CONTEXT_KEYS},
        "branches": branches,
        "context_len": onset,
        "a_context_len": a_len,
        "ball_start": ball_start,
        "start_action": start,
        "swap_pairs": eps[0]["swap_pairs"],
        "start_shown": eps[0]["start_shown"],
        "elim_start_slot": elim_start,
        "elim_slot": elim,
        "final_slot": final,
        "end_slot": end_slot,
        "end_ball": end_ball,
        "case": CASES["seen"] if end_ball else CASES["inferred"],
    }


def build_infer_a_episode(cfg, ball_start, elim_start, swap_pairs):
    """Variant A = eval v2's construction with the empty one-hot start: context to the last swap, 3 branches."""
    if int(elim_start) == int(ball_start):
        raise ValueError("the start lift must be of a cup that does not hold the ball")
    v = build_eval_v2_episode(cfg, ball_start, one_hot(elim_start), swap_pairs)
    v.update(elim_start_slot=int(elim_start), elim_slot=track_ball(elim_start, swap_pairs))
    return v


class ShellgameInferRecorder:
    """Inference store (layout 'infer', docs/SHELLGAME_DATA.md section 7).

    Root: variant-B context frames (rgb, action, phase, ball_slot) and per-episode labels; branches/ (E_B, 2, L).
    a/: per-A-episode labels (a/episode = the B episode whose context it cuts) and a/branches/ (E_A, 3, L).
    rgb arrays are preallocated and written by the caller in whole chunks; labels are written in finalize().
    """

    B_KEYS = ("episode_ends", "context_len", "a_context_len", "a_episode", "ball_start", "start_action", "n_swaps",
              "swap_pairs", "elim_start_slot", "elim_slot", "final_slot", "end_slot", "end_ball", "case",
              "start_shown")
    A_KEYS = ("episode", "context_len", "ball_start", "start_action", "n_swaps", "swap_pairs", "elim_start_slot",
              "elim_slot", "final_slot", "start_shown")
    BRANCH_KEYS = ("action", "phase", "ball_slot", "ball_here", "slot")
    DTYPES = {"episode_ends": "int64", "context_len": "int32", "a_context_len": "int32", "a_episode": "int32",
              "episode": "int32", "ball_start": "uint8", "start_action": "uint8", "n_swaps": "uint8",
              "swap_pairs": "int8", "elim_start_slot": "uint8", "elim_slot": "uint8", "final_slot": "uint8",
              "end_slot": "uint8", "end_ball": "uint8", "case": "uint8", "start_shown": "uint8"}

    def __init__(self, path, res, total_frames, n_b, n_a, branch_len, max_swaps, compressor, chunk_frames=512,
                 branch_chunk_episodes=8):
        z = self.root = zarr.open_group(str(path), mode="w-")      # never overwrite an existing store
        res, L = int(res), int(branch_len)
        self.total_frames, self.n_b, self.n_a, self.max_swaps = int(total_frames), int(n_b), int(n_a), int(max_swaps)
        z.create_dataset("rgb", shape=(self.total_frames, res, res, 3), chunks=(int(chunk_frames), res, res, 3),
                         dtype="uint8", compressor=compressor, fill_value=0)
        for g, E, nb in ((z.create_group("branches"), self.n_b, 2),
                         (z.create_group("a").create_group("branches"), self.n_a, 3)):
            g.create_dataset("rgb", shape=(E, nb, L, res, res, 3), chunks=(int(branch_chunk_episodes), nb, L, res, res, 3),
                             dtype="uint8", compressor=compressor, fill_value=0)
        self.frames = 0
        self.per_frame = {k: [] for k in PER_FRAME}
        self.b = {k: [] for k in self.B_KEYS}
        self.a = {k: [] for k in self.A_KEYS}
        self.b_branch = {k: [] for k in self.BRANCH_KEYS}
        self.a_branch = {k: [] for k in self.BRANCH_KEYS}

    def _pairs(self, swap_pairs):
        pairs = np.full((self.max_swaps, 2), -1, dtype=np.int8)
        if len(swap_pairs):
            pairs[:len(swap_pairs)] = swap_pairs
        return pairs

    def add_b(self, v, a_episode):
        """v: dict from build_infer_episode()."""
        ctx = v["context"]
        for k in PER_FRAME:
            self.per_frame[k].append(ctx[k])
        self.frames += len(ctx["action"])
        if self.frames > self.total_frames:
            raise ValueError(f"{self.frames} frames recorded, store holds {self.total_frames}")
        vals = {**{k: v[k] for k in self.B_KEYS if k in v}, "episode_ends": self.frames, "a_episode": a_episode,
                "n_swaps": len(v["swap_pairs"]), "swap_pairs": self._pairs(v["swap_pairs"])}
        for k in self.B_KEYS:
            self.b[k].append(vals[k])
        for k in self.BRANCH_KEYS:
            self.b_branch[k].append(np.stack([np.asarray(b[k]) for b in v["branches"]]))

    def add_a(self, v, b_episode):
        """v: dict from build_infer_a_episode(); b_episode: the B episode whose context it cuts."""
        vals = {**{k: v[k] for k in self.A_KEYS if k in v}, "episode": b_episode, "n_swaps": len(v["swap_pairs"]),
                "swap_pairs": self._pairs(v["swap_pairs"])}
        for k in self.A_KEYS:
            self.a[k].append(vals[k])
        for k in self.BRANCH_KEYS:
            self.a_branch[k].append(np.stack([np.asarray(b[k]) for b in v["branches"]]))

    def finalize(self, attrs):
        z = self.root
        Eb, Ea = len(self.b["episode_ends"]), len(self.a["episode"])
        if self.frames != self.total_frames or Eb != self.n_b or Ea != self.n_a:
            raise ValueError(f"{Eb} B / {Ea} A episodes, {self.frames} frames recorded; allocated "
                             f"{self.n_b} / {self.n_a} / {self.total_frames}")
        for key, (dtype, shape) in PER_FRAME.items():
            z.create_dataset(key, data=np.concatenate(self.per_frame[key]).astype(dtype), chunks=(4096, *shape))
        for g, vals, branch in ((z, self.b, self.b_branch), (z["a"], self.a, self.a_branch)):
            for key, v in vals.items():
                g.create_dataset(key, data=np.array(v, dtype=self.DTYPES[key]))
            for key, v in branch.items():
                g["branches"].create_dataset(key, data=np.stack(v).astype("uint8"))
        z.attrs.update({**attrs, "phases": PHASES, "cases": CASES, "n_episodes": Eb, "n_episodes_a": Ea,
                        "n_frames": self.frames, "n_questions_b": 2 * Eb, "n_questions_a": 3 * Ea, "layout": "infer"})


def read_infer_spec(z, e):
    """(ball, elim_start, swap sequence, end_slot) of B episode e of an inference store."""
    n = int(z["n_swaps"][e])
    return (int(z["ball_start"][e]), int(z["elim_start_slot"][e]),
            tuple((int(a), int(b)) for a, b in z["swap_pairs"][e][:n]), int(z["end_slot"][e]))

"""5-cup shell game (docs/SHELLGAME5_DATA.md): episode lists, labels, layout, loader and the n-cup eval-v2 scorer.

The 3-cup path is covered by the other test_shellgame*.py files, which must keep passing unchanged."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
import zarr
from tensordict import TensorDict

from info_gathering.shellgame import (END_SEQUENCES, PHASES, SLOT_PAIRS, START_ACTIONS, ShellgameEvalV2Recorder,
                                      ShellgameRecorder, build_episode, build_eval_v2_episode, context_length,
                                      decode_pair_index, draw_distinct, end_sequences, episode_length,
                                      eval_v2_episodes, fixed_swap_episode_list, n_cups_of, one_hot, pair_count,
                                      read_episode_spec, slot_pairs, start_actions, start_type, track_ball,
                                      uniform_int)
from info_gathering.shellgame_score import (ShellgameEvalV2, detect_slots, imagine_branches, imagine_detect,
                                            slot_regions, store_slot_cols, summarize_v2, v2_reference)

ROOT = Path(__file__).resolve().parents[1]
KS = (3, 6, 9, 12)
UP, SHOWN, DOWN = 4, 4, 4
L = UP + SHOWN + DOWN


@pytest.fixture(scope="module")
def cfgs():
    return {k: yaml.safe_load(open(ROOT / f"configs/shellgame5/train_k{k}.yaml")) for k in KS}


@pytest.fixture(scope="module")
def eval_cfg():
    return yaml.safe_load(open(ROOT / "configs/shellgame5/eval.yaml"))


@pytest.fixture(scope="module")
def lists(cfgs):
    return {k: fixed_swap_episode_list(cfgs[k]["seed"], k, cfgs[k]["n_episodes"], n_cups_of(cfgs[k])) for k in KS}


# ---------------------------------------------------------------- configs and combinatorics

def test_configs(cfgs, eval_cfg):
    train3 = yaml.safe_load(open(ROOT / "configs/shellgame/train.yaml"))
    for k, c in {**cfgs, "eval": eval_cfg}.items():
        assert c["n_cups"] == 5 and c["cup_spacing"] == 0.10
        assert c["camera_pos"] == [0, -0.585, 0.455] and c["camera_xyaxes"] == train3["camera_xyaxes"]
        assert c["camera_fovy"] == 45
        assert c["arc_height_front"] == c["arc_height_back"] == 0.12
        for key in ("resolution", "fps", "settle_frames", "lift_up_frames", "lift_shown_frames", "lift_down_frames",
                    "swap_frames", "tail_frames", "cup_rest_z", "cup_up_z", "ball_radius", "ball_z", "compressor",
                    "ball_rgba", "cup_color_same", "cup_color_mode"):
            assert c[key] == train3[key], key
    for k in KS:
        assert cfgs[k]["split"] == "train_k" and cfgs[k]["swaps"] == k and cfgs[k]["n_episodes"] == 5000
    assert eval_cfg["split"] == "eval_v2" and eval_cfg["start_split"] == "balanced"


def test_combinatorics():
    assert slot_pairs(3) == SLOT_PAIRS and start_actions(3) == START_ACTIONS and end_sequences(3) == END_SEQUENCES
    assert len(slot_pairs(5)) == 10 and all(a < b for a, b in slot_pairs(5))
    assert start_actions(5) == ((1, 1, 1, 1, 1),) + tuple(one_hot(s, 5) for s in range(5))
    ends = end_sequences(5)
    assert len(ends) == 85 == len(set(ends)) and Counter(map(len, ends)) == {1: 5, 2: 20, 3: 60}
    assert all(len(set(t)) == len(t) for t in ends)
    assert pair_count(3, 5) == 5000 and pair_count(12, 5) == 5 * 10 ** 12
    decoded = [decode_pair_index(2, i, 5) for i in range(pair_count(2, 5))]
    assert len(set(decoded)) == 500 and {b for b, _ in decoded} == set(range(5))


def test_uniform_int_big():
    rng = np.random.default_rng(0)
    total = 5 * 10 ** 30
    xs = [uniform_int(rng, total) for _ in range(3000)]
    assert all(0 <= x < total for x in xs) and len(set(xs)) == 3000
    assert Counter(x % 5 for x in xs).most_common()[-1][1] > 500             # roughly uniform residues
    assert abs(np.mean([x / total for x in xs]) - 0.5) < 0.03
    assert sorted(draw_distinct(np.random.default_rng(1), 10, 10)) == list(range(10))


# ---------------------------------------------------------------- training lists

def test_train_counts_unique_and_exact_k(lists):
    for k, eps in lists.items():
        assert len(eps) == 5000
        assert all(len(q) == k for _, _, q, _ in eps)
        pairs = [(b, q) for b, _, q, _ in eps]
        assert len(set(pairs)) == 5000
        assert all(p in slot_pairs(5) for _, q in pairs for p in q)
    full = {decode_pair_index(3, i, 5) for i in range(5000)}
    assert {(b, q) for b, _, q, _ in lists[3]} == full                       # k = 3: every pair exactly once
    assert Counter(b for b, *_ in lists[3]) == {b: 1000 for b in range(5)}


def test_train_start_split_is_exact(lists):
    for eps in lists.values():
        types = Counter(start_type(b, s) for b, s, _, _ in eps)
        assert types == {"all": 1667, "ball": 1667, "empty": 1666}           # 2/3 reveal the ball's start, 1/3 not
        for b, s, _, _ in eps:
            assert s in start_actions(5)
            t = start_type(b, s)
            assert (t == "all") == (s == (1,) * 5)
            assert (t == "ball") == (sum(s) == 1 and s[b] == 1)
            if t == "empty":
                assert sum(s) == 1 and s[b] == 0
        offs = Counter((int(np.argmax(s)) - b) % 5 for b, s, _, _ in eps if start_type(b, s) == "empty")
        assert set(offs) == {1, 2, 3, 4} and max(offs.values()) - min(offs.values()) <= 1


def test_train_end_sequences_balanced(lists):
    for eps in lists.values():
        c = Counter(t for *_, t in eps)
        assert set(c) == set(end_sequences(5)) and set(c.values()) <= {58, 59}


def test_train_lists_seeded_and_shuffled(cfgs, lists):
    again = fixed_swap_episode_list(cfgs[6]["seed"], 6, 5000, 5)
    assert again == lists[6]
    assert fixed_swap_episode_list(1, 6, 5000, 5) != lists[6]
    assert [len(q) for _, _, q, _ in lists[3]] == [3] * 5000
    idx = [(b, q) for b, _, q, _ in lists[3]]
    assert idx != sorted(idx)                                                 # store order is shuffled


# ---------------------------------------------------------------- episodes

def test_episode_lengths_actions_and_labels(cfgs, lists):
    for k in KS:
        cfg = cfgs[k]
        for b, s, q, t in lists[k][::97]:
            ep = build_episode(cfg, b, s, q, t)                               # also asserts ball_slot vs positions
            T = len(ep["action"])
            assert T == episode_length(cfg, k, len(t)) == 16 + 6 * k + 12 * len(t)
            assert ep["action"].dtype == np.uint8 and ep["action"].shape == (T, 5)
            assert ep["cup_xyz"].shape == (T, 5, 3)
            assert (ep["action"][:2] == 0).all() and (ep["action"][2:10] == np.array(s)).all()
            assert (ep["action"][10:14 + 6 * k] == 0).all()
            assert (ep["phase"][14:14 + 6 * k] == PHASES["swap"]).all()
            final = track_ball(b, q)
            assert ep["ball_slot"][-1] == final
            assert [l["ball_here"] for l in ep["lifts"]] == [int(x == final) for x in t]
            assert ep["lifts"][0]["onset_frame"] == 14 + 6 * k == context_length(cfg, k)
            for lift in ep["lifts"]:
                o = lift["onset_frame"]
                assert (ep["action"][o:o + 8] == np.eye(5, dtype=np.uint8)[lift["slot"]]).all()
                assert (ep["action"][o + 8:o + 12] == 0).all()
                assert np.isclose(ep["cup_xyz"][o, :, 2].max(), cfg["cup_rest_z"])
                assert np.isclose(ep["cup_xyz"][o + 4:o + 8, :, 2].max(), cfg["cup_up_z"])
            assert ep["start_shown"] == int(start_type(b, s) != "empty")


def test_hand_worked_5_cups(cfgs):
    cfg = cfgs[3]
    # ball 0 -> (0,4) -> 4 -> (3,4) -> 3 -> (1,2) stays 3; lift 3 then 0
    ep = build_episode(cfg, 0, (1, 0, 0, 0, 0), [(0, 4), (3, 4), (1, 2)], (3, 0))
    assert [(l["slot"], l["onset_frame"], l["ball_here"]) for l in ep["lifts"]] == [(3, 32, 1), (0, 44, 0)]
    assert ep["ball_slot"][14:20].tolist() == [0, 0, 0, 0, 0, 4]
    assert ep["ball_slot"][20:26].tolist() == [4, 4, 4, 4, 4, 3]
    assert (ep["ball_slot"][26:] == 3).all() and len(ep["action"]) == 16 + 18 + 24
    xs = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    assert np.allclose(ep["cup_xyz"][0, :, 0], xs)
    assert np.isclose(ep["ball_xyz"][-1, 0], xs[3])
    # the swapped cups arc +-0.12 in y; a 0<->4 swap takes 6 frames like an adjacent one
    assert np.isclose(np.abs(ep["cup_xyz"][14:20, :, 1]).max(), 0.12 * np.sin(np.pi * 0.648), atol=1e-6)
    with pytest.raises(ValueError):
        build_episode(cfg, 0, (1, 1, 1), [], (0,))                          # a 3-cup start action
    with pytest.raises(ValueError):
        build_episode(cfg, 5, (1,) * 5, [], (0,))


def test_recorder_layout_5_cups(cfgs, tmp_path):
    cfg = cfgs[3]
    specs = [(0, (1,) * 5, ((0, 4), (1, 3), (2, 4)), (4, 0, 1)), (3, one_hot(1, 5), ((0, 1), (0, 2), (3, 4)), (2,))]
    eps = [build_episode(cfg, *s) for s in specs]
    total = sum(len(e["action"]) for e in eps)
    rec = ShellgameRecorder(tmp_path / "s.zarr", 8, total, 3, None, chunk_frames=16, n_cups=5)
    for ep in eps:
        rec.add_episode(ep)
    rec.finalize({"split": "test"})
    z = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
    assert z["action"].shape == (total, 5) and z["start_action"].shape == (2, 5)
    assert z["swap_pairs"].shape == (2, 3, 2) and z["end_lifts"][:].tolist() == [[4, 0, 1], [2, -1, -1]]
    assert z.attrs["n_cups"] == 5 and z["start_shown"][:].tolist() == [1, 0]
    assert [read_episode_spec(z, e) for e in range(2)] == specs


# ---------------------------------------------------------------- eval list and branches

def test_eval_counts_unique_and_starts(eval_cfg):
    eps = eval_v2_episodes(eval_cfg["seed"], eval_cfg["per_n"], eval_cfg["max_swaps"], 5, "balanced")
    assert len(eps) == 1911 and eps == eval_v2_episodes(1, 64, 30, 5, "balanced")
    by_n = Counter(len(q) for _, _, q in eps)
    assert by_n == {0: 5, 1: 50, **{n: 64 for n in range(2, 31)}}
    assert [len(q) for _, _, q in eps] == sorted(len(q) for _, _, q in eps)
    for n in range(31):
        pairs = [(b, q) for b, _, q in eps if len(q) == n]
        assert len(set(pairs)) == len(pairs)
        if n <= 1:
            assert set(pairs) == {decode_pair_index(n, i, 5) for i in range(pair_count(n, 5))}
        n_all = sum(s == (1,) * 5 for _, s, q in eps if len(q) == n)
        assert n_all == (len(pairs) + 1) // 2                                # exactly half each (extra: lift all)
    assert all(s == (1,) * 5 or s == one_hot(b, 5) for b, s, _ in eps)
    assert all(p in slot_pairs(5) for _, _, q in eps for p in q)


def test_eval_branches_5(eval_cfg):
    for spec in [(2, (1,) * 5, ()), (4, one_hot(4, 5), ((0, 4),)), (1, one_hot(1, 5), ((1, 3), (0, 3), (2, 4)))]:
        v = build_eval_v2_episode(eval_cfg, *spec)
        n = len(spec[2])
        assert v["context_len"] == 14 + 6 * n and len(v["branches"]) == 5
        assert v["context"]["action"].shape == (14 + 6 * n, 5)
        assert v["final_slot"] == track_ball(spec[0], spec[2])
        for s, b in enumerate(v["branches"]):
            want = np.zeros((L, 5), np.uint8)
            want[:UP + SHOWN, s] = 1
            assert b["slot"] == s and (b["action"] == want).all()
            assert b["ball_here"] == int(s == v["final_slot"])
            ep = build_episode(eval_cfg, spec[0], spec[1], spec[2], (s,))
            assert np.array_equal(ep["cup_xyz"][v["context_len"]:v["context_len"] + L], b["cup_xyz"])


def test_eval_recorder_5(eval_cfg, tmp_path):
    vs = [build_eval_v2_episode(eval_cfg, 0, (1,) * 5, ((0, 4),)), build_eval_v2_episode(eval_cfg, 3, one_hot(3, 5), ())]
    total = sum(v["context_len"] for v in vs)
    rec = ShellgameEvalV2Recorder(tmp_path / "e.zarr", 8, total, 2, L, 30, None, n_cups=5)
    for v in vs:
        rec.add_episode(v)
    rec.finalize({})
    z = zarr.open_group(str(tmp_path / "e.zarr"), mode="r")
    assert z["branches"]["rgb"].shape == (2, 5, L, 8, 8, 3) and z["branches"]["action"].shape == (2, 5, L, 5)
    assert z["branches"]["ball_here"][:].tolist() == [[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]]
    assert z.attrs["n_questions"] == 10 and z.attrs["n_cups"] == 5 and z["swap_pairs"].shape == (2, 30, 2)


# ---------------------------------------------------------------- loader and scorer on synthetic 5-cup stores

COLS5 = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0))


def write_train5(path, lengths, res=64):
    rng = np.random.default_rng(0)
    z = zarr.open_group(str(path), mode="w")
    T = sum(lengths)
    z.create_dataset("rgb", data=rng.integers(0, 256, (T, res, res, 3), dtype=np.uint8), chunks=(64, res, res, 3))
    a = np.zeros((T, 5), np.uint8)
    a[::7, 2] = 1
    z.create_dataset("action", data=a)
    z.create_dataset("episode_ends", data=np.cumsum(lengths))
    z.create_dataset("n_swaps", data=np.full(len(lengths), 3, np.uint8))
    z.attrs.update({"resolution": res, "complete": True, "n_cups": 5})
    return path


def test_loader_5_cups(tmp_path):
    from torch.utils.data import DataLoader

    from info_gathering.dataset_shellgame import ShellgameEpisodes

    lengths = [46, 58, 70, 52]
    ds = ShellgameEpisodes(write_train5(tmp_path / "t.zarr", lengths), 64, tmp_path / "cache", pad_to=70)
    assert ds.action_dim == 5 and len(ds) == 4
    batch = next(iter(DataLoader(ds, batch_size=4)))
    assert batch["image"].shape == (4, 70, 64, 64, 3) and batch["image"].dtype == torch.uint8
    assert batch["action"].shape == (4, 70, 5) and batch["prev_action"].shape == (4, 70, 5)
    assert batch["mask"].sum(1).tolist() == lengths
    assert (batch["action"][0, 46:] == 0).all()
    with pytest.raises(ValueError):
        ShellgameEpisodes(tmp_path / "t.zarr", 64, tmp_path / "cache", pad_to=60)       # never crops


def write_v2_store5(path, specs, res=64, seed=0):
    """Synthetic 5-cup eval-v2 store (as test_shellgame_eval_v2.write_v2_store, 5 branches, 5-bit actions)."""
    rng = np.random.default_rng(seed)
    z = zarr.open_group(str(path), mode="w")
    E = len(specs)
    rgbs, actions, ctx_lens = [], [], []
    br = rng.integers(0, 256, (E, 5, L, res, res, 3), dtype=np.uint8)
    br[..., 2] = 255
    br_action = np.zeros((E, 5, L, 5), np.uint8)
    here = np.zeros((E, 5), np.uint8)
    for e, (n, final) in enumerate(specs):
        c = 14 + 6 * n
        rgb = rng.integers(0, 256, (c, res, res, 3), dtype=np.uint8)
        rgb[..., 2] = 255
        rgb[:, 0, 0, 0] = e
        action = np.zeros((c, 5), np.uint8)
        action[2:10] = 1
        rgbs.append(rgb), actions.append(action), ctx_lens.append(c)
        for s in range(5):
            br_action[e, s, :UP + SHOWN, s] = 1
        here[e, final] = 1
        r0, r1, c0, c1 = slot_regions(res, COLS5)[final]
        cy, cx = (r0 + r1) // 2, (c0 + c1) // 2
        br[e, final, UP:UP + SHOWN, cy - 3:cy + 3, cx - 3:cx + 3] = (250, 230, 30)
    z.create_dataset("rgb", data=np.concatenate(rgbs), chunks=(64, res, res, 3))
    z.create_dataset("action", data=np.concatenate(actions))
    z.create_dataset("episode_ends", data=np.cumsum(ctx_lens).astype(np.int64))
    z.create_dataset("context_len", data=np.array(ctx_lens, np.int32))
    z.create_dataset("n_swaps", data=np.array([n for n, _ in specs], np.uint8))
    z.create_dataset("final_slot", data=np.array([f for _, f in specs], np.uint8))
    z.create_dataset("ball_start", data=np.zeros(E, np.uint8))
    z.create_dataset("start_action", data=np.ones((E, 5), np.uint8))
    g = z.create_group("branches")
    g.create_dataset("rgb", data=br, chunks=(4, 5, L, res, res, 3))
    g.create_dataset("action", data=br_action)
    g.create_dataset("ball_here", data=here)
    z.attrs.update({"resolution": res, "fps": 20, "complete": True, "layout": "eval_v2", "n_cups": 5,
                    "detector_slot_cols": [list(c) for c in COLS5]})
    return path


class Oracle5:
    """Returns the real branch frames (reads the episode off pixel (0, 0) of the context); 'ball_everywhere' paints
    a ball under every lifted cup."""

    device = torch.device("cpu")

    def __init__(self, real, mode="oracle"):
        self.real, self.mode = real, mode

    def observe(self, batch):
        ep = batch["image"][:, :, 0, 0, 0].float()[..., None]
        return TensorDict({"stoch": ep, "deter": ep}, batch_size=ep.shape[:2])

    def imagine(self, context, prev_action):
        assert prev_action.shape[-1] == 5 and (prev_action[:, 0] == 0).all()
        ep = context["stoch"][:, -1, 0].long()
        slot = prev_action[:, 1].argmax(-1)
        T = prev_action.shape[1]
        return TensorDict({"ep": ep[:, None].expand(-1, T), "slot": slot[:, None].expand(-1, T),
                           "noise": torch.rand(len(ep), T)}, batch_size=prev_action.shape[:2])

    def render(self, latents):
        ep, slot = latents["ep"][:, 0].numpy(), latents["slot"][:, 0].numpy()
        frames = self.real[ep, slot].copy()
        if self.mode == "ball_everywhere":
            for i, s in enumerate(slot):
                r0, r1, c0, c1 = slot_regions(frames.shape[-2], COLS5)[s]
                frames[i, UP:UP + SHOWN, (r0 + r1) // 2 - 3:(r0 + r1) // 2 + 3,
                       (c0 + c1) // 2 - 3:(c0 + c1) // 2 + 3] = (250, 230, 30)
        if self.mode == "random":                     # a ball with probability 1/2, per rollout (uses the noise)
            keep = latents["noise"][:, 0].numpy() < 0.5
            frames[~keep, ..., 0] = 0
        return torch.from_numpy(frames).float() / 255.0


@pytest.fixture()
def v2_store5(tmp_path):
    specs = [(n, (n + e) % 5) for n in (0, 1, 4, 12) for e in range(5)]
    return write_v2_store5(tmp_path / "v25.zarr", specs)


def test_store_slot_cols():
    assert store_slot_cols({}) == ((0.0, 0.375), (0.375, 0.625), (0.625, 1.0))
    assert store_slot_cols({"n_cups": 5, "detector_slot_cols": COLS5}) == COLS5
    with pytest.raises(ValueError):
        store_slot_cols({"n_cups": 5})
    assert v2_reference(3) == {"f1": 0.5, "exact_find": 1 / 3, "accuracy": 2 / 3}
    assert v2_reference(5) == pytest.approx({"f1": 1 / 3, "exact_find": 0.2, "accuracy": 0.8})


def test_real_future_model_scores_one_5(v2_store5, tmp_path):
    ev = ShellgameEvalV2(v2_store5, 64, tmp_path / "cache")
    assert ev.n_cups == 5 and ev.cols == COLS5 and (ev.up, ev.shown) == (UP, SHOWN)
    rows, examples = ev.run(Oracle5(ev.real), K=4, batch_size=3, example_episodes=[0, 7])
    assert len(rows) == 5 * 20 and {r["slot"] for r in rows} == set(range(5))
    assert all(r["majority_ball"] == r["sample0_ball"] == r["label"] == r["real_ball"] for r in rows)
    assert examples[0]["imagined"].shape == (5, L, 64, 64, 3)
    per_n, buckets = summarize_v2(rows, n_boot=100)
    for r in per_n + buckets:
        assert r["f1"] == r["exact_find"] == r["accuracy"] == 1.0 and r["n_questions"] == 5 * r["n_episodes"]


def test_ball_everywhere_scores_the_5_cup_references(v2_store5, tmp_path):
    ev = ShellgameEvalV2(v2_store5, 64, tmp_path / "cache")
    rows, _ = ev.run(Oracle5(ev.real, "ball_everywhere"), K=1, batch_size=8)
    _, buckets = summarize_v2(rows, n_boot=100, sources=("majority",))
    every = next(r for r in buckets if r["bucket"] == "0-12")
    assert every["f1"] == pytest.approx(1 / 3) and every["exact_find"] == 0.0 and every["accuracy"] == pytest.approx(0.2)


def test_imagine_detect_matches_full_decode(v2_store5, tmp_path):
    """The chunked decode + detection gives exactly the counts and rollout-0 frames of decoding everything."""
    ev = ShellgameEvalV2(v2_store5, 64, tmp_path / "cache")
    model = Oracle5(ev.real, "random")
    members = ev.episodes[ev.context_len[ev.episodes] == 14 + 6 * 4]
    batch, last = ev.batch(members, 14 + 6 * 4, "cpu")
    post = model.observe(batch)
    ba = torch.from_numpy(ev.branch_action[members])
    K = 16
    torch.manual_seed(0)
    full = imagine_branches(model, post, last, ba, K)                                     # (B, 5, K, L, H, W, 3)
    slots = torch.arange(5)[None].expand(len(members), 5)
    want = detect_slots(full, slots[..., None].expand(-1, -1, K), UP, SHOWN, cols=COLS5)
    torch.manual_seed(0)
    px, first = imagine_detect(model, post, last, ba, K, slots, UP, SHOWN, cols=COLS5, chunk=7)
    assert torch.equal(px, want) and torch.equal(first, full[:, :, 0])
    assert 0 < (px > 10).float().mean() < 1                                               # the noise did something

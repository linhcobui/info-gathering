"""Shell game episode lists, labels and store layout (docs/SHELLGAME_DATA.md)."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
import zarr

from info_gathering.shellgame import (END_SEQUENCES, PHASES, SLOT_PAIRS, START_ACTIONS, ShellgameRecorder,
                                      build_episode, decode_eval_index, episode_length, eval_episodes,
                                      read_episode_spec, shown_starts, start_shown, track_ball, train_episodes)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(ROOT / "configs/shellgame/train.yaml"))


@pytest.fixture(scope="module")
def eval_cfg():
    return yaml.safe_load(open(ROOT / "configs/shellgame/eval.yaml"))


def test_train_counts_and_uniqueness():
    eps = train_episodes(3)
    assert len(eps) == 7200
    assert len(set(eps)) == 7200
    assert Counter(len(e[2]) for e in eps) == {0: 180, 1: 540, 2: 1620, 3: 4860}
    assert len(END_SEQUENCES) == 15 and len(set(END_SEQUENCES)) == 15
    assert Counter(len(t) for t in END_SEQUENCES) == {1: 3, 2: 6, 3: 6}


def test_train_order_is_a_fixed_shuffle(cfg):
    import generate_shellgame as g

    a, b = g.episode_list(cfg), g.episode_list(cfg)
    assert a == b and a != train_episodes(3) and sorted(a) == sorted(train_episodes(3))


def test_eval_counts_distinct_and_shown(eval_cfg):
    eps = eval_episodes(1, 64, 30)
    assert len(eps) == 1984
    assert eps == eval_episodes(1, 64, 30)                     # seeded
    assert eps != eval_episodes(2, 64, 30)
    by_n = Counter(len(e[2]) for e in eps)
    assert by_n == {n: 64 for n in range(31)}
    assert [len(e[2]) for e in eps] == sorted(len(e[2]) for e in eps)   # ordered by n
    for n in range(31):
        group = [e for e in eps if len(e[2]) == n]
        assert len(set(group)) == 64
    assert all(start_shown(b, s) for b, s, _, _ in eps)
    # with n <= 3 they are training episodes (no slack)
    train = set(train_episodes(3))
    assert all(e in train for e in eps if len(e[2]) <= 3)


def test_eval_index_decoding_is_a_bijection():
    for n in (0, 1, 2):
        total = 90 * 3 ** n
        decoded = [decode_eval_index(n, i) for i in range(total)]
        assert len(set(decoded)) == total
        assert all(len(d[2]) == n and start_shown(d[0], d[1]) for d in decoded)
    assert len(shown_starts()) == 6


def test_start_shown_logic():
    for ball in range(3):
        assert start_shown(ball, (1, 1, 1)) == 1
        for s in range(3):
            single = tuple(int(k == s) for k in range(3))
            assert start_shown(ball, single) == int(s == ball)


def test_episode_lengths_and_actions(cfg):
    for b, s, q, t in train_episodes(3)[::37]:
        ep = build_episode(cfg, b, s, q, t)
        T = len(ep["action"])
        assert T == episode_length(cfg, len(q), len(t)) == 16 + 6 * len(q) + 12 * len(t)
        assert ep["action"].dtype == np.uint8 and ep["action"].shape == (T, 3)
        assert (ep["action"][:2] == 0).all()
        assert (ep["action"][2:10] == np.array(s)).all()       # start action for 4 up + 4 shown
        assert (ep["action"][10:14 + 6 * len(q)] == 0).all()
        for lift in ep["lifts"]:
            o = lift["onset_frame"]
            assert (ep["action"][o:o + 8] == np.eye(3, dtype=np.uint8)[lift["slot"]]).all()
            assert (ep["action"][o + 8:o + 12] == 0).all()
            assert (ep["phase"][o:o + 8] == PHASES["end_lift"]).all()
            # the cup is still down on the onset frame and fully up on the shown frames
            assert np.isclose(ep["cup_xyz"][o, :, 2].max(), cfg["cup_rest_z"])
            assert np.isclose(ep["cup_xyz"][o + 4:o + 8, :, 2].max(), cfg["cup_up_z"])
        assert (ep["action"][-2:] == 0).all() and (ep["phase"][-2:] == PHASES["tail"]).all()


def test_ball_here_hand_worked(cfg):
    # ball starts in slot 0; swap 0<->1 takes it to 1, swap 1<->2 takes it to 2; then lift 2, 0, 1
    ep = build_episode(cfg, 0, (1, 1, 1), [(0, 1), (1, 2)], (2, 0, 1))
    assert [(l["k"], l["slot"], l["onset_frame"], l["ball_here"]) for l in ep["lifts"]] == \
        [(1, 2, 26, 1), (2, 0, 38, 0), (3, 1, 50, 0)]
    assert ep["start_shown"] == 1 and len(ep["action"]) == 64
    # ball_slot during a swap: start slot until the swap's last frame
    assert ep["ball_slot"][14:20].tolist() == [0, 0, 0, 0, 0, 1]
    assert ep["ball_slot"][20:26].tolist() == [1, 1, 1, 1, 1, 2]
    assert (ep["ball_slot"][26:] == 2).all()

    # ball in the middle, 0<->2 leaves it alone; a single start lift of the left cup misses it
    ep = build_episode(cfg, 1, (1, 0, 0), [(0, 2)], (1,))
    assert [l["ball_here"] for l in ep["lifts"]] == [1] and ep["start_shown"] == 0

    # 2 -> 0 -> 1 -> 1
    ep = build_episode(cfg, 2, (0, 0, 1), [(0, 2), (0, 1), (0, 2)], (0, 1))
    assert [l["ball_here"] for l in ep["lifts"]] == [0, 1] and ep["start_shown"] == 1
    assert track_ball(2, [(0, 2), (0, 1), (0, 2)]) == 1


def test_ball_here_matches_tracking_everywhere(cfg):
    for b, s, q, t in train_episodes(3)[::11]:
        ep = build_episode(cfg, b, s, q, t)
        final = track_ball(b, q)
        assert [l["ball_here"] for l in ep["lifts"]] == [int(x == final) for x in t]


def test_build_episode_rejects_bad_input(cfg):
    with pytest.raises(ValueError):
        build_episode(cfg, 0, (1, 1, 0), [], (0,))
    with pytest.raises(ValueError):
        build_episode(cfg, 0, (1, 1, 1), [], (0, 0))
    with pytest.raises(ValueError):
        build_episode(cfg, 0, (1, 1, 1), [(1, 1)], (0,))


def test_recorder_layout(cfg, tmp_path):
    specs = [(0, (1, 1, 1), ((0, 1), (1, 2)), (2, 0, 1)), (1, (1, 0, 0), (), (1,))]
    eps = [build_episode(cfg, *s) for s in specs]
    total = sum(len(e["action"]) for e in eps)
    rec = ShellgameRecorder(tmp_path / "s.zarr", 8, total, 3, None, chunk_frames=16)
    for ep in eps:
        rec.add_episode(ep)
    rec.finalize({"split": "test"})
    with pytest.raises(Exception):
        ShellgameRecorder(tmp_path / "s.zarr", 8, total, 3, None)      # never overwrites
    z = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
    assert z["rgb"].shape == (total, 8, 8, 3) and z["rgb"].dtype == np.uint8
    assert z["action"].shape == (total, 3) and z["action"].dtype == np.uint8
    for k in ("phase", "ball_slot"):
        assert z[k].shape == (total,) and z[k].dtype == np.uint8
    assert z["episode_ends"][:].tolist() == [64, 92]
    assert z["swap_pairs"].shape == (2, 3, 2) and z["swap_pairs"][1].tolist() == [[-1, -1]] * 3
    assert z["end_lifts"][:].tolist() == [[2, 0, 1], [1, -1, -1]]
    assert z["start_action"][:].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert z["start_shown"][:].tolist() == [1, 0] and z["n_swaps"][:].tolist() == [2, 0]
    assert z["lifts/episode"][:].tolist() == [0, 0, 0, 1]
    assert z["lifts/ball_here"][:].tolist() == [1, 0, 0, 1]
    assert z["lifts/onset_frame"][:].tolist() == [26, 38, 50, 14]
    assert [read_episode_spec(z, e) for e in range(2)] == specs
    assert z.attrs["phases"] == PHASES and z.attrs["n_lifts"] == 4


def test_constants():
    assert SLOT_PAIRS == ((0, 1), (0, 2), (1, 2))
    assert START_ACTIONS == ((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1))


def test_between_swap_gaps():
    """Variable slack: still no-op frames between swaps; labels and ball positions unchanged otherwise."""
    from info_gathering.shellgame import PHASES, draw_gaps
    cfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
    q = [(0, 1), (1, 2), (0, 2)]
    base = build_episode(cfg, 0, (1, 1, 1), q, (2,))
    ep = build_episode(cfg, 0, (1, 1, 1), q, (2,), gaps=(3, 7))
    assert len(ep["phase"]) == len(base["phase"]) + 10 == episode_length(cfg, 3, 1, gaps=(3, 7))
    assert (ep["phase"] == PHASES["slack"]).sum() == 10 and (ep["action"][ep["phase"] == PHASES["slack"]] == 0).all()
    assert ep["ball_slot"][-1] == base["ball_slot"][-1]
    assert build_episode(cfg, 0, (1, 1, 1), q, (2,), gaps=(0, 0))["phase"].tolist() == base["phase"].tolist()
    with pytest.raises(ValueError):
        build_episode(cfg, 0, (1, 1, 1), q, (2,), gaps=(1,))
    g = draw_gaps(np.random.default_rng(0), 4, 0, 10)
    assert len(g) == 3 and all(0 <= x <= 10 for x in g)

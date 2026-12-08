"""The 0-5 swap training store's sampler (configs/shellgame/train05.yaml, docs/SHELLGAME_DATA.md section 2b):
7,200 episodes drawn uniformly without replacement from all 65,520 tuples of 0-5 swaps, master seed 0."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
import zarr

from info_gathering.shellgame import (END_SEQUENCES, START_ACTIONS, build_episode, episode_length, read_episode_spec,
                                      train_episode_list, train_episodes, train_space_size)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg05():
    return yaml.safe_load(open(ROOT / "configs/shellgame/train05.yaml"))


@pytest.fixture(scope="module")
def eps05(cfg05):
    return train_episode_list(cfg05["seed"], cfg05["max_swaps"], cfg05["n_episodes"])


def test_config(cfg05):
    base = yaml.safe_load(open(ROOT / "configs/shellgame/train.yaml"))
    assert (cfg05["split"], cfg05["seed"], cfg05["max_swaps"], cfg05["n_episodes"]) == ("train", 0, 5, 7200)
    diff = {k for k in set(base) | set(cfg05) if base.get(k) != cfg05.get(k)}
    assert diff == {"max_swaps", "n_episodes", "zarr_path", "video_dir"}     # all else as the 0-3 store


def test_space_size():
    assert train_space_size(3) == len(train_episodes(3)) == 7200
    assert train_space_size(5) == len(train_episodes(5)) == 180 * (1 + 3 + 9 + 27 + 81 + 243) == 65520


def test_counts_and_uniqueness(eps05):
    assert len(eps05) == 7200
    assert len(set(eps05)) == 7200                                     # without replacement
    space = set(train_episodes(5))
    assert all(e in space for e in eps05)
    by_n = Counter(len(e[2]) for e in eps05)
    assert set(by_n) == set(range(6))
    for n in range(6):                                                 # proportional to 3^n, within 4 sd
        p = 180 * 3 ** n / 65520
        sd = (7200 * p * (1 - p) * (65520 - 7200) / 65519) ** 0.5
        assert abs(by_n[n] - 7200 * p) < 4 * sd, (n, by_n[n], 7200 * p)
    for key, values in ((lambda e: e[0], range(3)), (lambda e: e[1], START_ACTIONS), (lambda e: e[3], END_SEQUENCES)):
        c = Counter(key(e) for e in eps05)
        assert set(c) == set(values)
        p = 1 / len(values)
        sd = (7200 * p * (1 - p) * (65520 - 7200) / 65519) ** 0.5
        assert all(abs(c[v] - 7200 * p) < 4 * sd for v in values)


def test_determinism_from_seed(eps05):
    assert train_episode_list(0, 5, 7200) == eps05
    other = train_episode_list(1, 5, 7200)
    assert other != eps05 and len(set(other) & set(eps05)) < 1500   # overlap ~ 7200 * 7200 / 65520 = 791


def test_generator_episode_list(cfg05, eps05):
    import generate_shellgame as g

    assert g.episode_list(cfg05) == eps05
    base = yaml.safe_load(open(ROOT / "configs/shellgame/train.yaml"))
    full = g.episode_list(base)                                         # the 0-3 store: every tuple, shuffled
    order = np.random.default_rng(0).permutation(7200)
    assert full == [train_episodes(3)[i] for i in order]


def test_full_space_is_a_permutation():
    a = train_episode_list(0, 5, None)
    assert len(a) == 65520 and sorted(a) == sorted(train_episodes(5)) and a == train_episode_list(0, 5, 65520)
    # above the space (variable-slack stores): every tuple once more per full copy, the remainder without replacement
    from collections import Counter
    c = Counter(train_episode_list(0, 3, 7200 * 2 + 5))
    assert len(c) == 7200 and sorted(Counter(c.values()).items()) == [(2, 7195), (3, 5)]
    with pytest.raises(ValueError):
        train_episode_list(0, 5, 0)


def test_longest_episode_is_82(cfg05, eps05):
    assert episode_length(cfg05, 5, 3) == 16 + 6 * 5 + 12 * 3 == 82
    assert max(episode_length(cfg05, len(q), len(t)) for _, _, q, t in eps05) == 82
    ep = build_episode(cfg05, 0, (1, 1, 1), ((0, 1), (1, 2), (0, 2), (0, 1), (1, 2)), (2, 0, 1))
    assert len(ep["action"]) == 82 and ep["action"].shape == (82, 3)


def test_matches_existing_03_store():
    """The refactored train list reproduces the 0-3 store's stored order (skipped if the store is absent)."""
    path = ROOT / "data/shellgame_train.zarr"
    if not path.exists():
        pytest.skip("no data/shellgame_train.zarr")
    z = zarr.open_group(str(path), mode="r")
    picks = range(0, 7200, 97)
    want = train_episode_list(0, 3, None)
    assert [read_episode_spec(z, e) for e in picks] == [want[e] for e in picks]

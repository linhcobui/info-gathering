"""Drawercube streams for sequential truncated BPTT, and the carried RSSM state in R2DreamerWM."""
import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf

from drawercube.streams import EpisodeStreams, HoldoutWindows

LENGTHS = [300, 100, 50, 400, 120, 260]          # the last one is held out


@pytest.fixture
def store(tmp_path):
    n = sum(LENGTHS)
    idx = np.arange(n)
    rgb = np.zeros((n, 64, 64, 3), np.uint8)
    rgb[..., 0] = (idx % 256)[:, None, None]
    rgb[..., 1] = (idx // 256)[:, None, None]       # frame index recoverable from the pixels
    action = np.zeros((n, 5), np.float32)
    action[:, 0] = idx                               # action[t] carries t
    g = zarr.open_group(str(tmp_path / "dc.zarr"), mode="w")
    g.create_dataset("rgb", data=rgb, chunks=(64, 64, 64, 3))
    g.create_dataset("action", data=action)
    g.create_dataset("episode_ends", data=np.cumsum(LENGTHS).astype(np.int64))
    g.attrs["complete"] = True
    return tmp_path / "dc.zarr"


def frame_ids(image):
    return image[..., 0, 0, 0].long() + 256 * image[..., 0, 0, 1].long()


def test_streams_continue_rows_and_mark_episode_starts(store):
    ends = np.cumsum(LENGTHS)
    starts = np.r_[0, ends[:-1]]
    ds = EpisodeStreams(store, batch_size=2, window=64, holdout_last=1, seed=0)
    it = iter(ds)
    batches = [next(it) for _ in range(40)]
    for row in range(2):
        ids = torch.cat([frame_ids(b["image"][row]) for b in batches]).numpy()
        first = torch.cat([b["is_first"][row] for b in batches]).numpy()
        prev = torch.cat([b["prev_action"][row, :, 0] for b in batches]).numpy()
        ep = np.searchsorted(ends, ids, side="right")
        assert (ep != len(LENGTHS) - 1).all()                     # never a held-out episode
        np.testing.assert_array_equal(first, np.isin(ids, starts))  # is_first exactly at episode starts
        step = np.diff(ids)
        assert ((step == 1) | first[1:]).all()                     # consecutive inside an episode
        np.testing.assert_array_equal(prev[~first], ids[~first] - 1)   # action[t-1] leads into frame t
        assert (prev[first] == 0).all()
        # a full pass visits every training episode once, start to end
        whole = [e for e in range(len(LENGTHS) - 1)]
        seen = set(ep[first])
        assert set(whole) <= seen
    assert all(b["mask"].all() for b in batches)


def test_rows_start_on_different_episodes(store):
    b = next(iter(EpisodeStreams(store, batch_size=2, window=16, holdout_last=1)))
    ids = frame_ids(b["image"])[:, 0]
    assert b["is_first"][:, 0].all() and ids[0] != ids[1]


def test_holdout_windows(store):
    hw = HoldoutWindows(store, window=64, holdout_last=1, n_episodes=4)
    start = sum(LENGTHS[:-1])
    assert len(hw) == LENGTHS[-1] // 64
    item = hw[1]
    np.testing.assert_array_equal(frame_ids(item["image"]).numpy(), np.arange(start + 64, start + 128))
    assert item["is_first"][0] and not item["is_first"][1:].any() and item["prev_action"][0].abs().sum() == 0


def test_carry_state_is_used_by_the_next_step():
    from world_model.models.r2dreamer.model import R2DreamerWM

    torch.manual_seed(0)
    native = OmegaConf.create({"size": "size12M", "overrides": {"rep_loss": "dreamer", "compile": False}})
    wm = R2DreamerWM(action_dim=5, image_size=64, native=native, device="cpu", carry_state=True)
    B, T = 2, 4
    batch = dict(image=torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8),
                 prev_action=torch.zeros(B, T, 5), is_first=torch.zeros(B, T, dtype=torch.bool),
                 mask=torch.ones(B, T, dtype=torch.bool))
    batch["is_first"][:, 0] = True
    wm.train_step(batch)
    carry = wm._carry
    assert carry is not None and carry[0].dtype == torch.float32 and carry[1].shape[0] == B
    assert carry[1].abs().sum() > 0                                     # a real state, not the zero init
    seen = {}
    real_update = wm.agent.update

    def spy(buffer):
        seen["initial"] = buffer.sample()[2]
        return real_update(buffer)

    wm.agent.update = spy
    batch["is_first"][:] = False
    wm.train_step(batch)
    torch.testing.assert_close(seen["initial"][1], carry[1])
    assert not torch.equal(wm._carry[1], carry[1])                     # advanced to the new window's last step


def test_carry_state_with_gradient_accumulation():
    from world_model.models.r2dreamer.model import R2DreamerWM

    torch.manual_seed(0)
    native = OmegaConf.create({"size": "size12M", "overrides": {"rep_loss": "dreamer", "compile": False,
                                                                "accum_steps": 2}})
    wm = R2DreamerWM(action_dim=5, image_size=64, native=native, device="cpu", carry_state=True)
    B, T = 4, 3
    batch = dict(image=torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8),
                 prev_action=torch.zeros(B, T, 5), is_first=torch.zeros(B, T, dtype=torch.bool),
                 mask=torch.ones(B, T, dtype=torch.bool))
    batch["is_first"][:, 0] = True
    wm.train_step(batch)
    assert wm._carry[0].shape[0] == B and wm._carry[1].shape[0] == B   # both accumulation chunks, in row order

"""DreamerV3 shell-game pipeline: loader (shapes, padding, mask), loss mask, eval indexing and detector.

Synthetic stores in the docs/SHELLGAME_DATA.md section-4 layout, written to pytest's tmp_path.
"""
import numpy as np
import pytest
import torch
import zarr

from info_gathering.dataset_shellgame import ShellgameEpisodes, shellgame_datasets
from info_gathering.shellgame_score import ShellgameEval, slot_ball_pixels, slot_regions, summarize

SETTLE, UP, SHOWN, DOWN, SWAP, TAIL = 2, 4, 4, 4, 6, 2


def episode(rng, n_swaps, end_lifts, res, start=(1, 1, 1)):
    """Frames with no ball colour anywhere, actions per the spec timing, and a painted ball at shown frames."""
    T = SETTLE + (UP + SHOWN + DOWN) + SWAP * n_swaps + (UP + SHOWN + DOWN) * len(end_lifts) + TAIL
    rgb = rng.integers(0, 256, (T, res, res, 3), dtype=np.uint8)
    rgb[..., 2] = 255                                          # blue channel max -> yellowness <= 0
    action = np.zeros((T, 3), np.uint8)
    action[SETTLE:SETTLE + UP + SHOWN] = start
    lifts = []
    t = SETTLE + UP + SHOWN + DOWN + SWAP * n_swaps
    for k, slot in enumerate(end_lifts, start=1):
        action[t:t + UP + SHOWN, slot] = 1
        here = int(rng.integers(2))
        if here:
            r0, r1, c0, c1 = slot_regions(res)[slot]
            cy, cx = (r0 + r1) // 2, (c0 + c1) // 2
            rgb[t + UP:t + UP + SHOWN, cy - 4:cy + 4, cx - 4:cx + 4] = (250, 230, 30)
        lifts.append((k, slot, t, here))
        t += UP + SHOWN + DOWN
    return rgb, action, lifts


def write_store(path, specs, res, seed=0, onset_global=False):
    rng = np.random.default_rng(seed)
    z = zarr.open_group(str(path), mode="w")
    rgbs, actions, ends, n_sw, L = [], [], [], [], {k: [] for k in ("episode", "k", "slot", "onset_frame", "ball_here")}
    total = 0
    for e, (n, end_lifts) in enumerate(specs):
        rgb, action, lifts = episode(rng, n, end_lifts, res)
        for k, slot, onset, here in lifts:
            for key, v in zip(L, (e, k, slot, onset + (total if onset_global else 0), here)):
                L[key].append(v)
        rgbs.append(rgb), actions.append(action), n_sw.append(n)
        total += len(rgb)
        ends.append(total)
    z.create_dataset("rgb", data=np.concatenate(rgbs), chunks=(64, res, res, 3))
    z.create_dataset("action", data=np.concatenate(actions))
    z.create_dataset("phase", data=np.zeros(total, np.uint8))
    z.create_dataset("ball_slot", data=np.zeros(total, np.uint8))
    z.create_dataset("episode_ends", data=np.array(ends, np.int64))
    z.create_dataset("n_swaps", data=np.array(n_sw, np.uint8))
    g = z.create_group("lifts")
    for k, v in L.items():
        g.create_dataset(k, data=np.array(v, np.int64))
    z.attrs.update({"resolution": res, "fps": 20, "complete": True})
    return path


# lengths: 28 (0 swaps, 1 lift), 46, 70 (3 swaps, 3 lifts)
SPECS = [(0, [2]), (1, [0, 1]), (3, [1, 2, 0]), (2, [0]), (3, [2, 0, 1])]


@pytest.fixture
def store64(tmp_path):
    return write_store(tmp_path / "sg64.zarr", SPECS, 64)


def test_loader_shapes_padding_mask(store64, tmp_path):
    ds, holdout = shellgame_datasets(store64, 64, cache_dir=tmp_path / "cache")
    assert holdout is None and len(ds) == len(SPECS)
    lengths = [16 + 6 * n + 12 * len(e) for n, e in SPECS]
    assert ds.window == max(lengths) == 70
    z = zarr.open_group(str(store64), mode="r")
    for i, n in enumerate(lengths):
        item = ds[i]
        assert item["image"].shape == (70, 64, 64, 3) and item["image"].dtype == torch.uint8
        assert item["action"].shape == (70, 3) and item["prev_action"].shape == (70, 3)
        assert item["mask"].dtype == torch.bool and int(item["mask"].sum()) == n
        assert item["mask"][:n].all() and not item["mask"][n:].any()
        assert int(item["length"]) == n
        s = int(ds.starts[i])
        assert np.array_equal(item["image"][:n].numpy(), z["rgb"][s:s + n])
        assert (item["image"][n:] == item["image"][n - 1]).all()          # final frame repeated
        assert np.array_equal(item["action"][:n].numpy(), z["action"][s:s + n].astype(np.float32))
        assert not item["action"][n:].any()
        assert (item["prev_action"][1:] == item["action"][:-1]).all() and not item["prev_action"][0].any()
        assert item["is_first"][0] and not item["is_first"][1:].any()
    batch = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
    assert batch["image"].shape == (5, 70, 64, 64, 3) and batch["mask"].shape == (5, 70)


def test_loader_resizes_224_through_cache(tmp_path):
    path = write_store(tmp_path / "sg224.zarr", SPECS[:2], 224)
    ds = ShellgameEpisodes(path, 64, cache_dir=tmp_path / "cache")
    assert (tmp_path / "cache" / "sg224_64px.zarr").exists()
    assert ds[0]["image"].shape == (46, 64, 64, 3)
    with pytest.raises(ValueError):
        ShellgameEpisodes(path, 64, cache_dir=tmp_path / "cache", pad_to=30)  # never crops


def test_loader_rejects_incomplete_store(store64, tmp_path):
    zarr.open_group(str(store64), mode="a").attrs["complete"] = False
    with pytest.raises(RuntimeError):
        ShellgameEpisodes(store64, 64, cache_dir=tmp_path / "cache")


@pytest.fixture(scope="module")
def dreamer():
    from world_model.models.r2dreamer.agent import OfflineDreamer
    from world_model.models.r2dreamer.native_config import load_native_config
    import gymnasium as gym

    torch.manual_seed(0)
    cfg = load_native_config("size12M", {"rep_loss": "dreamer", "compile": False}, "cpu")
    obs = gym.spaces.Dict({"image": gym.spaces.Box(0, 255, (64, 64, 3), np.uint8)})
    act = gym.spaces.Box(0.0, 1.0, (3,), np.float32)
    return OfflineDreamer(cfg, obs, act).eval()


def _losses(agent, image, action, mask=None):
    from tensordict import TensorDict

    B, T = image.shape[:2]
    is_first = torch.zeros(B, T, dtype=torch.bool)
    is_first[:, 0] = True
    fields = {"image": image.float() / 255.0, "action": action, "is_first": is_first}
    if mask is not None:
        fields["mask"] = mask
    torch.manual_seed(0)  # the posterior is sampled: same noise for every call
    with torch.no_grad():
        losses, metrics, _ = agent.wm_losses(TensorDict(fields, batch_size=(B, T)), agent.rssm.initial(B))
    return {**losses, **metrics}


def test_mask_zeroes_padded_steps(dreamer):
    g = torch.Generator().manual_seed(0)
    B, n, T = 2, 7, 12
    image = torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8, generator=g)
    action = torch.randint(0, 2, (B, T, 3), generator=g).float()
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :n] = True
    padded = _losses(dreamer, image, action, mask)
    # garbage on the padded steps changes nothing
    image2, action2 = image.clone(), action.clone()
    image2[:, n:] = torch.randint(0, 256, image2[:, n:].shape, dtype=torch.uint8, generator=g)
    action2[:, n:] = 1.0 - action2[:, n:]
    garbage = _losses(dreamer, image2, action2, mask)
    # and the masked loss equals the plain loss on the real steps alone
    truncated = _losses(dreamer, image[:, :n], action[:, :n])
    unmasked = _losses(dreamer, image2, action2)
    assert set(padded) >= {"dyn", "rep", "image"}
    for k in padded:
        assert torch.allclose(padded[k], garbage[k], rtol=1e-5, atol=1e-5), k
        assert torch.allclose(padded[k], truncated[k], rtol=1e-4, atol=1e-4), k
    assert not torch.allclose(unmasked["image"], padded["image"])   # without the mask, padding counts


def test_mask_zeroes_padded_gradients(dreamer):
    from tensordict import TensorDict

    g = torch.Generator().manual_seed(1)
    B, n, T = 2, 6, 10
    image = torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8, generator=g)
    action = torch.randint(0, 2, (B, T, 3), generator=g).float()
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :n] = True
    is_first = torch.zeros(B, T, dtype=torch.bool)
    is_first[:, 0] = True
    # gradient w.r.t. the input frames is exactly zero on padded steps
    pixels = (image.float() / 255.0).requires_grad_(True)
    data = TensorDict({"image": pixels, "action": action, "is_first": is_first, "mask": mask}, batch_size=(B, T))
    losses, _, _ = dreamer.wm_losses(data, dreamer.rssm.initial(B))
    sum(losses.values()).backward()
    assert pixels.grad[:, n:].abs().max() == 0
    assert pixels.grad[:, :n].abs().max() > 0
    dreamer.zero_grad(set_to_none=True)


class _Oracle:
    """Fake world model whose imagination is the real future, found by matching the context's first frame."""

    def __init__(self, ev):
        self.ev, self.device, self.training = ev, torch.device("cpu"), False
        d = ev.data
        self.first = {d.rgb[d.starts[e]].tobytes(): int(e) for e in range(len(d.lengths))}

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def observe(self, batch):
        self.episodes = [self.first[f.cpu().numpy().tobytes()] for f in batch["image"][:, 0]]
        self.onset = batch["image"].shape[1]
        return None

    def imagine(self, post, prev_action):
        return prev_action.shape[1]

    def render(self, horizon):
        d = self.ev.data
        return torch.stack([torch.from_numpy(d.rgb[d.starts[e] + self.onset:d.starts[e] + self.onset + horizon])
                            for e in self.episodes]).float() / 255.0


@pytest.mark.parametrize("onset_global", [False, True])
def test_eval_scores_real_future_perfectly(tmp_path, onset_global):
    specs = [(n, ends) for n in range(5) for ends in ([0], [1, 2], [2, 0, 1], [1])]
    path = write_store(tmp_path / "sg_eval.zarr", specs, 64, seed=3, onset_global=onset_global)
    ev = ShellgameEval(path, 64, cache_dir=tmp_path / "cache")
    assert (ev.up, ev.shown) == (UP, SHOWN)
    assert (ev.first_onset == [SETTLE + UP + SHOWN + DOWN + SWAP * n for n, _ in specs]).all()
    rows, _ = ev.run(_Oracle(ev), batch_size=3)
    assert len(rows) == sum(len(e) for _, e in specs)
    assert all(r["imagined_ball"] == r["label"] == r["gt_ball"] for r in rows)
    table, overall = summarize(rows)
    assert [r["n_swaps"] for r in table] == list(range(5))
    assert overall["first_imagined_overall_f1"] == overall["all_imagined_overall_f1"] == 1.0
    sub = ShellgameEval(path, 64, cache_dir=tmp_path / "cache", per_swap=2, seed=0)
    assert len(sub.episodes) == 10 and set(sub.lifts["episode"]) <= set(sub.episodes)


def test_detector_regions():
    frames = torch.zeros(3, 64, 64, 3)
    frames[..., 2] = 1.0
    for slot, (r0, r1, c0, c1) in enumerate(slot_regions(64)):
        frames[slot, (r0 + r1) // 2, (c0 + c1) // 2] = torch.tensor([1.0, 0.9, 0.1])
    counts = torch.stack([slot_ball_pixels(frames, s) for s in range(3)])   # (slot, frame)
    assert torch.equal(counts, torch.eye(3, dtype=counts.dtype))

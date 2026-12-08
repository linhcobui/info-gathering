"""Full-context SD3 world model: packing, the block mask's equivalence to separate windows, and a trainer smoke run.

Flex attention needs CUDA here, so these tests skip without a GPU.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention runs on CUDA")
DEV = "cuda"


@pytest.fixture
def cache(tmp_path):
    lengths = [60, 45, 70, 33, 52, 64]
    n = sum(lengths)
    rng = np.random.default_rng(0)
    g = zarr.open_group(str(tmp_path / "c.zarr"), mode="w")
    g.create_dataset("latents", data=rng.normal(size=(n, 16, 8, 8)).astype(np.float16))
    g.create_dataset("action", data=rng.normal(size=(n, 5)).astype(np.float32))
    g.create_dataset("episode_ends", data=np.cumsum(lengths).astype(np.int64))
    g.attrs.update(complete=True, vae="test")
    return tmp_path / "c.zarr"


def tiny_model(seed=0, norm_before_rope=True):
    from world_model.models.sd3fm.full_context import FullContextWM, ModelConfig
    torch.manual_seed(seed)
    cfg = ModelConfig(latent_channels=16, latent_size=8, cameras=1, state_dim=1, action_dim=5, width=32, depth=2,
                      heads=2, patch_size=2, temporal_rope=True)
    model = FullContextWM(cfg, norm_before_rope=norm_before_rope).to(DEV).eval()
    with torch.no_grad():                                   # non-trivial QK-norm gains (they start at 1)
        for blk in model.wm.blocks:
            blk.temporal.qnorm.weight.uniform_(0.5, 1.5)
            blk.temporal.knorm.weight.uniform_(0.5, 1.5)
    return model


def run(model, mb, mixed=None, tau=None):
    from world_model.models.sd3fm.full_context import block_mask_for
    mb = {k: v.to(DEV) for k, v in mb.items()}
    bm = block_mask_for(mb["kind"], mb["pos"], mb["start"], mb["seg"], model.n_tokens)
    lat = mb["latents"] if mixed is None else mixed
    t = torch.ones(mb["kind"].shape, device=DEV) if tau is None else tau
    with torch.no_grad():
        return model(lat, mb["actions"], t, mb["pos"], bm)


def test_segments_and_sampler(cache):
    from world_model.models.sd3fm.episodes import ChunkSampler, EpisodeStore, segment
    from world_model.models.sd3fm.full_context import CLEAN, NOISY
    store = EpisodeStore(cache, holdout_last=1)
    sg = segment(store, 2, [35, 3, 19], 16)
    assert (sg["kind"] == CLEAN).sum() == 35 and (sg["pos"][sg["kind"] == CLEAN] == np.arange(35)).all()
    noisy = sg["pos"][sg["kind"] == NOISY]
    np.testing.assert_array_equal(noisy, np.r_[np.arange(3, 19), np.arange(19, 35), np.arange(35, 51)])
    s = ChunkSampler(store, store.train_episodes, chunk=16, chunks_per_step=8, episodes_per_step=2, seed=0)
    for _ in range(20):
        segs = s.step()
        n_target = sum(int((x["kind"] == NOISY).sum()) for x in segs)
        assert 8 * 16 <= n_target < 8 * 16 + 16                          # target frames per step, not chunks
        for x in segs:
            assert (x["pos"][x["kind"] == NOISY] >= 1).all()              # frame 0 is never a target
            ep = np.searchsorted(store.ends, x["frame"][0], side="right")
            assert ep not in store.val_episodes
    s0 = ChunkSampler(store, store.train_episodes, chunk=16, chunks_per_step=8, episodes_per_step=0, seed=1)
    for _ in range(10):
        assert 128 <= sum(int((x["kind"] == NOISY).sum()) for x in s0.step()) < 144


@pytest.mark.parametrize("norm_before_rope", [True, False])
def test_chunk_equals_its_own_window_and_submodule(cache, norm_before_rope):
    """A chunk inside a packed whole-episode sequence gets the same outputs as (a) its own window
    [real 0..s-1 | noisy s..s+15] and (b, submodule order only) the submodule's WorldModel run causally on it."""
    from world_model.models.sd3fm.episodes import EpisodeStore, pack, segment
    from world_model.models.sd3fm.full_context import NOISY
    store = EpisodeStore(cache)
    model = tiny_model(norm_before_rope=norm_before_rope)
    big = pack(store, [segment(store, 2, [3, 19, 35], 16)])[0]
    small = pack(store, [segment(store, 2, [19], 16)])[0]
    g = torch.Generator().manual_seed(0)
    tau_big = torch.where(big["kind"] == NOISY, torch.rand(big["kind"].shape, generator=g), torch.ones(big["kind"].shape))
    mixed_big = big["latents"] + (big["kind"] == NOISY)[..., None, None, None] * torch.randn(big["latents"].shape, generator=g)
    sel_big = (big["kind"] == NOISY) & (big["start"] == 19)
    sel_small = small["kind"] == NOISY
    mixed_small, tau_small = small["latents"].clone(), torch.ones(small["kind"].shape)
    mixed_small[sel_small], tau_small[sel_small] = mixed_big[sel_big], tau_big[sel_big]
    out_big = run(model, big, mixed_big.to(DEV), tau_big.to(DEV))[sel_big.to(DEV)]
    out_small = run(model, small, mixed_small.to(DEV), tau_small.to(DEV))[sel_small.to(DEV)]
    torch.testing.assert_close(out_big, out_small, atol=2e-4, rtol=1e-3)
    if norm_before_rope:
        return
    # (b) the submodule's own forward on the same window (frames 0..34; RoPE positions 0..34 = frame indices)
    valid = small["kind"][0] > 0
    n = int(valid.sum())
    lat = mixed_small[0, :n][None, :, None].to(DEV)
    act = small["actions"][0, :n][None].to(DEV)
    with torch.no_grad():
        ref, _ = model.wm(lat, torch.zeros(1, n, 1, device=DEV), act, tau_small[0, :n][None].to(DEV))
    torch.testing.assert_close(ref[0, :, 0][sel_small[0, :n].to(DEV)], out_small, atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("norm_before_rope", [True, False])
def test_position_shift(cache, norm_before_rope):
    """norm_before_rope: adding a constant to every frame index (as if the recording had started earlier) leaves the
    output unchanged, so the model cannot tell how far it is from the start of the episode. The submodule order
    (RoPE, then QK norm with learned gains) does change, which is why it is not used for new runs."""
    from world_model.models.sd3fm.episodes import EpisodeStore, pack, segment
    store = EpisodeStore(cache)
    model = tiny_model(norm_before_rope=norm_before_rope)
    mb = pack(store, [segment(store, 2, [3, 19, 35], 16), segment(store, 3, [5], 16)])[0]
    base = run(model, mb)
    for shift in (1, 37, 900, 3000):
        out = run(model, dict(mb, pos=mb["pos"] + shift, start=torch.where(mb["start"] >= 0, mb["start"] + shift, mb["start"])))
        if norm_before_rope:
            torch.testing.assert_close(out, base, atol=1e-4, rtol=1e-3)
        else:
            assert not torch.allclose(out, base, atol=1e-3)


def test_no_leak_from_own_or_later_frames_or_other_episodes(cache):
    from world_model.models.sd3fm.episodes import EpisodeStore, pack, segment
    from world_model.models.sd3fm.full_context import CLEAN, NOISY
    store = EpisodeStore(cache)
    model = tiny_model()
    mb = pack(store, [segment(store, 2, [3, 19, 35], 16), segment(store, 3, [5], 16)])[0]
    sel = ((mb["kind"] == NOISY) & (mb["start"] == 19) & (mb["seg"] == 0)).to(DEV)
    base = run(model, mb)[sel]
    for change in [(mb["kind"] == CLEAN) & (mb["pos"] >= 19) & (mb["seg"] == 0),   # clean frames of/after the chunk
                   (mb["kind"] == NOISY) & (mb["start"] == 35),                     # a later chunk
                   (mb["kind"] == NOISY) & (mb["start"] == 3),                      # an earlier chunk's noisy copy
                   mb["seg"] == 1]:                                                 # another episode in the row
        assert change.any()
        lat = mb["latents"].clone()
        lat[change] += 5.0
        torch.testing.assert_close(run(model, mb, lat.to(DEV))[sel], base, atol=1e-5, rtol=1e-4)
    lat = mb["latents"].clone()
    lat[(mb["kind"] == CLEAN) & (mb["pos"] == 10) & (mb["seg"] == 0)] += 5.0       # a real past frame: must matter
    assert not torch.allclose(run(model, mb, lat.to(DEV))[sel], base, atol=1e-4)


def test_trainer_smoke_and_resume(cache, tmp_path):
    spec = importlib.util.spec_from_file_location("tfull", ROOT / "scripts" / "train_sd3fm_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    common = ["--cache", str(cache), "--run-name", "smoke", "--logdir", str(tmp_path / "logs"), "--holdout-last", "1",
              "--chunks-per-step", "8", "--episodes-per-step", "0", "--no-compile", "--no-wandb", "--video-every", "0",
              "--width", "32", "--heads", "2", "--depth", "1", "--warmup-steps", "1", "--validate-every", "2",
              "--val-chunks", "4", "--rollout-windows", "3", "--denoising-steps", "2", "--steps", "10"]
    mod.main(common + ["--max-steps", "2"])
    out = tmp_path / "logs" / "smoke"
    val = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines()]
    assert val[-1]["step"] == 2 and np.isfinite(val[-1]["val/rollout_mse/16"]) and np.isfinite(val[-1]["val/flow_loss"])
    mod.main(common + ["--max-steps", "4", "--resume"])
    assert torch.load(out / "latest.pt", weights_only=False)["step"] == 4

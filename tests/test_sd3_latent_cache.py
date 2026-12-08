"""SD3-VAE latent cache (scripts/cache_sd3_latents.py) on a tiny randomly initialised 16-channel AutoencoderKL.

The real SD3 weights are gated, so these tests check shapes, the latent convention, frame alignment, resume and the
completion flag, not reconstruction quality (that is gate 0, run on the real VAE).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from world_model.encoders import sd3_vae  # noqa: E402

pytest.importorskip("diffusers")


def tiny_vae(device="cpu"):
    """Same layout as the SD3 VAE (16 latent channels, 3 downsamplings = 8x, no quant convs), tiny widths."""
    from diffusers import AutoencoderKL
    sd3_vae.import_adaptive_wm()
    from vae import ImageVAE
    torch.manual_seed(0)
    model = AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=16, layers_per_block=1, norm_num_groups=8,
        block_out_channels=(8, 16, 16, 16), down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4, use_quant_conv=False, use_post_quant_conv=False,
        scaling_factor=1.5305, shift_factor=0.0609,
    ).eval().requires_grad_(False)
    vae = ImageVAE.__new__(ImageVAE)
    vae.device, vae.model = torch.device(device), model
    vae.scale, vae.shift = model.config.scaling_factor, model.config.shift_factor
    return vae


def load_script():
    spec = importlib.util.spec_from_file_location("cache_sd3_latents", ROOT / "scripts" / "cache_sd3_latents.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_store(path, lengths, action_dim=5, seed=0):
    rng = np.random.default_rng(seed)
    n = sum(lengths)
    g = zarr.open_group(str(path), mode="w")
    g.create_dataset("rgb", data=rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8), chunks=(64, 64, 64, 3))
    g.create_dataset("action", data=rng.uniform(-1, 1, (n, action_dim)).astype(np.float32))
    g.create_dataset("episode_ends", data=np.cumsum(lengths).astype(np.int64))
    g.attrs["complete"] = True
    return g


def test_encode_convention_and_shapes():
    vae = tiny_vae()
    rgb = np.random.default_rng(1).integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    z = sd3_vae.encode_frames(vae, rgb)
    assert z.shape == (5, 16, 8, 8)
    x = torch.as_tensor(rgb).permute(0, 3, 1, 2).float() / 127.5 - 1
    mode = vae.model.encode(x).latent_dist.mode()
    torch.testing.assert_close(z, (mode - 0.0609) * 1.5305)
    img = sd3_vae.decode_latents(vae, z)
    assert img.shape == (5, 64, 64, 3) and img.dtype == np.uint8


def run_cache(mod, monkeypatch, store, cache_dir, block):
    monkeypatch.setattr(mod, "load_vae", lambda *a, **k: tiny_vae())
    monkeypatch.setattr(mod, "hub_revision", lambda *a, **k: "test-rev")
    monkeypatch.setattr(sys, "argv", ["x", "--zarr", str(store), "--cache-dir", str(cache_dir),
                                      "--device", "cpu", "--block", str(block), "--encode-batch", "7"])
    mod.main()
    return zarr.open_group(str(mod.latent_cache_path(store, cache_dir)), mode="r")


def test_cache_matches_per_frame_encoding(tmp_path, monkeypatch):
    mod = load_script()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    src = write_store(tmp_path / "store.zarr", [30, 41, 29])
    out = run_cache(mod, monkeypatch, tmp_path / "store.zarr", tmp_path / "cache", block=32)
    assert out.attrs["complete"] and out.attrs["n_done"] == 100
    assert out["latents"].shape == (100, 16, 8, 8) and out["latents"].dtype == np.float16
    np.testing.assert_array_equal(out["episode_ends"][:], src["episode_ends"][:])
    np.testing.assert_array_equal(out["action"][:], src["action"][:])
    ref = sd3_vae.encode_frames(tiny_vae(), src["rgb"][57:64]).half().numpy()   # crosses a block boundary
    np.testing.assert_allclose(out["latents"][57:64].astype(np.float32), ref.astype(np.float32), atol=2e-3)


def test_cache_resumes_from_n_done(tmp_path, monkeypatch):
    mod = load_script()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    store = tmp_path / "store.zarr"
    write_store(store, [50, 50])
    full = run_cache(mod, monkeypatch, store, tmp_path / "a", block=32)["latents"][:]
    # simulate a crash after the first block: wipe later frames and mark incomplete
    run_cache(mod, monkeypatch, store, tmp_path / "b", block=32)
    g = zarr.open_group(str(mod.latent_cache_path(store, tmp_path / "b")), mode="r+")
    g["latents"][32:] = 0
    g.attrs.update(n_done=32, complete=False)
    resumed = run_cache(mod, monkeypatch, store, tmp_path / "b", block=32)
    assert resumed.attrs["complete"]
    np.testing.assert_array_equal(resumed["latents"][:], full)


def test_refuses_incomplete_source(tmp_path, monkeypatch):
    mod = load_script()
    g = write_store(tmp_path / "store.zarr", [10])
    g.attrs["complete"] = False
    with pytest.raises(RuntimeError, match="not complete"):
        run_cache(mod, monkeypatch, tmp_path / "store.zarr", tmp_path / "cache", block=8)

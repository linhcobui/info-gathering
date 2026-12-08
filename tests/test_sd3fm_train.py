"""SD3-latent flow-matching world model: windows, split, action alignment and a CPU smoke run of the trainer."""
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
from world_model.models.sd3fm.data import ActionNorm, LatentWindows, split_episodes, window_starts  # noqa: E402


def write_cache(path, lengths, action_dim=3, binary=True, seed=0):
    rng = np.random.default_rng(seed)
    n = sum(lengths)
    g = zarr.open_group(str(path), mode="w")
    lat = np.arange(n, dtype=np.float16)[:, None, None, None] * np.ones((1, 16, 8, 8), np.float16) / 1000
    g.create_dataset("latents", data=lat)
    act = rng.integers(0, 2, (n, action_dim)) if binary else rng.normal(2.0, 3.0, (n, action_dim))
    act[:, 0] = np.arange(n) % 2 if binary else np.arange(n)                  # action[t] carries t
    g.create_dataset("action", data=act.astype(np.uint8 if binary else np.float32))
    g.create_dataset("episode_ends", data=np.cumsum(lengths).astype(np.int64))
    g.attrs.update(complete=True, vae="test", source="test")
    return g


def test_windows_stay_inside_episodes():
    ends = np.cumsum([30, 24, 40])
    starts = window_starts(ends, [0, 1, 2], 24)
    assert len(starts) == (30 - 23) + 1 + (40 - 23)
    ep_of = np.searchsorted(ends, starts, side="right")
    assert (np.searchsorted(ends, starts + 23, side="right") == ep_of).all()


def test_split_last_episodes():
    tr, va = split_episodes(5000, 500)
    assert tr[-1] == 4499 and va[0] == 4500 and len(va) == 500


def test_gather_alignment_and_norm(tmp_path):
    write_cache(tmp_path / "c.zarr", [40, 50], binary=False)
    d = LatentWindows(tmp_path / "c.zarr", n_history=8, horizon=16, holdout_last=1)
    assert d.train_starts.max() == 40 - 24 and d.val_starts.min() == 40
    z, a = d.gather([5])
    assert z.shape == (1, 24, 1, 16, 8, 8) and a.shape == (1, 23, 3)
    frame = torch.round(z[0, :, 0, 0, 0, 0] * 1000).long()
    np.testing.assert_array_equal(frame.numpy(), np.arange(5, 29))            # frames s .. s+T-1
    raw = a[0, :, 0] * float(d.norm.std[0]) + float(d.norm.mean[0])
    np.testing.assert_allclose(raw.numpy(), np.arange(5, 28), atol=1e-3)      # action[s .. s+T-2]
    tr = np.arange(40)
    assert abs(float(d.norm.mean[0]) - tr.mean()) < 1e-3                      # train episodes only


def test_binary_actions_not_normalised():
    a = np.random.default_rng(0).integers(0, 2, (100, 3))
    n = ActionNorm.fit(a, [50, 100], [0])
    assert (n.mean == 0).all() and (n.std == 1).all()


def load_trainer():
    spec = importlib.util.spec_from_file_location("train_sd3fm", ROOT / "scripts" / "train_sd3fm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trainer_smoke_and_resume(tmp_path):
    write_cache(tmp_path / "c.zarr", [40, 50, 45])
    mod = load_trainer()
    common = ["--cache", str(tmp_path / "c.zarr"), "--run-name", "smoke", "--logdir", str(tmp_path / "logs"),
              "--holdout-last", "1", "--device", "cpu", "--no-compile", "--precision", "fp32", "--no-wandb",
              "--video-every", "0", "--batch-size", "8", "--grad-accum", "2", "--validate-every", "2",
              "--val-windows", "8", "--rollout-windows", "4", "--denoising-steps", "2", "--width", "32",
              "--heads", "2", "--depth", "1", "--warmup-steps", "1"]
    mod.main(common + ["--max-steps", "2"])
    out = tmp_path / "logs" / "smoke"
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["data"]["val_episodes"] == [2, 2] and cfg["frames_per_window"] == 24
    val = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines()]
    assert val[-1]["step"] == 2 and np.isfinite(val[-1]["val/rollout_mse/16"])
    assert torch.load(out / "latest.pt", weights_only=False)["step"] == 2
    mod.main(common + ["--max-steps", "4", "--resume"])
    assert torch.load(out / "latest.pt", weights_only=False)["step"] == 4

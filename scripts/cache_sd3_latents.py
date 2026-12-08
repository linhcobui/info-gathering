"""Encode a training store's 64 px frames once with the frozen SD3 VAE (src/world_model/encoders/sd3_vae.py).

    pixi run python scripts/cache_sd3_latents.py --zarr data/shellgame_train.zarr
    pixi run python scripts/cache_sd3_latents.py --zarr data/drawercube_train.zarr

Output data/cache/<store>_sd3_64px.zarr, frame-aligned with the source store (frameskip 1, every frame):
    latents       (N, 16, 8, 8) float16   (posterior.mode() - shift) * scale, computed in FP32
    action        (N, A)                  copied unchanged from the source
    episode_ends  (E,) int64              copied unchanged
Labels (ball slot, cube poses, phases, proprio, ...) are not copied: the world model reads frames and actions only;
scoring reads them from the source store.

Resumable: `n_done` counts the frames written so far, and re-running continues from there. attrs['complete'] turns
true only when every frame is written. Shell-game frames come from the shared 224 -> 64 px PIL BOX cache that Dreamer
reads (data/cache/<store>_64px.zarr); drawercube is rendered at 64 px and is read directly.
"""
import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from world_model.encoders.sd3_vae import DEFAULT_VAE, DOWNSAMPLE, LATENT_CHANNELS, encode_frames, hub_revision, load_vae  # noqa: E402

SIZE = 64
CONVENTION = "z = (posterior.mode() - shift_factor) * scaling_factor; FP32 compute, FP16 storage"


def latent_cache_path(zarr_path, cache_dir="data/cache", size=SIZE):
    return Path(cache_dir) / f"{Path(zarr_path).stem}_sd3_{size}px.zarr"


def frames_store(zarr_path, size=SIZE):
    """The store holding `zarr_path`'s frames at `size` px: the store itself, or the shell game's BOX-resized cache."""
    src = zarr.open_group(str(zarr_path), mode="r")
    if not bool(src.attrs.get("complete", False)):
        raise RuntimeError(f"{zarr_path} is not complete (attrs['complete'] is not true)")
    if tuple(src["rgb"].shape[1:]) == (size, size, 3):
        return Path(zarr_path)
    from info_gathering.dataset_shellgame import resolve_store
    return resolve_store(zarr_path, size)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def open_output(out, src, src_path, frames_path, vae, model_id, revision):
    """Create the output store, or reopen a partial one after checking it belongs to the same source and VAE."""
    n = src["rgb"].shape[0]
    expected = dict(source=str(src_path), frames=str(frames_path), vae=model_id, vae_revision=revision,
                    scaling_factor=float(vae.scale), shift_factor=float(vae.shift))
    if out.exists():
        dst = zarr.open_group(str(out), mode="r+")
        for key, value in expected.items():
            if key == "vae_revision" and value is None:
                continue
            if dst.attrs.get(key) != value:
                raise ValueError(f"{out} has {key}={dst.attrs.get(key)!r}, expected {value!r}; delete it to rebuild")
        if not np.array_equal(dst["episode_ends"][:], src["episode_ends"][:]):
            raise ValueError(f"{out} episode_ends differ from the source; delete it to rebuild")
        return dst
    dst = zarr.open_group(str(out), mode="w")
    h = SIZE // DOWNSAMPLE
    dst.create_dataset("latents", shape=(n, LATENT_CHANNELS, h, h), chunks=(4096, LATENT_CHANNELS, h, h), dtype="f2")
    dst.create_dataset("action", data=src["action"][:], chunks=(65536, src["action"].shape[1]))
    dst.create_dataset("episode_ends", data=src["episode_ends"][:])
    dst.attrs.update(expected)
    dst.attrs.update(
        image_size=SIZE, latent_shape=[LATENT_CHANNELS, h, h], convention=CONVENTION, frameskip=1,
        frame_action_alignment=src.attrs.get(
            "frame_action_alignment", "action[t] is taken at frame t and produces frame t+1"),
        git_commit=git_commit(), n_done=0, complete=False,
    )
    return dst


def reader(rgb, starts, block, q):
    """Background thread: decompress the next block of frames while the GPU encodes the current one."""
    for s in starts:
        q.put((s, rgb[s:s + block]))
    q.put(None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--vae", default=DEFAULT_VAE)
    p.add_argument("--revision", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--block", type=int, default=16384, help="frames read and written per step")
    p.add_argument("--encode-batch", type=int, default=256, help="frames per VAE forward pass (256: ~3 GB; larger is no faster)")
    args = p.parse_args()

    src = zarr.open_group(args.zarr, mode="r")
    frames_path = frames_store(args.zarr)
    rgb = zarr.open_group(str(frames_path), mode="r")["rgb"]
    if not np.array_equal(zarr.open_group(str(frames_path), mode="r")["episode_ends"][:], src["episode_ends"][:]):
        raise ValueError(f"{frames_path} does not match {args.zarr}")
    n = rgb.shape[0]

    vae = load_vae(args.vae, args.device, args.revision)
    revision = args.revision or hub_revision(args.vae)
    out = latent_cache_path(args.zarr, args.cache_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    dst = open_output(out, src, args.zarr, frames_path, vae, args.vae, revision)
    if dst.attrs["complete"]:
        print(f"{out} is already complete")
        return
    done = int(dst.attrs["n_done"])
    latents = dst["latents"]
    print(f"{args.zarr}: {n:,} frames at {SIZE} px from {frames_path} -> {out} (resuming at {done:,})", flush=True)

    q = queue.Queue(maxsize=2)
    threading.Thread(target=reader, args=(rgb, range(done, n, args.block), args.block, q), daemon=True).start()
    t0, encoded = time.time(), 0
    while (item := q.get()) is not None:
        start, frames = item
        z = torch.cat([encode_frames(vae, frames[i:i + args.encode_batch]) for i in range(0, len(frames), args.encode_batch)])
        if not torch.isfinite(z).all():
            raise FloatingPointError(f"non-finite latents in frames {start}..{start + len(frames)}")
        latents[start:start + len(frames)] = z.half().cpu().numpy()
        dst.attrs["n_done"] = start + len(frames)
        encoded += len(frames)
        rate = encoded / (time.time() - t0)
        print(f"  {start + len(frames):>10,} / {n:,}  {rate:,.0f} frames/s  "
              f"eta {(n - start - len(frames)) / rate / 60:.1f} min", flush=True)
    dst.attrs.update(complete=True, encode_seconds=round(time.time() - t0, 1),
                     peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    print(f"done: {out}", flush=True)


if __name__ == "__main__":
    main()

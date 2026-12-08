"""Shell-game stores (docs/SHELLGAME_DATA.md section 4) as whole-episode windows for world-model training.

Benchmark rules (.claude/skills/memory-benchmark/SKILL.md):
    frames      rendered at 224 px; Dreamer reads them at `image_size` (64) from a cache built once with
                info_gathering.dataset.build_cache (PIL BOX = area averaging, the repo's existing resize),
                at data/cache/<store>_<size>px.zarr. Missing caches are built on first use.
    frameskip   1: one frame = one model step.
    action      one lift bit per cup (3-D for 3 cups, 5-D for 5 cups; attrs['n_cups'], default 3), one per
                frame, never concatenated.
    window      one item = one whole episode, padded to the store's longest episode by repeating the final
                frame (action [0,0,0]); `mask` is 1 on real steps and 0 on padded ones, and the world-model
                losses ignore masked steps (world_model.models.r2dreamer.agent). Padding goes to the
                store's max, not the batch's, so every batch has the same shape (torch.compile, CUDA graphs).
    labels      training reads rgb and action only. `n_swaps` and `length` ride along for bookkeeping and
                evaluation and are never a model input.
"""
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset
from tqdm import tqdm

from .dataset import build_cache, cache_path


def _check_complete(z, path):
    if not bool(z.attrs.get("complete", False)):
        raise RuntimeError(f"{path} is not complete (attrs['complete'] is not true): generation still running?")


def resolve_store(zarr_path, image_size, cache_dir="data/cache", build=True, workers=16):
    """Path of `zarr_path` at `image_size` px: the store itself if it is that size, else its resized cache."""
    src = zarr.open_group(str(zarr_path), mode="r")
    _check_complete(src, zarr_path)
    if int(src.attrs["resolution"]) == int(image_size):
        return Path(zarr_path)
    out = cache_path(zarr_path, cache_dir, int(image_size))
    if out.exists():
        cached = zarr.open_group(str(out), mode="r")
        if not np.array_equal(cached["episode_ends"][:], src["episode_ends"][:]):
            raise ValueError(f"{out} does not match {zarr_path} (episode_ends differ); rebuild it with "
                             f"pixi run preprocess-frames --zarr {zarr_path} --size {image_size} --force")
        return out
    if not build:
        raise FileNotFoundError(f"{out} not found; build it with: "
                                f"pixi run preprocess-frames --zarr {zarr_path} --size {image_size}")
    print(f"building the {image_size}px cache of {zarr_path} -> {out}", flush=True)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return build_cache(zarr_path, cache_dir, int(image_size), workers=workers)


class ShellgameEpisodes(Dataset):
    """Whole episodes of a shell-game store, all in memory at `image_size` px.

    Items (DataLoader adds a leading batch dim), T = pad_to (the store's longest episode by default):
        image        (T, H, W, 3) uint8   real frames, then the final frame repeated
        action       (T, A) float32       taken at step t, produces image[t + 1]; zeros on padded steps
                                          (A = action_dim = the store's n_cups: 3, or 5 for the 5-cup stores)
        prev_action  (T, A) float32       the action leading into step t; zeros at step 0
        is_first     (T,) bool            True only at step 0
        mask         (T,) bool            True on real steps, False on padded ones
        episode, length, n_swaps  () int64 (bookkeeping, never a model input)
    """

    def __init__(self, zarr_path, image_size=64, cache_dir="data/cache", episodes=None, pad_to=None,
                 build_cache_if_missing=True, read_frames=200_000):
        self.zarr_path = str(zarr_path)
        path = resolve_store(zarr_path, image_size, cache_dir, build=build_cache_if_missing)
        z = zarr.open_group(str(path), mode="r")
        ends = z["episode_ends"][:].astype(np.int64)
        self.starts = np.concatenate([[0], ends[:-1]])
        self.lengths = ends - self.starts
        n_frames = int(ends[-1])
        res = int(image_size)
        if tuple(z["rgb"].shape[1:]) != (res, res, 3):
            raise ValueError(f"{path}: rgb is {z['rgb'].shape[1:]}, expected ({res}, {res}, 3)")
        self.rgb = np.empty((n_frames, res, res, 3), dtype=np.uint8)
        for s in tqdm(range(0, n_frames, read_frames), desc=f"load {Path(path).name}", disable=n_frames < read_frames):
            self.rgb[s:s + read_frames] = z["rgb"][s:s + read_frames]
        action = z["action"][:]
        n_cups = int(z.attrs.get("n_cups", 3))
        if action.shape != (n_frames, n_cups):
            raise ValueError(f"{path}: action is {action.shape}, expected ({n_frames}, {n_cups}): one lift bit per cup")
        self.action = action.astype(np.float32)
        self.n_swaps = z["n_swaps"][:].astype(np.int64) if "n_swaps" in z else np.full(len(ends), -1, np.int64)
        self.episodes = np.arange(len(ends)) if episodes is None else np.asarray(episodes, dtype=np.int64)
        self.window = int(self.lengths.max()) if pad_to is None else int(pad_to)
        if self.lengths[self.episodes].max() > self.window:
            raise ValueError(f"pad_to {self.window} is shorter than the longest episode "
                             f"({int(self.lengths[self.episodes].max())}); episodes are never cropped")
        self.image_size = res
        self.action_dim = n_cups
        self.store = str(path)

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        e = int(self.episodes[i])
        s, n, T = int(self.starts[e]), int(self.lengths[e]), self.window
        image = np.empty((T, *self.rgb.shape[1:]), dtype=np.uint8)
        image[:n] = self.rgb[s:s + n]
        image[n:] = self.rgb[s + n - 1]            # repeat the final frame
        action = np.zeros((T, self.action_dim), dtype=np.float32)
        action[:n] = self.action[s:s + n]
        prev_action = np.zeros_like(action)
        prev_action[1:] = action[:-1]
        is_first = np.zeros(T, dtype=bool)
        is_first[0] = True
        mask = np.zeros(T, dtype=bool)
        mask[:n] = True
        return {
            "image": torch.from_numpy(image),
            "action": torch.from_numpy(action),
            "prev_action": torch.from_numpy(prev_action),
            "is_first": torch.from_numpy(is_first),
            "mask": torch.from_numpy(mask),
            "episode": torch.tensor(e),
            "length": torch.tensor(n),
            "n_swaps": torch.tensor(int(self.n_swaps[e])),
        }


def shellgame_datasets(zarr_path, image_size=64, cache_dir="data/cache", pad_to=None, n_swaps=None,
                       subsample=None, subsample_seed=0):
    """(train, None): every episode of the store trains (the benchmark has no holdout split), or with n_swaps (a list
    of swap counts) only the episodes with those counts, e.g. n_swaps=[3] on the 3-cup 0-3 store.

    subsample: keep this many episodes, drawn without replacement (rng subsample_seed) separately within each swap
    count in proportion to that count's share of the store (largest-remainder rounding), so the swap-count mix is
    the store's; e.g. 4,860 of the 3-cup 0-3 store's 7,200 -> 122 / 365 / 1,093 / 3,280 episodes with 0 / 1 / 2 / 3."""
    episodes = None
    counts = zarr.open_group(str(zarr_path), mode="r")["n_swaps"][:]
    if n_swaps is not None:
        episodes = np.flatnonzero(np.isin(counts, list(n_swaps)))
    if subsample is not None:
        pool = np.arange(len(counts)) if episodes is None else episodes
        values = np.unique(counts[pool])
        share = np.array([(counts[pool] == v).sum() for v in values]) * int(subsample) / len(pool)
        take = np.floor(share).astype(int)
        take[np.argsort(-(share - take))[:int(subsample) - take.sum()]] += 1
        rng = np.random.default_rng(subsample_seed)
        episodes = np.sort(np.concatenate([rng.choice(pool[counts[pool] == v], t, replace=False)
                                           for v, t in zip(values, take)]))
    return ShellgameEpisodes(zarr_path, int(image_size), cache_dir, episodes=episodes, pad_to=pad_to), None


def resize_box(frames, size):
    """frames (..., H, W, 3) uint8 -> (..., size, size, 3): PIL BOX per frame, the call build_cache makes
    (info_gathering.dataset._resize_range), so the result equals the loader's resized cache bit for bit."""
    from PIL import Image

    frames = np.asarray(frames)
    if frames.shape[-3] == size and frames.shape[-2] == size:
        return frames.copy()
    flat = frames.reshape(-1, *frames.shape[-3:])
    out = np.stack([np.asarray(Image.fromarray(f).resize((size, size), Image.Resampling.BOX)) for f in flat])
    return out.reshape(*frames.shape[:-3], size, size, 3)


def load_branch_frames(zarr_path, size, episodes_per_task=8, workers=16, group="branches"):
    """<group>/rgb of an eval-v2 / fit3 / inference store at `size` px: (E, n_branches, L, size, size, 3) uint8,
    resized with resize_box. group: "branches" (eval v2, fit3, inference B) or "a/branches" (inference A)."""
    from concurrent.futures import ThreadPoolExecutor

    arr = zarr.open_group(str(zarr_path), mode="r")[group]["rgb"]
    E = arr.shape[0]
    out = np.empty((*arr.shape[:3], size, size, 3), dtype=np.uint8)

    def task(e0):
        out[e0:e0 + episodes_per_task] = resize_box(arr[e0:e0 + episodes_per_task], size)

    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(task, range(0, E, episodes_per_task)), total=-(-E // episodes_per_task),
                  desc=f"branches at {size}px", disable=E < 64))
    return out

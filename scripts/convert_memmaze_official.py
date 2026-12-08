"""Convert the official Memory Maze offline dataset (Pasukonis et al. 2022; zips of one npz per episode) into our
zarr layout (same keys as scripts/generate_memmaze.py), reading the npz files straight out of the zips.

    pixi run python scripts/convert_memmaze_official.py --zips data/memmaze9_official_zips/train-part*.zip \
        --out data/memmaze9_off_train.zarr --wait
    pixi run python scripts/convert_memmaze_official.py --zips data/memmaze9_official_zips/eval.zip \
        --out data/memmaze9_off_eval.zarr

Alignment: the official npz stores action[t] = the action that LED TO image[t] (action[0] = zeros) and reward[t] = the
reward for it. Our stores use frame t = observation BEFORE action[t], so action_ours[t] = action_off[t + 1] and
reward_ours[t] = reward_off[t + 1] (the last frame gets zeros). Everything else is copied per frame.
rgb is chunked 64 frames (the TBPTT loader reads 48-frame windows from 32 streams; whole-episode chunks would make
it decompress 1001 frames per window). Episodes are written in zip order, sorted by file name. --wait: process zips
in the given order, waiting for <zip>.done markers from the downloader; --delete-zips removes each zip once written.

--hf: also stream episodes from the Hugging Face bucket alex4727/stateful_datasets_public (memory-maze/memory-maze-9x9/
{train,eval}), a byte-for-byte clone of the official episodes (same file names; arrays checked identical on 2 eval/train
episodes 2026-12-07; it adds a 'latent' key, which is dropped). Its npz are uncompressed (16.7 MB each), so they are
fetched by --hf-workers threads, converted and never stored. Episodes already in the store (episode/source) or in
the given zips are skipped. --append continues an existing store instead of overwriting it.
"""
import argparse
import glob
import io
import json
import os
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr
from numcodecs import Blosc

PRIV = ["agent_pos", "agent_dir", "targets_pos", "targets_vec", "target_pos", "target_vec", "target_color"]
ACTIONS = ["noop", "forward", "left", "right", "forward_left", "forward_right"]
HF_API = "https://huggingface.co/api/buckets/alex4727/stateful_datasets_public/tree/memory-maze/memory-maze-{size}x{size}/{split}"
HF_GET = "https://huggingface.co/buckets/alex4727/stateful_datasets_public/resolve/memory-maze/memory-maze-{size}x{size}/{split}/{name}"


def hf_names(size, split):
    url, names = HF_API.format(size=size, split=split) + "?limit=1000", []
    while url:
        r = urllib.request.urlopen(url, timeout=120)
        names += [f["path"].split("/")[-1] for f in json.load(r) if f["type"] == "file" and f["path"].endswith(".npz")]
        link = r.headers.get("link") or ""
        url = link.split("<", 1)[1].split(">", 1)[0] if 'rel="next"' in link else None
    return sorted(names)


def hf_fetch(size, split, name):
    for attempt in range(8):
        try:
            data = urllib.request.urlopen(HF_GET.format(size=size, split=split, name=name), timeout=300).read()
            np.load(io.BytesIO(data))["image"]                                  # complete and readable
            return data
        except Exception as e:                                                   # noqa: BLE001
            print(json.dumps(dict(retry=name, attempt=attempt, error=str(e)[:120])), flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not fetch {name}")


def npz_names(z):
    return sorted(n for n in z.namelist() if n.endswith(".npz"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zips", nargs="*", default=[])
    p.add_argument("--hf", choices=["train", "eval"], help="also stream this split from the Hugging Face clone")
    p.add_argument("--hf-size", type=int, default=9); p.add_argument("--hf-workers", type=int, default=12)
    p.add_argument("--append", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--delete-zips", action="store_true")
    p.add_argument("--episodes-per-zip", type=int, default=0, help="0 = all (debug: a few)")
    a = p.parse_args()
    zips = sorted(set(sum([glob.glob(z) or [z] for z in a.zips], [])))
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    root = None
    n = 0; e = 0; t0 = time.time()
    have = set()
    if a.append and os.path.exists(a.out):
        root = zarr.open_group(a.out, mode="a")
        # repair a store killed mid-episode: keep the episodes whose every array was written
        e = min(len(root["episode_ends"]), len(root["episode/source"]), len(root["episode/maze_layout"]))
        n = int(root["episode_ends"][e - 1]) if e else 0
        for k in ["rgb", "action", "reward"] + PRIV:
            if len(root[k]) != n:
                print(json.dumps(dict(truncate=k, frm=len(root[k]), to=n)), flush=True)
                root[k].resize((n,) + root[k].shape[1:])
        for k in ["episode_ends", "episode/source", "episode/maze_layout"]:
            if len(root[k]) != e:
                root[k].resize((e,) + root[k].shape[1:])
        have = {str(x).rsplit(":", 1)[1] for x in root["episode/source"][:]}
        root.attrs["complete"] = False
        print(json.dumps(dict(append_to=a.out, episodes=e, frames=n)), flush=True)

    def sources():
        for zp in zips:
            while a.wait and not os.path.exists(zp + ".done"):
                time.sleep(30)
            with zipfile.ZipFile(zp) as z:
                for name in npz_names(z)[:a.episodes_per_zip or None]:
                    if name not in have:
                        have.add(name)
                        yield os.path.basename(zp), name, z.read(name)
            yield os.path.basename(zp), None, None                               # zip finished
        if a.hf:
            names = [x for x in hf_names(a.hf_size, a.hf) if x not in have][:a.episodes_per_zip or None]
            print(json.dumps(dict(hf_split=a.hf, to_fetch=len(names))), flush=True)
            with ThreadPoolExecutor(a.hf_workers) as pool:                       # downloads keep running while we convert
                queue = []
                for name in names:
                    queue.append((name, pool.submit(hf_fetch, a.hf_size, a.hf, name)))
                    if len(queue) >= 3 * a.hf_workers:
                        name0, fut = queue.pop(0)
                        have.add(name0)
                        yield f"hf:{a.hf}", name0, fut.result()
                for name0, fut in queue:
                    have.add(name0)
                    yield f"hf:{a.hf}", name0, fut.result()

    for zp, name, data in sources():
        if name is None:
            print(json.dumps(dict(finished_zip=zp, episodes=e, frames=n)), flush=True)
            if a.delete_zips:
                os.remove(os.path.join(os.path.dirname(zips[0]), zp))
            continue
        d = dict(np.load(io.BytesIO(data)))
        T1 = len(d["image"])
        if root is None:
            S, K = d["maze_layout"].shape[-1], d["targets_vec"].shape[1]   # maze_layout is (T, S, S) in the official npz
            root = zarr.open_group(a.out, mode="w")
            root.create_dataset("rgb", shape=(0, 64, 64, 3), chunks=(64, 64, 64, 3), dtype="u1", compressor=comp)
            root.create_dataset("action", shape=(0, 6), chunks=(65536, 6), dtype="f4")
            root.create_dataset("reward", shape=(0,), chunks=(65536,), dtype="f4")
            for k in PRIV:
                root.create_dataset(k, shape=(0,) + d[k].shape[1:], chunks=(65536,) + d[k].shape[1:], dtype="f4")
            root.create_dataset("episode_ends", shape=(0,), chunks=(65536,), dtype="i8")
            epg = root.create_group("episode")
            epg.create_dataset("maze_layout", shape=(0, S, S), chunks=(4096, S, S), dtype="u1")
            epg.create_dataset("source", shape=(0,), chunks=(4096,), dtype=str)
            root.attrs.update(source="official Memory Maze offline dataset (Google Drive 1RcnkTZVwEHnAQeEuw7X8Y1RPSmrFLDFB)",
                              maze_size=int(S), n_targets=int(K), zips=[os.path.basename(x) for x in zips],
                              frame_action_alignment="frame t is the observation before action[t]; action[t] produces frame t+1",
                              actions=ACTIONS, privileged_keys=PRIV + ["reward", "episode/maze_layout"],
                              control_freq_hz=4.0, complete=False, n_episodes_done=0)
        act = np.zeros((T1, 6), np.float32); act[:-1] = d["action"][1:]
        rew = np.zeros(T1, np.float32); rew[:-1] = d["reward"][1:]
        assert d["image"].shape[1:] == (64, 64, 3) and d["image"].dtype == np.uint8, d["image"].shape
        assert np.allclose(d["action"][1:].sum(1), 1), "actions are not one-hot"
        if d["maze_layout"].ndim == 3:
            assert (d["maze_layout"] == d["maze_layout"][0]).all(), "maze_layout changes within an episode"
        root["rgb"].append(d["image"]); root["action"].append(act); root["reward"].append(rew)
        for k in PRIV:
            root[k].append(d[k].astype(np.float32))
        n += T1; e += 1
        root["episode_ends"].append(np.array([n], np.int64))
        root["episode/maze_layout"].append(d["maze_layout"][0][None].astype(np.uint8)
                                           if d["maze_layout"].ndim == 3 else d["maze_layout"][None].astype(np.uint8))
        root["episode/source"].append(np.array([f"{zp}:{name}"]))
        if e % 200 == 0:
            root.attrs["n_episodes_done"] = e
            print(json.dumps(dict(src=zp, episodes=e, frames=n, s=round(time.time() - t0))), flush=True)
    root.attrs.update(complete=True, n_episodes_done=e)
    print(json.dumps(dict(done=True, episodes=e, frames=n, s=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()

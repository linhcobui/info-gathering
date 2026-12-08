"""Shell-game temporal recall on REAL trajectories (user, 2026-11-17): every real end lift of real episodes as one
eval-v2-style question set, so scripts/eval_shellgame_sd3.py scores it unchanged.

    pixi run python scripts/build_shellgame_lift_stores.py

Item = (source episode, end lift k): the context is the source episode's real frames 0 .. onset_k - 1 (everything
before the k-th end lift starts, including earlier empty end lifts); the questions are the 3 single-cup lifts of eval
v2 (the same 12-frame branch actions), "ball under this cup?", answered from the ball's slot at onset_k. Only episodes
whose start lift shows the ball (start_shown = 1), as eval v2.
    seen    data/shellgame_lifts_seen.zarr: training episodes 6700-7199 of data/shellgame_train04s.zarr (trajectories
            the sg04s models trained on; for the sg3 models only their 0-3-swap items are seen)
    unseen  data/shellgame_lifts_unseen.zarr: data/shellgame_eval.zarr episodes with 4 swaps whose swap sequence is NOT
            in the train04s training set (same generator and timing as training, no waits)
A lift is kept only if no earlier end lift of its episode showed the ball (end sequences do not stop at the ball), so
for k > 1 the context shows k-1 empty cups: those items can also be answered by elimination.
Writes each store + its caches data/cache/<name>_64px.zarr (rgb) and data/cache/<name>_sd3_64px.zarr (latents,
action, episode_ends, and every smt_z/<run> array of the source cache, rows copied: z_t depends only on frames <= t).
"""
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from info_gathering.shellgame import PHASES, allowed_sequences  # noqa: E402

END_LIFT = PHASES["end_lift"]


def items(src, episodes):
    """[(episode, onset_k (episode-relative), k)] for every end lift of the given episodes."""
    ends = src["episode_ends"][:].astype(np.int64)
    starts = np.r_[0, ends[:-1]]
    ph = src["phase"]
    out = []
    for e in episodes:
        p = ph[starts[e]:ends[e]]
        on = [j for j in range(1, len(p)) if p[j] == END_LIFT and p[j - 1] != END_LIFT]
        out += [(int(e), j, k + 1) for k, j in enumerate(on)]
    return out


def build(name, src_path, episodes, template, seen_flags):
    src = zarr.open_group(str(ROOT / src_path), mode="r")
    stem = Path(src_path).stem
    rgb_src = zarr.open_group(str(ROOT / f"data/cache/{stem}_64px.zarr"), mode="r")
    lat_src = zarr.open_group(str(ROOT / f"data/cache/{stem}_sd3_64px.zarr"), mode="r")
    assert lat_src.attrs.get("complete"), "source SD3 cache incomplete"
    ends = src["episode_ends"][:].astype(np.int64)
    starts = np.r_[0, ends[:-1]]
    its = items(src, episodes)
    # drop a lift if an earlier end lift of the same episode already showed the ball (its answer is in the context);
    # end sequences do not stop at the ball (e.g. ball, empty, empty) and some never show it
    el, bs = src["end_lifts"][:], src["ball_slot"]
    fin = {e: int(bs[ends[e] - 1]) for e, _, _ in its}
    n0 = len(its)
    its = [(e, L, k) for e, L, k in its if fin[e] not in [int(c) for c in el[e][:k - 1]]]
    print(f"{name}: dropped {n0 - len(its)} of {n0} lifts that come after the ball was shown", flush=True)
    rows = np.concatenate([starts[e] + np.arange(L) for e, L, _ in its])
    lens = np.array([L for _, L, _ in its])
    E = len(its)
    ball = src["ball_slot"][:]
    final = np.array([int(ball[starts[e] + L]) for e, L, _ in its])           # the ball's slot when lift k starts
    g = zarr.open_group(str(ROOT / f"data/{name}.zarr"), mode="w")
    g["action"] = src["action"][:][rows]
    g["phase"] = src["phase"][:][rows]
    g["ball_slot"] = ball[rows]
    g["episode_ends"] = np.cumsum(lens)
    g["context_len"] = lens
    ep = np.array([e for e, _, _ in its])
    for k in ("n_swaps", "ball_start", "start_shown"):
        g[k] = src[k][:][ep]
    g["start_action"] = src["start_action"][:][ep]
    g["swap_pairs"] = src["swap_pairs"][:][ep]
    g["final_slot"] = final
    g["src_episode"] = ep
    g["lift_index"] = np.array([k for _, _, k in its])
    g["seq_seen"] = np.array([seen_flags[e] for e in ep])
    b = g.create_group("branches")
    b["action"] = np.repeat(template[None], E, 0)
    b["slot"] = np.repeat(np.arange(3)[None], E, 0)
    b["ball_here"] = np.arange(3)[None] == final[:, None]
    g.attrs.update(dict(layout="eval_v2", source=src_path, n_episodes=E, n_cups=3,
                        description="real end lifts as eval-v2 questions (scripts/build_shellgame_lift_stores.py)"))
    r = zarr.open_group(str(ROOT / f"data/cache/{name}_64px.zarr"), mode="w")
    r["rgb"] = rgb_src["rgb"].get_orthogonal_selection((rows,))
    r["episode_ends"] = np.cumsum(lens)
    r.attrs.update(dict(rgb_src.attrs))
    c = zarr.open_group(str(ROOT / f"data/cache/{name}_sd3_64px.zarr"), mode="w")
    c["latents"] = lat_src["latents"].get_orthogonal_selection((rows,))
    c["action"] = lat_src["action"].get_orthogonal_selection((rows,))
    c["episode_ends"] = np.cumsum(lens)
    c.attrs.update({**dict(lat_src.attrs), "source": f"data/{name}.zarr", "complete": True})
    if "smt_z" in lat_src:
        for key in lat_src["smt_z"].array_keys():
            a = c.create_dataset(f"smt_z/{key}", data=lat_src["smt_z"][key].get_orthogonal_selection((rows,)),
                                 chunks=(65536, 512))
            a.attrs.update(dict(lat_src["smt_z"][key].attrs))
    print(f"{name}: {E} items from {len(set(ep))} episodes, lifts {np.bincount(g['lift_index'][:])[1:].tolist()}, "
          f"{len(rows):,} frames", flush=True)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/shellgame/train04s.yaml"))
    seen_seq = {tuple(map(tuple, q)) for n in range(int(cfg["max_swaps"]) + 1)
                for q in allowed_sequences(n, cfg.get("swap_subset"))}
    template = zarr.open_group(str(ROOT / "data/shellgame_eval_v2.zarr"), mode="r")["branches/action"][0]   # (3, 12, 3)

    def seen_flags(z):
        pr, ns = z["swap_pairs"][:], z["n_swaps"][:]
        return {e: tuple(tuple(int(x) for x in p) for p in pr[e][:ns[e]]) in seen_seq for e in range(len(ns))}

    tr = zarr.open_group(str(ROOT / "data/shellgame_train04s.zarr"), mode="r")
    sf = seen_flags(tr)
    eps = [e for e in range(6700, 7200) if tr["start_shown"][e] == 1]
    assert all(sf[e] for e in eps)
    if "unseen" not in sys.argv[1:]:
        build("shellgame_lifts_seen", "data/shellgame_train04s.zarr", eps, template, sf)
    if "seen" in sys.argv[1:]:
        return
    ev = zarr.open_group(str(ROOT / "data/shellgame_eval.zarr"), mode="r")
    sf = seen_flags(ev)
    ns, ss = ev["n_swaps"][:], ev["start_shown"][:]
    eps = [e for e in range(len(ns)) if ns[e] == 4 and ss[e] == 1 and not sf[e]]
    build("shellgame_lifts_unseen", "data/shellgame_eval.zarr", eps, template, sf)


if __name__ == "__main__":
    main()

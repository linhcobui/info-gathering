"""The Keyframe baseline of Workspace Models (Dashora, Chen et al., arXiv 2609.20820, App. C.2 + Table 5; inspired by
Mark et al. 2026), reproduced on OGBar v5 (user 2026-12-07: "try out the key-frames from their method... VLM in the loop
... follow it to a T").

A VLM (the paper: Qwen3-VL-8B-Instruct; here our Qwen3.5-9B, non-thinking mode, user 2026-12-07) is asked a yes / no question about ONE frame, every `SAMPLE_RATE` frames
from `IGNORE_BEFORE` on. A rising edge (answer "yes" after a "no") makes that frame a key frame; after a detection the
next question is asked `COOLDOWN` frames later, then every `SAMPLE_RATE` frames as usual. Key frames live in a FIFO
buffer of `MAX_EVENTS` (oldest evicted). The same future-unaware rule labels the training demos (`label`, below) and runs
online in the policy rollout (gcbc_v2.py --mem vlmkf), so train and test key frames come from the same pipeline.
Hyperparameters = the paper's BalanceBar column (BB: the hidden-CoM bar task; 20 Hz like ours):
sample rate 2, cooldown 96, ignore before 22, max events 1.

Prompt (paper Fig. 10, verbatim template; BalanceBar event question with "brown bar" -> "red and blue bar", the colours
of our two-tone v5 bar). The paper does not print its BalanceBar task_description; ours is TASK below.

Choices the paper does not state (ours): greedy decoding (temperature 0, <= 3 tokens; "yes" = first word is yes);
before the first question the previous answer counts as "no"; after the cooldown the rising edge is against the last
answer given (the detection's "yes"); thinking off (the paper's model is an Instruct model); the VLM sees the raw 512 px render (the policy sees its 64 px SD3 latent); bf16 or
FP8 weights (see SERVER) served by vLLM's OpenAI server, so rollouts and labelling share one server and one code path.

    bash scripts/keyframe_vlm_server.sh                                  # vLLM server on :8011 (GPU 0)
    MUJOCO_GL=egl pixi run python scripts/keyframe_vlm.py label --workers 24       # demos -> outputs/keyframe_vlm/<store>/
    pixi run python scripts/keyframe_vlm.py summary                        # detection stats per episode
"""
import base64
import io
import json
import time
import urllib.request

MODEL = "Qwen/Qwen3.5-9B"          # user 2026-12-07: our existing Qwen, not a new download
URL = "http://127.0.0.1:8011/v1/chat/completions"
SAMPLE_RATE, COOLDOWN, IGNORE_BEFORE, MAX_EVENTS = 2, 96, 22, 1          # paper Table 5, BalanceBar
TASK = "lifting the red and blue bar so that it hangs level and sliding it into the slot"
EVENT = ("Is the gripper lifting the red and blue bar straight up from the middle while the bar is still close to the "
         "table surface?")
TEMPLATE = ("This is frame {timestep} from a robot demonstration of the task {task_description}. {event_prompt}. "
            "Look ONLY at this single frame. Answer with a single word: yes or no.")


def prompt(t):
    return TEMPLATE.format(timestep=t, task_description=TASK, event_prompt=EVENT)


def png_b64(img):
    from PIL import Image
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ask(img, t, url=URL, retries=30):
    """One VLM question about frame t (uint8 (H, W, 3)) -> (yes: bool, raw answer)."""
    body = json.dumps(dict(model=MODEL, temperature=0.0, max_tokens=3, seed=0,
                           chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=[
        dict(type="image_url", image_url=dict(url="data:image/png;base64," + png_b64(img))),
        dict(type="text", text=prompt(t))])])).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            ans = json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
            w = ans.strip().lower().lstrip("*\"' ").split()
            return bool(w) and w[0].startswith("yes"), ans
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(min(30, 2 ** k))


class Selector:
    """The paper's online key-frame rule. Call step(t, frame_fn) once per frame t = 0, 1, ..; frame_fn() is only called
    (and the VLM only asked) at the frames the rule samples. buffer = key-frame times, oldest first (<= MAX_EVENTS)."""
    def __init__(self, ask_fn=ask):
        self.ask, self.next_t, self.prev = ask_fn, IGNORE_BEFORE, False
        self.buffer, self.log, self.detections = [], [], []

    def step(self, t, frame_fn):
        if t != self.next_t:
            return False
        yes, raw = self.ask(frame_fn(), t)
        self.log.append((t, int(yes), raw))
        hit = yes and not self.prev
        self.prev = yes
        if hit:
            self.detections.append(t); self.buffer.append(t)
            if len(self.buffer) > MAX_EVENTS:
                self.buffer.pop(0)
            self.next_t = t + COOLDOWN
        else:
            self.next_t = t + SAMPLE_RATE
        return hit


def buffer_at(detections, t):
    """FIFO buffer (times) after the rule has seen frames 0..t, from the detection times."""
    return [d for d in detections if d <= t][-MAX_EVENTS:]


# ------------------------------------------------------------------ demo labelling (same rule, regenerated demos)
def _label_job(args):
    """Regenerate demo e closed-loop with the expert (exactly as scripts/generate_ogbar_search.py: same seed, pose, plan;
    open-loop action replay drifts in contact-rich episodes) and run the rule on its 512 px frames as they are rendered.
    Every queried frame's 64 px box mean is checked against the stored rgb."""
    import copy
    import os
    from pathlib import Path
    import numpy as np
    import yaml
    import zarr
    import ogbar.generate as G
    e, m, root, store, outdir = args
    fn = Path(outdir) / f"ep{e:05d}.json"
    if fn.exists():
        return e, "done"
    st = zarr.open_group(str(Path(root) / store), mode="r")
    ends = st["episode_ends"][:].astype(np.int64); s0 = 0 if e == 0 else int(ends[e - 1]); L = int(ends[e]) - s0
    rgb = st["rgb"][s0:s0 + L]
    sel = Selector(); diffs = []; t0 = time.time()

    class Sink:                              # stands in for the episode's mp4 writer: gets every 512 px frame, in order
        t = 0
        def append_data(self, o):
            t = Sink.t; Sink.t += 1
            if t < L:
                if sel.next_t == t:
                    diffs.append(int(np.abs(G.box_mean(o, 64).astype(int) - rgb[t].astype(int)).max()))
                sel.step(t, lambda: o)
        def close(self):
            pass

    G.open_video = lambda path, crf: Sink()
    cfg = copy.deepcopy(yaml.safe_load(open(Path(root) / "configs/data/ogbar_v5.yaml")))
    cfg["play"]["com_rule"] = "legacy"                        # as generate_ogbar_search.py
    G.run_play_episode(cfg, int(m["seed"]), plan=["search", "pair"], bar_pose=tuple(m["pose"]), max_steps=3000,
                       pre_lifted=True, video_path="sink")
    r = dict(ep=e, frames=L, rendered=Sink.t, queries=[[t, y] for t, y, _ in sel.log],
             answers_raw=sorted({a for _, _, a in sel.log}), detections=sel.detections,
             replay_rgb_maxdiff=max(diffs) if diffs else 0, seconds=round(time.time() - t0, 1), pid=os.getpid())
    tmp = fn.with_suffix(".tmp"); tmp.write_text(json.dumps(r) + "\n"); tmp.rename(fn)
    return e, r


if __name__ == "__main__":
    import argparse
    import sys
    from multiprocessing import Pool
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["label", "summary", "ask"])
    p.add_argument("--store", default="data/ogbar_v5_search.zarr")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--eps", default=None, help="a:b episode range (default: every seated episode)")
    p.add_argument("--image", default=None, help="ask: a png to ask about")
    a = p.parse_args()
    outdir = ROOT / "outputs/keyframe_vlm" / Path(a.store).stem
    meta = {m["episode_index"]: m for m in map(json.loads, open(ROOT / a.store.replace(".zarr", "_episodes.jsonl")))}
    if a.cmd == "ask":
        import numpy as np
        from PIL import Image
        print(ask(np.asarray(Image.open(a.image).convert("RGB")), 100))
    elif a.cmd == "label":
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "config.json").write_text(json.dumps(dict(model=MODEL, sample_rate=SAMPLE_RATE, cooldown=COOLDOWN,
                                                            ignore_before=IGNORE_BEFORE, max_events=MAX_EVENTS,
                                                            prompt_example=prompt(100)), indent=1) + "\n")
        eps = sorted(e for e, m in meta.items() if m["seated"])
        if a.eps:
            lo, hi = map(int, a.eps.split(":")); eps = [e for e in eps if lo <= e < hi]
        jobs = [(e, meta[e], str(ROOT), a.store, str(outdir)) for e in eps]
        t0 = time.time(); n = 0
        with Pool(a.workers) as pool:
            for e, r in pool.imap_unordered(_label_job, jobs):
                n += 1
                if r != "done":
                    print(json.dumps(dict(ep=e, n=n, of=len(jobs), q=len(r["queries"]), det=r["detections"],
                                          rgb_diff=r["replay_rgb_maxdiff"], s=r["seconds"], el=round(time.time() - t0))),
                          flush=True)
    else:
        import numpy as np
        rs = [json.loads(f.read_text()) for f in sorted(outdir.glob("ep*.json"))]
        nd = np.array([len(r["detections"]) for r in rs]); first = np.array([r["detections"][0] if r["detections"] else -1 for r in rs])
        yes = np.array([np.mean([y for _, y in r["queries"]]) if r["queries"] else 0 for r in rs])
        print(f"{len(rs)} episodes; detections per episode: mean {nd.mean():.2f}, share with 0 / 1 / 2 / 3+: "
              f"{(nd == 0).mean():.2f} / {(nd == 1).mean():.2f} / {(nd == 2).mean():.2f} / {(nd >= 3).mean():.2f}; "
              f"first detection frame median {np.median(first[first >= 0]) if (first >= 0).any() else None}; "
              f"share of yes answers {yes.mean():.3f}; queries per episode {np.mean([len(r['queries']) for r in rs]):.0f}; "
              f"max replay rgb diff {max(r['replay_rgb_maxdiff'] for r in rs)}; raw answers "
              f"{sorted(set(sum((r['answers_raw'] for r in rs), [])))[:10]}")

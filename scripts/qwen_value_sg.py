"""Can Qwen3.5-9B act as a value function V(h, tau) on the shell game? (user, 2026-11-21)

V(h, tau) = how likely the test tau (an action and the frames it produces) is, given the history h.
    h    = the real 512 px frames of a training episode from frame 0 up to the frame before its first end lift
           (start reveal of the ball + every swap), 20 fps
    tau  = 12 frames from the lift onset: 4 up, 4 shown, 4 down
           real    : the episode's own lift                         -> truly consistent (V should be ~1)
           spliced : the same cup's first lift from a donor episode with the OPPOSITE outcome (ball <-> empty);
                     the scene is identical except the ball, so only memory can tell        -> V should be ~0
Episodes: outputs/qwen_value_sg/episodes.json (8 ball + 8 empty first lifts per swap count 0-4, start shows the ball).

    pixi run -e vllm python scripts/qwen_value_sg.py --variant task_track --n-per-cell 2   # pilot
    pixi run -e vllm python scripts/qwen_value_sg.py --variant task_track                  # all 160 questions
Output: outputs/qwen_value_sg/<variant>.jsonl (one line per question: ids, truth, thinking, answer, probability).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import event_memory_g1 as em  # noqa: E402

OUT = ROOT / "outputs/qwen_value_sg"
TEST_LEN = 12

PROMPTS = {
    # no task words (the generality rule of docs/EVENT_MEMORY.md)
    "generic": dict(
        head="You will see two videos of one continuous recording, from a single fixed camera.",
        question=(
            "Video 2 is offered as the continuation of Video 1. Some objects can be hidden from view at times. "
            "Using everything you saw in Video 1, judge how likely it is that what Video 2 shows, in particular "
            "anything that becomes visible in it, is what really happens next.\n"
            "Answer with a JSON object: {\"reasoning_summary\": \"<two sentences>\", "
            "\"expected_in_video_2\": \"<what you expected to become visible>\", "
            "\"seen_in_video_2\": \"<what became visible>\", \"probability\": <0-100>}")),
    # task words, explicit tracking
    "task_track": dict(
        head=("You will see two videos of one continuous recording of a cups-and-ball game, from a single fixed "
              "camera. There are three identical cups standing in three positions (left, middle, right). A yellow "
              "ball is under one of them. Cups may be lifted (showing what is under them) and pairs of cups may "
              "swap positions; the ball always moves with the cup it is under."),
        question=(
            "Video 1 is the history. Video 2 is offered as what happens next: one cup is lifted.\n"
            "Do this carefully:\n"
            "1. From the start of Video 1, find which position the ball is in when it is shown.\n"
            "2. Go through Video 1 in time order. For every swap, write its time, which two positions swapped, and "
            "where the ball is after it.\n"
            "3. State where the ball must be at the end of Video 1.\n"
            "4. In Video 2, note which position is lifted and whether the ball is visible under it.\n"
            "5. Judge how likely it is that Video 2 is what really happens next, given Video 1. A lift that shows "
            "the ball where it cannot be, or no ball where it must be, is very unlikely.\n"
            "Answer with a JSON object: {\"ball_start\": \"left|middle|right\", \"swaps\": [\"<time>: <pos>-<pos>, "
            "ball now <pos>\", ...], \"ball_end\": \"left|middle|right\", \"lifted\": \"left|middle|right\", "
            "\"ball_seen_in_video_2\": true|false, \"probability\": <0-100>}")),
    # task words, predict before looking at Video 2 (commit to a prediction, then compare)
    "task_predict": dict(
        head=("You will see two videos of one continuous recording of a cups-and-ball game, from a single fixed "
              "camera. There are three identical cups in three positions (left, middle, right) and one yellow ball "
              "under one of them. When two cups swap positions, the ball travels with its cup. Swaps can be fast: "
              "look at every frame."),
        question=(
            "Step A (use Video 1 only, do not look at Video 2 yet): say where the ball starts, list every swap with "
            "its time and the ball's position after it, and give the ball's final position.\n"
            "Step B: in Video 2 one cup is lifted. Before checking what Video 2 shows, write the probability you "
            "give to the ball being under that cup.\n"
            "Step C: now look at Video 2: is the ball visible under the lifted cup?\n"
            "Step D: the probability that Video 2 is the true continuation of Video 1 is your Step B probability if "
            "the ball is visible, and 100 minus it if not.\n"
            "Answer with a JSON object: {\"ball_start\": \"left|middle|right\", \"swaps\": [\"<time>: <pos>-<pos>, "
            "ball now <pos>\", ...], \"ball_end\": \"left|middle|right\", \"lifted\": \"left|middle|right\", "
            "\"p_ball_under_lifted\": <0-100>, \"ball_seen_in_video_2\": true|false, \"probability\": <0-100>}")),
    # task words + how to read a swap: the two moving cups trade places, the third stays still (an easy visual cue)
    "task_still": dict(
        head=("You will see two videos of one continuous recording of a cups-and-ball game, from a single fixed "
              "camera. Three identical red cups stand in three positions: left, middle, right. A yellow ball is under "
              "one of them. How the game works: first one or more cups are lifted to show the ball, then put down. "
              "Then the cups may be swapped. In a swap, exactly two cups slide past each other and trade positions, "
              "while the third cup does not move at all. Each swap takes about 0.3 seconds, and swaps can follow each "
              "other directly. The ball always travels with the cup it is under. Every frame is shown, in slow "
              "motion, so look at each one."),
        question=(
            "Video 1 is the history. Video 2 is offered as what happens next: one cup is lifted.\n"
            "1. Where is the ball when it is shown at the start of Video 1?\n"
            "2. Count the swaps in Video 1. For each swap, the easiest cue is the cup that stays still: write the "
            "time, which position stayed still, therefore which two positions traded, and where the ball is after "
            "it (if the ball's position is one of the two that traded, it moves to the other one; otherwise it "
            "stays).\n"
            "3. Where must the ball be at the end of Video 1?\n"
            "4. In Video 2, which position is lifted, and is the ball visible under it?\n"
            "5. How likely is it that Video 2 is what really happens next, given Video 1? If the ball appears "
            "where it cannot be, or does not appear where it must be, that is very unlikely; if what is shown "
            "matches where the ball must be, it is very likely. Give a lower number only to the extent you are "
            "unsure of your tracking.\n"
            "Answer with a JSON object: {\"ball_start\": \"left|middle|right\", \"swaps\": [\"<time>: still "
            "<pos>, <pos>-<pos> traded, ball now <pos>\", ...], \"ball_end\": \"left|middle|right\", \"lifted\": "
            "\"left|middle|right\", \"ball_seen_in_video_2\": true|false, \"probability\": <0-100>}")),
}

SLOW = {"task_still"}                 # variants that see every frame twice (each 2-frame temporal patch = one frame)


def questions(n_per_cell):
    sel = json.loads((OUT / "episodes.json").read_text())
    qs = []
    for ep in sel["episodes"]:
        fl = sel["first_lift"][str(ep)]
        qs.append(dict(ep=ep, n_swaps=fl["n_swaps"], slot=fl["slot"], ball_real=fl["ball"], onset=fl["onset"],
                       donor=sel["donor"][str(ep)]))
    if n_per_cell:                                     # pilot: first n of each (swaps, ball) cell
        keep, cnt = [], {}
        for q in qs:
            c = (q["n_swaps"], q["ball_real"])
            if cnt.get(c, 0) < n_per_cell:
                keep.append(q)
                cnt[c] = cnt.get(c, 0) + 1
        qs = keep
    out = []
    for q in qs:
        for real in (True, False):
            out.append(dict(q, real=real, ball_shown=q["ball_real"] if real else 1 - q["ball_real"]))
    return out


def clip(frames, idx, slow=False):
    """frames[idx] + Qwen video metadata with absolute timestamps. slow: every frame twice, at 2x fps, so each of
    Qwen's 2-frame temporal patches holds a single frame (the times stay the real seconds)."""
    idx = list(idx)
    if not slow:
        idx = idx[: len(idx) // 2 * 2]
        meta = dict(fps=em.SRC_FPS, total_num_frames=max(idx) + 1, frames_indices=idx,
                    duration=(max(idx) + 1) / em.SRC_FPS, do_sample_frames=False, video_backend="pyav")
        return np.stack([frames[i] for i in idx]), meta
    meta = dict(fps=2 * em.SRC_FPS, total_num_frames=2 * (max(idx) + 1), frames_indices=[2 * i + k for i in idx for k in (0, 1)],
                duration=(max(idx) + 1) / em.SRC_FPS, do_sample_frames=False, video_backend="pyav")
    return np.stack([frames[i] for i in idx for _ in (0, 1)]), meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(PROMPTS), default="task_track")
    p.add_argument("--n-per-cell", type=int, default=0, help="pilot: questions per (swaps, outcome) cell; 0 = all")
    p.add_argument("--think", type=int, default=6000)
    p.add_argument("--answer", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--chunk", type=int, default=32, help="questions per Engine call; results are appended after each")
    a = p.parse_args()
    em.set_dataset("sg04s20")
    qs = questions(a.n_per_cell)
    cache = {}
    contents = []
    P = PROMPTS[a.variant]
    for q in qs:
        for e in (q["ep"], q["donor"]):
            if e not in cache:
                cache[e] = em.load_video(e)
        o = q["onset"]
        donor_onset = json.loads((OUT / "episodes.json").read_text())["first_lift"][str(q["donor"])]["onset"]
        slow = a.variant in SLOW
        hist = clip(cache[q["ep"]], range(0, o), slow)
        src, so = (cache[q["ep"]], o) if q["real"] else (cache[q["donor"]], donor_onset)
        # the test clip keeps the history's clock: its frames are placed at times o .. o+11
        spliced = {o + i: src[so + i] for i in range(TEST_LEN)}
        test_frames, test_meta = clip(spliced, range(o, o + TEST_LEN), slow)
        contents.append([
            {"type": "text", "text": P["head"]},
            {"type": "text", "text": f"Video 1 (history): seconds 0.0 to {o / em.SRC_FPS:.2f}."},
            {"type": "video", "video": hist},
            {"type": "text", "text": f"Video 2 (offered continuation): seconds {o / em.SRC_FPS:.2f} to "
                                     f"{(o + TEST_LEN) / em.SRC_FPS:.2f}."},
            {"type": "video", "video": (test_frames, test_meta)},
            {"type": "text", "text": P["question"]}])
    n_frames = (max(q["onset"] for q in qs) + TEST_LEN) * (2 if a.variant in SLOW else 1)
    eng = em.Engine(max_model_len=32000, max_num_seqs=16, video_pixels=(n_frames + 2) * 512 * 512, max_videos=2,
                    gpu_mem=0.88, seed=a.seed)
    out = OUT / f"{a.variant}{a.tag}{'_pilot' if a.n_per_cell else ''}.jsonl"
    key = lambda q: (q["ep"], q["real"])
    done = {key(json.loads(line)) for line in open(out)} if out.exists() else set()   # resumable
    todo = [i for i, q in enumerate(qs) if key(q) not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    n_ok = 0
    for c0 in range(0, len(todo), a.chunk):                     # write after every chunk: a crash loses one chunk
        idx = todo[c0:c0 + a.chunk]
        res = eng.chat([contents[i] for i in idx], think_budget=a.think, answer_tokens=a.answer)
        with open(out, "a") as f:
            for i, r in zip(idx, res):
                q = qs[i]
                parsed = em.parse_json(r["answer"], key="probability")
                prob = None
                if isinstance(parsed, dict):
                    try:
                        prob = float(parsed["probability"]) / 100
                        n_ok += 1
                    except (TypeError, ValueError, KeyError):
                        pass
                f.write(json.dumps(dict(q, variant=a.variant, prob=prob, parsed=parsed, **r)) + "\n")
        print(f"chunk {c0 // a.chunk + 1}: {c0 + len(idx)}/{len(todo)} written, {n_ok} parsed", flush=True)
    print(f"{out}: done, {n_ok}/{len(todo)} parsed this run", flush=True)

if __name__ == "__main__":
    main()

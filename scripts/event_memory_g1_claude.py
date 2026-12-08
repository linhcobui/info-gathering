"""Claude models as the G1 annotator (docs/EVENT_MEMORY.md), same protocol as Qwen's `annotate`, one episode.

A Claude subagent drives this script clip by clip:

    pixi run -e vllm python scripts/event_memory_g1_claude.py step --episode E --tag sonnet
        -> prints the prompt for the next 4 s clip (same text Qwen got: vocabulary, the log so far, "New
           observations, seconds s0 to s1", the annotation instructions) and the paths of that clip's frame sheets
    (agent reads the sheets, writes its JSON answer to a file)
    pixi run -e vllm python scripts/event_memory_g1_claude.py step --episode E --tag sonnet --answer FILE
        -> records the answer with Qwen's rules (only `supported` events of the frozen schema enter the log, write
           time = available_at clamped to the clip), then prints the next clip's prompt, or DONE

Causality is enforced by construction: a clip's frames are rendered only when the previous clip's answer is in.
Frames: the same 8 fps / 512 px frames Qwen got, as 2 sheets of 16 frames (4 x 4 tiles of 384 px), each tile labelled
with its absolute time (Qwen gets the same times as text tokens). Output: <G1 dir>/claude/<tag>/ep*.json in the
`annotate` format, so `event_memory_g1_video.py` and the scorer read it unchanged.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_memory_g1 as g  # noqa: E402

TILE, GRID = 384, 4
LABEL_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)


def sheets(ep, s0, s1, out_dir, k):
    frames, meta, _ = g.episode_frames(ep, s0, s1)
    times = [i / g.SRC_FPS for i in meta["frames_indices"]]
    paths = []
    out_dir.mkdir(parents=True, exist_ok=True)
    per = GRID * GRID
    for s in range(0, len(frames), per):
        img = Image.new("RGB", (GRID * TILE, GRID * TILE), "black")
        dr = ImageDraw.Draw(img)
        for j, (f, t) in enumerate(zip(frames[s:s + per], times[s:s + per])):
            x, y = (j % GRID) * TILE, (j // GRID) * TILE
            img.paste(Image.fromarray(f).resize((TILE, TILE)), (x, y))
            dr.rectangle([x, y, x + 92, y + 30], fill="black")
            dr.text((x + 6, y + 2), f"{t:.2f} s", font=LABEL_FONT, fill="white")
        p = out_dir / f"clip{k:02d}_{chr(ord('a') + s // per)}.png"
        img.save(p)
        paths.append(str(p))
    return paths, len(frames)


def cmd_step(a):
    schema = json.loads((g.OUT / "schema.json").read_text())
    ids = json.loads((g.OUT / "schema_ids.json").read_text())
    d = g.OUT / "claude" / a.tag
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"ep{a.episode:05d}.json"
    if f.exists():
        st = json.loads(f.read_text())
    else:
        n = len(g.load_video(a.episode))
        dur = n / g.SRC_FPS
        st = dict(episode=a.episode, duration=dur, clip_s=a.clip_s, fps=g.FPS, annotator=a.tag, calls=[], log=[],
                  clips=[(float(s0), float(min(dur, s0 + a.clip_s))) for s0 in np.arange(0, dur, a.clip_s)
                         if min(dur, s0 + a.clip_s) - s0 >= 0.5])
    if a.answer:
        if len(st["calls"]) >= len(st["clips"]):
            sys.exit("all clips already answered")
        s0, s1 = st["clips"][len(st["calls"])]
        text = Path(a.answer).read_text()
        parsed = g.parse_json(text, key="events")
        evs = (parsed or {}).get("events", []) if isinstance(parsed, dict) else []
        for ev in evs:                                                  # identical rules to cmd_annotate
            if not isinstance(ev, dict):
                continue
            ok, why = g.validate(ev, ids)
            try:
                t = float(ev.get("available_at"))
            except (TypeError, ValueError):
                t = s1
            ev["write_time"] = min(max(t, s0), s1)
            ev["codable"], ev["invalid_reason"] = ok, why
            if ev.get("status") == "supported" and ok:
                st["log"].append(dict(type=ev["type"], arguments=ev.get("arguments") or {},
                                      available_at=ev["write_time"], clip=[s0, s1]))
        st["calls"].append(dict(answer=text, parsed=parsed, json_ok=parsed is not None, clip=[s0, s1]))
        f.write_text(json.dumps(st, indent=1))
        bad = [ev.get("invalid_reason") for ev in evs if isinstance(ev, dict) and not ev.get("codable")]
        print(f"recorded clip {len(st['calls'])}/{len(st['clips'])}: json={'ok' if parsed is not None else 'FAILED'}, "
              f"{len(evs)} events, {len(st['log'])} in log" + (f", not codable: {bad}" if bad else ""))
    f.write_text(json.dumps(st, indent=1))
    k = len(st["calls"])
    if k >= len(st["clips"]):
        print("DONE")
        return
    s0, s1 = st["clips"][k]
    paths, n = sheets(a.episode, s0, s1, d / f"ep{a.episode:05d}_frames", k)
    print(f"=== clip {k + 1} of {len(st['clips'])} ===\nFRAME SHEETS ({n} frames at {g.FPS:g} fps, left to right, top to "
          f"bottom, each labelled with its time): " + " ".join(paths) + "\n=== PROMPT ===")
    print(g.schema_text(schema) + "\n\n" + g.log_text(st["log"]) +
          f"\n\nNew observations, seconds {s0:.1f} to {s1:.1f} of the sequence: [the frame sheets above]\n\n" +
          g.ANNOTATE_PROMPT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="v3red", choices=sorted(g.DATASETS))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("step")
    s.add_argument("--episode", type=int, required=True)
    s.add_argument("--tag", required=True, help="annotator name, e.g. sonnet-5.5")
    s.add_argument("--answer", help="file with the JSON answer for the current clip")
    s.add_argument("--clip-s", type=float, default=4.0)
    a = p.parse_args()
    g.set_dataset(a.dataset)
    dict(step=cmd_step)[a.cmd](a)


if __name__ == "__main__":
    main()

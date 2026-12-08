"""Annotated videos of G1 causal annotation (docs/EVENT_MEMORY.md): episode frames + the discovered vocabulary on top +
Qwen's event log growing as each event is written + the privileged events (scoring only) + the drawer count each
side implies. Each Qwen event is coloured by the scoring match (tolerance --tol s, same matcher as `score`):
black = matched a true event, red = scored category but no true event (false positive), grey = a type the score
ignores. True events: black = found by Qwen, red = missed.

    pixi run -e vllm python scripts/event_memory_g1_video.py --pick           # one failure + one success
    pixi run -e vllm python scripts/event_memory_g1_video.py --episodes 262 405

Selection with --pick: failure = wrong drawer count at the first reopening AND at least one OpenDrawer that matches no
true open; success = right count with >= 2 cubes hidden (if any), then fewest scoring errors.
Output: <annotate dir>/../videos/ep*_{fail,ok}.mp4
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_memory_g1 as g  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/opentype/urw-base35")
F = lambda s, bold=False: ImageFont.truetype(str(FONT_DIR / ("P052-Bold.otf" if bold else "P052-Roman.otf")), s)
INK, RED, ORANGE, GREY, LIGHT = (20, 20, 20), (241, 49, 75), (255, 149, 0), (150, 150, 150), (235, 235, 235)
CATS = ["in", "out", "open", "close"]
TRUTH_TEXT = {"in": "cube into drawer", "out": "cube out of drawer", "open": "drawer opened", "close": "drawer closed",
              "move": "cube moved on table"}


def analyse(r, d, smap, tol):
    """-> qwen events [(t, type, args, category, status)], truth [(t, category, found)], counts."""
    tr = g.truth_events(d)
    pr = [(ev["available_at"], ev["type"], ev.get("arguments") or {}) + g.map_event(ev, smap) for ev in r["log"]]
    q_status = ["ignored" if c == "ignore" else "fp" for *_, c, _ in pr]
    t_found = [None if c == "move" else False for _, c, _ in tr]
    for c in CATS:
        ti = [i for i, x in enumerate(tr) if x[1] == c]
        pi = [j for j, x in enumerate(pr) if x[3] == c]
        for a, b in g.match([(tr[i][0], tr[i][2]) for i in ti], [(pr[j][0], pr[j][4]) for j in pi], tol):
            t_found[ti[a]] = True
            q_status[pi[b]] = "ok"
    q = [(t, ty, args, cat, st) for (t, ty, args, cat, _), st in zip(pr, q_status)]
    truth = [(t, c, f) for (t, c, _), f in zip(tr, t_found)]
    return q, truth


def count_at(events, t_end):
    n = 0
    for t, cat in sorted(events):
        if t > t_end:
            break
        n += cat == "in"
        n -= cat == "out" and n > 0
    return n


def vocab_header(schema, width):
    img = Image.new("RGB", (width, 10), "white")
    f, fb = F(15), F(15, True)
    lines = []
    for t in schema["event_types"]:
        args = ", ".join(f"{a['name']} ∈ {{{', '.join(map(str, a.get('values', [])))}}}" for a in t.get("arguments", []))
        lines.append((t["name"], args))
    col_w = width // 2 - 20
    rows = (len(lines) + 1) // 2
    h = 40 + rows * 38
    img = Image.new("RGB", (width, h), "white")
    dr = ImageDraw.Draw(img)
    dr.text((14, 8), f"Discovered vocabulary ({len(lines)} event types, merged from 50 episodes, not edited)", font=F(17, True),
            fill=INK)
    for i, (name, args) in enumerate(lines):
        x, y = 14 + (i // rows) * (col_w + 20), 36 + (i % rows) * 38
        dr.text((x, y), name, font=fb, fill=INK)
        dr.text((x, y + 17), textwrap.shorten(args, 80, placeholder=" …") or "no arguments", font=F(13), fill=GREY)
    dr.line([(0, h - 1), (width, h - 1)], fill=GREY)
    return np.asarray(img)


def fmt_args(args):
    return ", ".join(f"{k}={v}" for k, v in args.items() if k != "object") or ""


def render(ep, ann_dir, out_path, tol, label):
    schema = json.loads((g.OUT / "schema.json").read_text())
    smap = json.loads((g.OUT / "score_map.json").read_text())
    L = [json.loads(l) for l in open(g.STORE / "episodes.jsonl")]
    r = json.loads((ann_dir / f"ep{ep:05d}.json").read_text())
    d = L[ep]
    q, truth = analyse(r, d, smap, tol)
    fo = d["marks"]["first_open"] / g.SRC_FPS
    n_true = len(d["plan"]["drawer"])
    n_log_fo = count_at([(t, c) for t, _, _, c, _ in q], fo)
    frames = g.load_video(ep)
    W_VID, W_PANEL = 512, 560
    W = W_VID + W_PANEL
    head = vocab_header(schema, W)
    fsm, fb, fbig = F(15), F(15, True), F(20, True)
    out = []
    step = 2                                                       # 20 fps source -> 10 fps video
    for i in range(0, len(frames), step):
        t = i / g.SRC_FPS
        panel = Image.new("RGB", (W_PANEL, 512), "white")
        dr = ImageDraw.Draw(panel)
        dr.text((12, 6), f"{label}   episode {ep}   t = {t:5.1f} s", font=fbig, fill=INK)
        # drawer count box
        n_true_now = count_at([(tt, c) for tt, c, _ in truth], t)
        n_log_now = count_at([(tt, c) for tt, _, _, c, _ in q], t)
        reveal = t >= fo
        y = 38
        dr.rectangle([12, y, W_PANEL - 12, y + 52], fill=LIGHT)
        dr.text((22, y + 5), f"cubes in drawer   true: {n_true_now}    from Qwen log: {n_log_now}", font=fb, fill=INK)
        msg = (f"first reopening at {fo:.1f} s: true {n_true}, log says {n_log_fo} "
               f"→ {'CORRECT' if n_true == n_log_fo else 'WRONG'}")
        dr.text((22, y + 27), msg, font=fsm,
                fill=(INK if n_true == n_log_fo else RED) if reveal else GREY)
        # Qwen log so far
        y = 100
        dr.text((12, y), "Qwen event log (write time = available_at)", font=fb, fill=INK)
        shown = [e for e in q if e[0] <= t]
        rows = 15
        for k, (tt, ty, args, cat, st) in enumerate(shown[-rows:]):
            col = {"ok": INK, "fp": RED, "ignored": GREY}[st]
            tag = {"ok": "", "fp": "   (no true event)", "ignored": ""}[st]
            line = f"{tt:5.1f}  {ty}  {fmt_args(args)}{tag}"
            new = t - tt < 1.0
            yy = y + 20 + k * 17
            if new:
                dr.rectangle([8, yy, W_PANEL - 8, yy + 16], fill=(255, 234, 204))
            dr.text((14, yy), line, font=fsm, fill=col)
        if len(shown) > rows:
            dr.text((W_PANEL - 120, y), f"(+{len(shown) - rows} earlier)", font=F(13), fill=GREY)
        # truth so far
        y = 380
        dr.line([(12, y - 6), (W_PANEL - 12, y - 6)], fill=GREY)
        dr.text((12, y), "True events (privileged, scoring only)", font=fb, fill=INK)
        shown_t = [e for e in truth if e[0] <= t]
        for k, (tt, c, found) in enumerate(shown_t[-6:]):
            col = GREY if found is None else (INK if found else RED)
            tag = "" if found is None else ("" if found else "   (missed)")
            dr.text((14, y + 20 + k * 17), f"{tt:5.1f}  {TRUTH_TEXT[c]}{tag}", font=fsm, fill=col)
        vid = Image.fromarray(frames[i]).resize((W_VID, 512))
        body = np.concatenate([np.asarray(vid), np.asarray(panel)], 1)
        out.append(np.concatenate([head, body], 0))
    h = out[0].shape[0] // 2 * 2
    out = [o[:h] for o in out]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_path, np.stack(out), fps=g.SRC_FPS / step, codec="libx264", plugin="pyav")
    return dict(episode=ep, true=n_true, log=n_log_fo,
                fp_open=sum(1 for e in q if e[3] == "open" and e[4] == "fp"), path=str(out_path))


def render_compare(ep, sources, out_path, tol):
    """Video | one column per annotator (its log, coloured by its own scoring match) | true events."""
    schema = json.loads((g.OUT / "schema.json").read_text())
    smap = json.loads((g.OUT / "score_map.json").read_text())
    d = [json.loads(l) for l in open(g.STORE / "episodes.jsonl")][ep]
    fo = d["marks"]["first_open"] / g.SRC_FPS
    n_true = len(d["plan"]["drawer"])
    cols, truth = [], None
    for name, path in sources:
        r = json.loads(Path(path).read_text())
        q, truth = analyse(r, d, smap, tol)
        cols.append((name, q))
    frames = g.load_video(ep)
    W_VID, W_COL = 512, 330
    W = W_VID + W_COL * (len(cols) + 1)
    head = vocab_header(schema, W)
    fsm, fb, fbig = F(14), F(16, True), F(20, True)
    summary = {}
    for name, q in cols:
        n_log = count_at([(t, c) for t, _, _, c, _ in q], fo)
        summary[name] = dict(count=n_log, fp=sum(e[4] == "fp" for e in q),
                             matched=sum(e[4] == "ok" for e in q))
    n_scored_truth = sum(x[2] is not None for x in truth)
    out, step = [], 2
    for i in range(0, len(frames), step):
        t = i / g.SRC_FPS
        reveal = t >= fo
        panel = Image.new("RGB", (W_COL * (len(cols) + 1), 512), "white")
        dr = ImageDraw.Draw(panel)
        for c, (name, q) in enumerate(cols + [("Ground truth", None)]):
            x0 = c * W_COL
            if c:
                dr.line([(x0, 0), (x0, 512)], fill=LIGHT, width=2)
            dr.text((x0 + 10, 6), name, font=fbig, fill=INK)
            if q is None:
                n_now = count_at([(tt, cc) for tt, cc, _ in truth], t)
                dr.text((x0 + 10, 32), f"cubes in drawer: {n_now}", font=fb, fill=INK)
                dr.text((x0 + 10, 52), f"at reopening ({fo:.1f} s): {n_true}", font=fsm, fill=INK if reveal else GREY)
                lines = [(tt, f"{tt:5.1f}  {TRUTH_TEXT[cc]}", GREY if f is None else INK) for tt, cc, f in truth]
            else:
                n_now = count_at([(tt, cc) for tt, _, _, cc, _ in q], t)
                s = summary[name]
                ok = s["count"] == n_true
                dr.text((x0 + 10, 32), f"cubes in drawer: {n_now}", font=fb, fill=INK)
                dr.text((x0 + 10, 52), f"at reopening: {s['count']}  {'correct' if ok else 'WRONG'}", font=fsm,
                        fill=(INK if ok else RED) if reveal else GREY)
                lines = []
                for tt, ty, args, cat, st in q:
                    vals = ", ".join(str(v) for k, v in args.items() if k != "object")
                    lines.append((tt, f"{tt:5.1f}  {ty}{' (' + vals + ')' if vals else ''}",
                                  {"ok": INK, "fp": RED, "ignored": GREY}[st]))
            shown = [l for l in lines if l[0] <= t]
            rows = 25
            for k, (tt, txt, col) in enumerate(shown[-rows:]):
                yy = 76 + k * 17
                if t - tt < 1.0:
                    dr.rectangle([x0 + 4, yy, x0 + W_COL - 4, yy + 16], fill=(255, 234, 204))
                dr.text((x0 + 10, yy), txt, font=fsm, fill=col)
        vid = Image.fromarray(frames[i]).resize((W_VID, 512))
        dr2 = ImageDraw.Draw(vid)
        dr2.rectangle([0, 0, 150, 26], fill="black")
        dr2.text((6, 3), f"ep {ep}  {t:5.1f} s", font=F(17, True), fill="white")
        body = np.concatenate([np.asarray(vid), np.asarray(panel)], 1)
        out.append(np.concatenate([head, body], 0))
    h, w = out[0].shape[0] // 2 * 2, out[0].shape[1] // 2 * 2
    out = [o[:h, :w] for o in out]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_path, np.stack(out), fps=g.SRC_FPS / step, codec="libx264", plugin="pyav")
    return dict(episode=ep, true=n_true, scored_true_events=n_scored_truth, annotators=summary, path=str(out_path))


def pick(ann_dir, tol):
    smap = json.loads((g.OUT / "score_map.json").read_text())
    L = [json.loads(l) for l in open(g.STORE / "episodes.jsonl")]
    fails, oks = [], []
    for f in sorted(ann_dir.glob("ep*.json")):
        r = json.loads(f.read_text())
        d = L[r["episode"]]
        q, truth = analyse(r, d, smap, tol)
        fo = d["marks"]["first_open"] / g.SRC_FPS
        right = count_at([(t, c) for t, _, _, c, _ in q], fo) == len(d["plan"]["drawer"])
        fp_open = sum(1 for e in q if e[3] == "open" and e[4] == "fp")
        errors = sum(e[4] == "fp" for e in q) + sum(x[2] is False for x in truth)
        n_drawer = len(d["plan"]["drawer"])
        if not right and fp_open:
            fails.append((-fp_open, r["episode"]))
        if right:
            oks.append((n_drawer < 2, errors, -n_drawer, r["episode"]))  # >= 2 cubes hidden, then fewest errors
    return sorted(fails)[0][1] if fails else None, sorted(oks)[0][-1] if oks else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="v3red", choices=sorted(g.DATASETS))
    p.add_argument("--annotate-dir", default="annotate", help="sub-directory of the G1 output dir")
    p.add_argument("--episodes", type=int, nargs="*")
    p.add_argument("--pick", action="store_true")
    p.add_argument("--tol", type=float, default=4.0)
    p.add_argument("--compare", nargs="+", metavar="NAME=PATH",
                   help="side-by-side annotators for the one episode in --episodes, e.g. Qwen=.../annotate/ep01.json")
    a = p.parse_args()
    g.set_dataset(a.dataset)
    ann = g.OUT / a.annotate_dir
    vids = g.OUT / "videos" / a.annotate_dir
    if a.compare:
        (ep,) = a.episodes
        srcs = [tuple(x.split("=", 1)) for x in a.compare]
        name = "_vs_".join(n.split()[0].lower() for n, _ in srcs)
        print(json.dumps(render_compare(ep, srcs, g.OUT / "videos" / f"ep{ep:05d}_{name}.mp4", a.tol)))
        return
    jobs = [(e, "") for e in (a.episodes or [])]
    if a.pick:
        fail, ok = pick(ann, a.tol)
        jobs += [(fail, "fail"), (ok, "ok")]
    for ep, tag in jobs:
        if ep is None:
            print(f"no episode for {tag}")
            continue
        label = {"fail": "FAILURE", "ok": "SUCCESS"}.get(tag, "")
        res = render(ep, ann, vids / f"ep{ep:05d}{'_' + tag if tag else ''}.mp4", a.tol, label)
        print(json.dumps(res))


if __name__ == "__main__":
    main()

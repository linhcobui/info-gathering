"""Score and visualise the Qwen value-function runs (scripts/qwen_value_sg.py).

    pixi run python scripts/qwen_value_report.py outputs/qwen_value_sg/task_track.jsonl [more.jsonl ...]

Per run: probability Qwen gives the shown test, real (truth ~1) vs spliced (truth ~0), by swap count; accuracy at 0.5;
AUROC real-vs-spliced; and where its reasoning breaks (start position, final position, which cup is lifted, whether the
ball is seen in the test), checked against the store's privileged ball_slot (evaluation only).
Writes <out>/summary.json and <out>/qwen_value.html (one card per question: frame strips, truth, answer, reasoning).
"""
import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import zarr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/shellgame_train04s.zarr"
MP4 = ROOT / "data/shellgame_train04s_512px/ep{:05d}.mp4"
POS = ["left", "middle", "right"]
OUT = ROOT / "outputs/qwen_value_sg"


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def load_rows(paths, mean_of=None):
    """Rows of every file, each labelled by its file stem. mean_of: stems whose probabilities are averaged per question
    into an extra run '<first stem> (mean of k)' (self-consistency: several sampled answers -> one V)."""
    rows = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            r["variant"] = Path(p).stem
            rows.append(r)
    if mean_of:
        key = lambda r: (r["ep"], r["real"])
        groups = {}
        for r in rows:
            if r["variant"] in mean_of:
                groups.setdefault(key(r), []).append(r)
        name = f"{mean_of[0]} (mean of {len(mean_of)})"
        for k, rs in groups.items():
            ps = [r["prob"] for r in rs if r["prob"] is not None]
            m = dict(rs[0], variant=name, prob=float(np.mean(ps)) if ps else None)
            m["answer"] = "\n\n---\n\n".join(f"[{r['variant']}] p = {r['prob']}\n{r['answer']}" for r in rs)
            m["thinking"] = "\n\n---\n\n".join(f"[{r['variant']}]\n{r['thinking']}" for r in rs)
            m["new_tokens"] = sum(r["new_tokens"] for r in rs)
            m["thinking_cut"] = any(r["thinking_cut"] for r in rs)
            rows.append(m)
    return rows


def truth(rows):
    g = zarr.open_group(STORE, mode="r")
    st0 = np.r_[0, g["episode_ends"][:-1]]
    bs = g["ball_slot"]
    for r in rows:
        s0 = int(st0[r["ep"]])
        r["true_start"] = POS[int(bs[s0 + 5])]                       # during the start reveal
        r["true_end"] = POS[int(bs[s0 + r["onset"] - 1])]             # just before the lift
        r["true_lifted"] = POS[r["slot"]]
    return rows


def score(rows):
    out = {}
    for v in sorted({r["variant"] for r in rows}, key=lambda v: ("mean" not in v, "pilot" in v, v)):
        R = [r for r in rows if r["variant"] == v]
        res = {"n": len(R), "parsed": sum(r["prob"] is not None for r in R)}
        for n in ["all"] + sorted({r["n_swaps"] for r in R}):
            S = [r for r in R if (n == "all" or r["n_swaps"] == n) and r["prob"] is not None]
            pr = [r["prob"] for r in S if r["real"]]
            ps = [r["prob"] for r in S if not r["real"]]
            acc = np.mean([(r["prob"] > 0.5) == r["real"] for r in S]) if S else float("nan")

            def frac(key, tkey):
                ok = [r for r in S if isinstance(r.get("parsed"), dict) and key in r["parsed"]]
                return float(np.mean([str(r["parsed"][key]).strip().lower() == r[tkey] for r in ok])) if ok else None

            seen = [r for r in S if isinstance(r.get("parsed"), dict) and "ball_seen_in_video_2" in r["parsed"]]
            res[str(n)] = dict(
                n=len(S), p_real=float(np.mean(pr)) if pr else None, p_spliced=float(np.mean(ps)) if ps else None,
                accuracy=float(acc), auroc=auroc(pr, ps),
                start_right=frac("ball_start", "true_start"), end_right=frac("ball_end", "true_end"),
                lifted_right=frac("lifted", "true_lifted"),
                seen_right=float(np.mean([bool(r["parsed"]["ball_seen_in_video_2"]) == bool(r["ball_shown"])
                                          for r in seen])) if seen else None)
        out[v] = res
    return out


def thumbs(ep, idx, size=72):
    """Thumbnails from the store's 224 px frames (same renders as the 512 px mp4 Qwen saw)."""
    g = zarr.open_group(STORE, mode="r")
    s0 = int(np.r_[0, g["episode_ends"][:-1]][ep])
    rgb = g["rgb"].get_orthogonal_selection((np.array(idx) + s0,))
    ims = [Image.fromarray(f).resize((size, size), Image.BILINEAR) for f in rgb]
    strip = Image.new("RGB", (size * len(ims), size))
    for k, im in enumerate(ims):
        strip.paste(im, (k * size, 0))
    buf = io.BytesIO()
    strip.save(buf, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def page(rows, summ, out, card_variants=None):
    sel = json.loads((OUT / "episodes.json").read_text())
    cards = []
    strip_cache, ids = {}, {}
    card_rows = [r for r in rows if card_variants is None or r["variant"] in card_variants]
    for r in sorted(card_rows, key=lambda r: (r["variant"], r["n_swaps"], r["ep"], not r["real"])):
        o = r["onset"]
        hkey = (r["ep"], "h")
        if hkey not in strip_cache:
            strip_cache[hkey] = thumbs(r["ep"], list(range(0, o, 2)))
            ids[hkey] = f"s{len(ids)}"
        src, so = (r["ep"], o) if r["real"] else (r["donor"], sel["first_lift"][str(r["donor"])]["onset"])
        tkey = (src, so)
        if tkey not in strip_cache:
            strip_cache[tkey] = thumbs(src, list(range(so, so + 12, 2)))
            ids[tkey] = f"s{len(ids)}"
        p = r["prob"]
        right = p is not None and (p > 0.5) == r["real"]
        pd = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
        cards.append(dict(variant=r["variant"], swaps=r["n_swaps"], real=r["real"], right=right,
                          html=f"""
<article class="card {'ok' if right else 'bad'}" data-variant="{r['variant']}" data-swaps="{r['n_swaps']}" data-real="{int(r['real'])}" data-right="{int(right)}">
  <header>
    <span class="chip">{r['n_swaps']} swap{'s' if r['n_swaps'] != 1 else ''}</span>
    <span class="chip {'real' if r['real'] else 'fake'}">{'real lift' if r['real'] else 'spliced lift'}</span>
    <span class="ep">ep {r['ep']}{'' if r['real'] else f" · lift from ep {r['donor']}"}</span>
    <span class="prob">{'—' if p is None else f'{100 * p:.0f}%'}</span>
  </header>
  <div class="strips">
    <figure><img data-s="{ids[hkey]}" alt="history frames"><figcaption>h: frames 0–{o - 1}, every 2nd</figcaption></figure>
    <figure><img data-s="{ids[tkey]}" alt="test frames"><figcaption>τ: lift of the {r['true_lifted']} cup, ball {'shown' if r['ball_shown'] else 'not shown'}</figcaption></figure>
  </div>
  <table class="facts">
    <tr><th></th><th>truth</th><th>Qwen</th></tr>
    <tr><td>ball at start</td><td>{r['true_start']}</td><td>{html.escape(str(pd.get('ball_start', '—')))}</td></tr>
    <tr><td>ball before lift</td><td>{r['true_end']}</td><td>{html.escape(str(pd.get('ball_end', '—')))}</td></tr>
    <tr><td>cup lifted</td><td>{r['true_lifted']}</td><td>{html.escape(str(pd.get('lifted', '—')))}</td></tr>
    <tr><td>ball seen in τ</td><td>{bool(r['ball_shown'])}</td><td>{html.escape(str(pd.get('ball_seen_in_video_2', '—')))}</td></tr>
    <tr><td>V(h, τ)</td><td>{'≈ 100%' if r['real'] else '≈ 0%'}</td><td>{'—' if p is None else f'{100 * p:.0f}%'}</td></tr>
  </table>
  <details><summary>Qwen's answer</summary><pre>{html.escape(r['answer'].strip())}</pre></details>
  <details><summary>Qwen's reasoning ({r['new_tokens']} tokens{', budget hit' if r['thinking_cut'] else ''})</summary><pre>{html.escape(r['thinking'].strip())}</pre></details>
</article>"""))
    # summary table + chart data
    variants = list(summ)
    rows_html = []
    for v in variants:
        s = summ[v]
        for n in [k for k in s if k not in ("n", "parsed")]:
            d = s[n]
            f = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
            rows_html.append(f"<tr><td>{v}</td><td>{n}</td><td>{d['n']}</td><td>{f(d['p_real'])}</td>"
                             f"<td>{f(d['p_spliced'])}</td><td>{f(d['accuracy'])}</td><td>{f(d['auroc'])}</td>"
                             f"<td>{f(d['start_right'])}</td><td>{f(d['end_right'])}</td><td>{f(d['lifted_right'])}</td>"
                             f"<td>{f(d['seen_right'])}</td></tr>")
    chart = {v: {n: [summ[v][n]["p_real"], summ[v][n]["p_spliced"]] for n in summ[v] if n not in ("n", "parsed", "all")}
             for v in variants}
    tpl = (ROOT / "scripts/qwen_value_report.html").read_text()
    doc = (tpl.replace("{{SUMMARY_ROWS}}", "\n".join(rows_html))
              .replace("{{CHART}}", json.dumps(chart))
              .replace("{{VARIANTS}}", "".join(f'<option value="{v}">{v}</option>' for v in variants))
              .replace("{{CARD_VARIANTS}}", "".join(f'<option value="{v}">{v}</option>' for v in variants
                                                    if card_variants is None or v in card_variants))
              .replace("{{STRIPS}}", json.dumps({ids[k]: v for k, v in strip_cache.items()}))
              .replace("{{CARDS}}", "\n".join(c["html"] for c in cards)))
    out.write_text(doc)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--mean-of", nargs="*", default=None, help="file stems to average per question")
    ap.add_argument("--cards", nargs="*", default=None, help="runs that get per-question cards (default all)")
    ap.add_argument("--out", default=None, help="html path (default <dir>/qwen_value.html)")
    a = ap.parse_args()
    paths = a.files
    rows = truth(load_rows(paths, a.mean_of))
    summ = score(rows)
    out = Path(paths[0]).parent
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({v: {k: summ[v][k] for k in summ[v] if k in ("all",)} for v in summ}, indent=1))
    html_out = Path(a.out) if a.out else out / "qwen_value.html"
    page(rows, summ, html_out, a.cards)
    print(html_out)


if __name__ == "__main__":
    main()

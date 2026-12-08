"""Shell-game fit3 and inference evals (docs/SHELLGAME_DATA.md sections 6 and 7): episode lists, the empty start
lift, elimination labels, the inferred / seen split, exact find over 2 branches, Brier vs the ideal belief, and a
"real future" model through the full inference evaluator."""
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
import zarr
from tensordict import TensorDict

from info_gathering.shellgame import (CASES, PHASES, SLOT_PAIRS, build_episode, build_infer_a_episode,
                                      build_infer_episode, decode_v2_index, fit3_episodes, infer_a_episodes,
                                      infer_b_episodes, one_hot, track_ball)
from info_gathering.shellgame_score import (BRIER_REFERENCE, ShellgameInfer, brier_vs_ideal, detect_slots,
                                            ideal_belief, reference_beliefs, score_infer_a, score_infer_b,
                                            slot_lift_frames, slot_regions, summarize_fit3, summarize_infer_a,
                                            summarize_infer_b)

ROOT = Path(__file__).resolve().parents[1]
UP, SHOWN, DOWN = 4, 4, 4
L = UP + SHOWN + DOWN


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(ROOT / "configs/shellgame/infer.yaml"))


# ---------------------------------------------------------------- episode lists

def test_fit3_episodes():
    eps = fit3_episodes(3)
    assert len(eps) == 162 and len(set(eps)) == 162
    pairs = Counter((b, q) for b, _, q in eps)
    assert len(pairs) == 81 and set(pairs.values()) == {2}
    assert set(pairs) == {decode_v2_index(3, i) for i in range(81)}
    for b, s, q in eps:
        assert s in ((1, 1, 1), one_hot(b)) and len(q) == 3
    assert Counter(s == (1, 1, 1) for _, s, _ in eps) == {True: 81, False: 81}


def test_infer_counts_unique_complete():
    a, b = infer_a_episodes(3), infer_b_episodes(3)
    assert Counter(len(q) for _, _, q in a) == {0: 6, 1: 18, 2: 54, 3: 162}
    assert Counter(len(q) for _, _, q, _ in b) == {0: 12, 1: 36, 2: 108, 3: 324}
    assert len(set(a)) == 240 and len(set(b)) == 480
    full = {(ball, el, q) for n in range(4) for q in itertools.product(SLOT_PAIRS, repeat=n)
            for ball in range(3) for el in range(3) if el != ball}
    assert set(a) == full
    for i, spec in enumerate(b):                            # B episodes 2a, 2a + 1 extend A episode a
        assert spec[:3] == a[i // 2]
        assert spec[3] != track_ball(spec[1], spec[2])     # never the eliminated cup


def test_empty_start_lift_and_split(cfg):
    split = Counter()
    for ball, el, q, end in infer_b_episodes(2):
        v = build_infer_episode(cfg, ball, el, q, end)
        assert v["start_action"] == one_hot(el) and el != ball and v["start_shown"] == 0
        ph, slot = v["context"]["phase"], v["context"]["ball_slot"]
        # the ball sits under a cup that is not lifted during the start lift
        assert (slot[ph == PHASES["start_lift"]] != el).all()
        split[(len(q), v["case"])] += 1
    assert split == {(n, c): 6 * 3 ** n for n in range(3) for c in (0, 1)}       # half of 12 * 3^n per case


def test_elimination_labels_hand_worked(cfg):
    # ball under 0, empty start lift of cup 1; swaps 0<->1, 1<->2: ball 0 -> 1 -> 2, eliminated cup 1 -> 0 -> 0
    swaps = ((0, 1), (1, 2))
    a = build_infer_a_episode(cfg, 0, 1, swaps)
    assert (a["elim_slot"], a["final_slot"], a["context_len"]) == (0, 2, 26)
    assert [b["ball_here"] for b in a["branches"]] == [0, 0, 1]
    inferred = build_infer_episode(cfg, 0, 1, swaps, 1)       # lift cup 1: empty -> the ball is under 2
    assert (inferred["case"], inferred["end_ball"], inferred["elim_slot"]) == (CASES["inferred"], 0, 0)
    assert [(b["slot"], b["ball_here"]) for b in inferred["branches"]] == [(0, 0), (2, 1)]
    seen = build_infer_episode(cfg, 0, 1, swaps, 2)           # lift cup 2: shows the ball -> no cup left has it
    assert (seen["case"], seen["end_ball"]) == (CASES["seen"], 1)
    assert [(b["slot"], b["ball_here"]) for b in seen["branches"]] == [(0, 0), (1, 0)]
    with pytest.raises(ValueError):
        build_infer_episode(cfg, 0, 1, swaps, 0)              # the eliminated cup is never the real end lift
    with pytest.raises(ValueError):
        build_infer_episode(cfg, 0, 0, swaps, 1)              # the start lift never shows the ball


@pytest.mark.parametrize("spec", [(0, 2, (), 0), (1, 0, ((0, 2),), 0), (2, 1, ((0, 1), (1, 2), (0, 2)), 1)])
def test_infer_branch_is_a_training_second_end_lift(cfg, spec):
    v = build_infer_episode(cfg, *spec)
    n, c = len(spec[2]), v["context_len"]
    assert c == 26 + 6 * n and v["a_context_len"] == 14 + 6 * n
    ctx = v["context"]
    assert ctx["phase"][-1] == PHASES["end_lower"]
    want = np.zeros((L, 3), np.uint8)
    want[:UP + SHOWN, spec[3]] = 1
    assert (ctx["action"][14 + 6 * n:] == want).all()                    # the real end lift
    for b in v["branches"]:
        ep = build_episode(cfg, spec[0], one_hot(spec[1]), spec[2], (spec[3], b["slot"]))
        assert ep["lifts"][1]["onset_frame"] == c
        assert (ep["action"][:c] == ctx["action"]).all() and (ep["action"][c:c + L] == b["action"]).all()
        assert b["ball_here"] == ep["lifts"][1]["ball_here"]
    a = build_infer_a_episode(cfg, *spec[:3])                             # A's context is B's prefix
    assert all((a["context"][k] == ctx[k][:a["context_len"]]).all() for k in a["context"])


# ---------------------------------------------------------------- metrics

def test_exact_find_two_branches():
    # rows: inferred (ball at branch 1), inferred, seen, seen
    label = np.array([[0, 1], [0, 1], [0, 0], [0, 0]], bool)
    right = label.copy()
    assert score_infer_b(right, label)["exact_find"] == 1.0
    pred = np.array([[0, 1], [1, 1], [0, 0], [0, 1]], bool)              # ok, extra ball, ok, hallucinated
    r = score_infer_b(pred, label)
    assert r["exact_find"] == 0.5
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 2, 0, 4)
    assert r["f1"] == pytest.approx(4 / 6) and r["accuracy"] == pytest.approx(6 / 8)
    seen = score_infer_b(pred[2:], label[2:])
    assert np.isnan(seen["f1"]) and seen["exact_find"] == 0.5 and seen["false_yes_rate"] == 0.25
    assert score_infer_b(np.zeros((4, 2), bool), label)["exact_find"] == 0.5          # always no: seen right only


def test_brier_hand_worked():
    elim = np.array([0, 2])
    assert (ideal_belief(elim) == [[0, .5, .5], [.5, .5, 0]]).all()
    assert brier_vs_ideal(ideal_belief(elim), elim).tolist() == [0, 0]
    assert brier_vs_ideal(np.full((2, 3), 1 / 3), elim) == pytest.approx([1 / 18] * 2)
    assert brier_vs_ideal([[0.25, 0.75, 0.25]], [0])[0] == pytest.approx((0.25 ** 2 * 3) / 3)
    final = np.array([1, 0])
    refs = reference_beliefs(elim, final)
    for name, want in BRIER_REFERENCE.items():
        r = score_infer_a(refs[name], elim, final, n_boot=100)
        assert r["brier"] == pytest.approx(want) and r["brier_lo"] == pytest.approx(want)
    assert BRIER_REFERENCE["always the true slot"] == pytest.approx(0.5 ** 2 * 2 / 3)
    r = score_infer_a([[0.1, 0.8, 0.3], [0.6, 0.2, 0.0]], elim, final, n_boot=100)
    # roles: ep 0 elim 0, ball 1, other 2; ep 1 elim 2, ball 0, other 1
    assert (r["p_eliminated"], r["p_ball"], r["p_other"]) == pytest.approx((0.05, 0.7, 0.25))
    with pytest.raises(ValueError):
        score_infer_a([[0, 1, 0]], [1], [1])


def test_summarize_fit3_by_start():
    rows = []
    for e in range(4):
        final = e % 3
        for s in range(3):
            rows.append({"episode": e, "slot": s, "n_swaps": 3, "start_action": "111" if e < 2 else "010",
                         "label": s == final, "majority_ball": s == final if e != 3 else True,
                         "sample0_ball": True, "real_ball": s == final})
    recs = {(r["source"], r["start"]): r for r in summarize_fit3(rows, n_boot=50)}
    assert recs[("majority", "lift all")]["exact_find"] == 1.0 and recs[("majority", "single cup")]["exact_find"] == 0.5
    assert recs[("majority", "all starts")]["n_episodes"] == 4 and recs[("real", "all starts")]["f1"] == 1.0
    assert recs[("sample0", "all starts")]["exact_find"] == 0.0 and recs[("sample0", "all starts")]["f1"] == 0.5


# ---------------------------------------------------------------- the full inference evaluator on a synthetic store

def paint_ball(frames, slot):
    r0, r1, c0, c1 = slot_regions(frames.shape[-2])[slot]
    frames[..., UP:UP + SHOWN, (r0 + r1) // 2 - 4:(r0 + r1) // 2 + 4, (c0 + c1) // 2 - 4:(c0 + c1) // 2 + 4, :] = \
        (250, 230, 30)


def write_infer_store(path, cfg, res=64, seed=0):
    """Synthetic inference store with the real labels (build_infer_episode) for n <= 1: noise frames with no ball
    colour, a painted ball at each ball branch's shown frames, and the B episode id in pixel (0, 0) of every
    context frame (outside every slot region) for the oracle."""
    rng = np.random.default_rng(seed)
    b_specs, a_specs = infer_b_episodes(1), infer_a_episodes(1)
    vb = [build_infer_episode(cfg, *s) for s in b_specs]
    va = [build_infer_a_episode(cfg, *s) for s in a_specs]
    z = zarr.open_group(str(path), mode="w")
    rgbs = []
    for e, v in enumerate(vb):
        rgb = rng.integers(0, 256, (v["context_len"], res, res, 3), dtype=np.uint8)
        rgb[..., 2] = 255
        rgb[:, 0, 0, 0] = e
        rgbs.append(rgb)
    z.create_dataset("rgb", data=np.concatenate(rgbs), chunks=(64, res, res, 3))
    z.create_dataset("action", data=np.concatenate([v["context"]["action"] for v in vb]))
    z.create_dataset("episode_ends", data=np.cumsum([v["context_len"] for v in vb]).astype(np.int64))
    z.create_dataset("n_swaps", data=np.array([len(v["swap_pairs"]) for v in vb], np.uint8))
    for k in ("context_len", "a_context_len", "ball_start", "elim_start_slot", "elim_slot", "final_slot", "end_slot",
              "end_ball", "case"):
        z.create_dataset(k, data=np.array([v[k] for v in vb]))
    ga = z.create_group("a")
    ga.create_dataset("episode", data=2 * np.arange(len(va)))
    ga.create_dataset("n_swaps", data=np.array([len(v["swap_pairs"]) for v in va], np.uint8))
    for k in ("context_len", "ball_start", "elim_start_slot", "elim_slot", "final_slot"):
        ga.create_dataset(k, data=np.array([v[k] for v in va]))
    for g, vs, nb in ((z.create_group("branches"), vb, 2), (ga.create_group("branches"), va, 3)):
        br = rng.integers(0, 256, (len(vs), nb, L, res, res, 3), dtype=np.uint8)
        br[..., 2] = 255
        for e, v in enumerate(vs):
            for j, b in enumerate(v["branches"]):
                if b["ball_here"]:
                    paint_ball(br[e, j], b["slot"])
        g.create_dataset("rgb", data=br, chunks=(4, nb, L, res, res, 3))
        for k in ("action", "slot", "ball_here"):
            g.create_dataset(k, data=np.stack([np.stack([np.asarray(b[k]) for b in v["branches"]]) for v in vs]))
    z.attrs.update({"resolution": res, "fps": 20, "complete": True, "layout": "infer"})
    return path


class InferOracle:
    """Reads the episode off the context. mode 'real': returns the real branch frames (the real future).
    mode 'belief': the ideal belief, sampled: no ball under the eliminated cup, else a ball with probability 1/2."""

    device = torch.device("cpu")

    def __init__(self, ev, mode="real", seed=0):
        self.ev, self.mode = ev, mode
        self.gen = torch.Generator().manual_seed(seed)

    def observe(self, batch):
        ep = batch["image"][:, :, 0, 0, 0].float()[..., None]
        return TensorDict({"stoch": ep, "deter": ep}, batch_size=ep.shape[:2])

    def imagine(self, context, prev_action):
        assert (prev_action[:, 0] == 0).all()                                   # the context's last action: no-op
        src = context["stoch"][:, -1, 0].long()
        T = prev_action.shape[1]
        return TensorDict({"src": src[:, None].expand(-1, T), "slot": prev_action[:, 1].argmax(-1)[:, None].expand(-1, T)},
                          batch_size=prev_action.shape[:2])

    def render(self, latents):
        ev = self.ev
        src, slot = latents["src"][:, 0].numpy(), latents["slot"][:, 0].numpy()
        e = src if ev.variant == "B" else src // 2
        j = np.array([int(np.flatnonzero(ev.slot[ei] == s)[0]) for ei, s in zip(e, slot)])
        frames = ev.real[e, j].copy()
        if self.mode == "belief":
            frames[..., 0] = 0                                                  # wipe any real ball
            coin = torch.rand(len(e), generator=self.gen).numpy() < 0.5
            for i in range(len(e)):
                if slot[i] != ev.labels["elim_slot"][e[i]] and coin[i]:
                    paint_ball(frames[i], slot[i])
        return torch.from_numpy(frames).float() / 255.0


@pytest.fixture()
def infer_store(tmp_path, cfg):
    return write_infer_store(tmp_path / "infer.zarr", cfg)


def test_slot_lift_frames_and_detect_slots(infer_store, tmp_path):
    ev = ShellgameInfer(infer_store, "B", 64, tmp_path / "cache")
    assert slot_lift_frames(ev.branch_action, ev.slot) == (UP, SHOWN)
    px = detect_slots(torch.from_numpy(ev.real).float() / 255, torch.from_numpy(ev.slot), UP, SHOWN)
    assert ((px.numpy() >= 10) == ev.ball_here).all()
    bad = ev.branch_action.copy()
    bad[0, 0, UP + SHOWN, ev.slot[0, 0]] = 1
    with pytest.raises(ValueError):
        slot_lift_frames(bad, ev.slot)


def test_real_future_model(infer_store, tmp_path):
    ev_a = ShellgameInfer(infer_store, "A", 64, tmp_path / "cache")
    ev_b = ShellgameInfer(infer_store, "B", 64, tmp_path / "cache")
    assert (len(ev_a.episodes), len(ev_b.episodes), ev_a.nb, ev_b.nb) == (24, 48, 3, 2)
    rows_a, ex = ev_a.run(InferOracle(ev_a), K=4, batch_size=5, example_episodes=[0])
    rows_b, _ = ev_b.run(InferOracle(ev_b), K=4, batch_size=7)
    assert len(rows_a) == 72 and len(rows_b) == 96 and len(ex) == 1
    assert all(r["p_hat"] == float(r["label"]) == float(r["real_ball"]) and r["sample0_mse"] == 0
               and r["n_ball"] == 4 * r["label"] for r in rows_a + rows_b)
    assert [r["vote"] for r in summarize_infer_b(rows_b, n_boot=10)][0] == "majority of K"      # the headline first
    a = {(r["n_swaps"], r["source"]): r for r in summarize_infer_a(rows_a, n_boot=100)}
    m = a[("0-1", "model (imagined)")]
    # the deterministic part is perfect (the eliminated cup is empty); the rest is the true-slot reference, 1/6
    assert (m["p_eliminated"], m["p_ball"], m["p_other"]) == (0.0, 1.0, 0.0)
    assert m["brier"] == pytest.approx(1 / 6)
    assert a[("0-1", "ideal belief")]["brier"] == 0 and a[("0", "uniform 1/3")]["brier"] == pytest.approx(1 / 18)
    for r in summarize_infer_b(rows_b, n_boot=100):
        assert r["exact_find"] == r["exact_find_lo"] == r["accuracy"] == 1.0
        assert r["f1"] == 1.0 if r["case"] != "seen" else np.isnan(r["f1"])
        assert r["n_episodes"] == {"all": 1, "inferred": 0.5, "seen": 0.5}[r["case"]] * (12 if r["n_swaps"] == "0" else 36
                                                                                         if r["n_swaps"] == "1" else 48)


def test_ideal_belief_model(infer_store, tmp_path):
    ev = ShellgameInfer(infer_store, "A", 64, tmp_path / "cache")
    rows, _ = ev.run(InferOracle(ev, "belief"), K=64, batch_size=24)
    m = next(r for r in summarize_infer_a(rows, n_boot=100) if r["n_swaps"] == "0-1" and r["source"] == "model (imagined)")
    assert m["p_eliminated"] == 0.0                                          # never a ball under the eliminated cup
    assert abs(m["p_ball"] - 0.5) < 0.05 and abs(m["p_other"] - 0.5) < 0.05
    assert m["brier"] < 0.01                                                 # only sampling noise (~ 1/(4K) * 2/3)
    # the majority verdict is the tie rule applied to the K = 64 per-rollout counts
    assert all(r["majority_ball"] == (2 * r["n_ball"] >= 64) and r["p_hat"] == r["n_ball"] / 64 for r in rows)

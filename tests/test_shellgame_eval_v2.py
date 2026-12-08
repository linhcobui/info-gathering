"""Shell-game eval v2 (docs/SHELLGAME_DATA.md sections 3 and 5): episode list, branch construction, exact find,
bootstrap over episodes, and an oracle "real future" model scoring 1.0 through the full evaluator."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
import zarr
from tensordict import TensorDict

from info_gathering.shellgame import (PHASES, SLOT_PAIRS, build_episode, build_eval_v2_episode, context_length,
                                      decode_v2_index, eval_v2_episodes, track_ball, v2_pair_count)
from info_gathering.shellgame_score import (STANDARD_K, ShellgameEvalV2, bootstrap_index, branch_lift_frames,
                                            branch_prev_actions, episode_counts, episodes_per_batch, exact_find,
                                            f1_from_counts, majority_vote, score_episodes, slot_regions, summarize_v2)

ROOT = Path(__file__).resolve().parents[1]
UP, SHOWN, DOWN = 4, 4, 4
L = UP + SHOWN + DOWN


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(ROOT / "configs/shellgame/eval_v2.yaml"))


# ---------------------------------------------------------------- episode list

def test_v2_episode_counts_unique_and_complete():
    eps = eval_v2_episodes(1, 64, 30)
    assert len(eps) == 1831
    assert eps == eval_v2_episodes(1, 64, 30) and eps != eval_v2_episodes(2, 64, 30)
    by_n = Counter(len(q) for _, _, q in eps)
    assert by_n == {0: 3, 1: 9, 2: 27, **{n: 64 for n in range(3, 31)}}
    assert [len(q) for _, _, q in eps] == sorted(len(q) for _, _, q in eps)
    for n in range(31):
        pairs = [(b, q) for b, _, q in eps if len(q) == n]
        assert len(set(pairs)) == len(pairs)
        if n <= 2:
            assert set(pairs) == {decode_v2_index(n, i) for i in range(v2_pair_count(n))}
    for b, s, q in eps:
        assert s == (1, 1, 1) or s == tuple(int(k == b) for k in range(3))
        assert all(p in SLOT_PAIRS for p in q)
    starts = Counter(s == (1, 1, 1) for _, s, _ in eps)
    assert 800 < starts[True] < 1031                   # a fair coin per episode


def test_v2_index_decoding_is_a_bijection():
    for n in (0, 1, 2, 3):
        decoded = [decode_v2_index(n, i) for i in range(v2_pair_count(n))]
        assert len(set(decoded)) == 3 * 3 ** n
        assert {b for b, _ in decoded} == {0, 1, 2}


# ---------------------------------------------------------------- branch construction

@pytest.mark.parametrize("spec", [(0, (1, 1, 1), ()), (2, (0, 0, 1), ((0, 2),)),
                                  (1, (0, 1, 0), ((0, 1), (1, 2), (0, 2), (0, 1)))])
def test_branch_construction(cfg, spec):
    ball, start, swaps = spec
    v = build_eval_v2_episode(cfg, ball, start, swaps)
    n = len(swaps)
    c = v["context_len"]
    assert c == context_length(cfg, n) == 14 + 6 * n
    assert v["final_slot"] == track_ball(ball, swaps)
    ctx = v["context"]
    assert ctx["action"].shape == (c, 3)
    assert ctx["phase"][-1] == (PHASES["swap"] if n else PHASES["start_lower"])
    assert len(v["branches"]) == 3
    for s, b in enumerate(v["branches"]):
        assert b["slot"] == s
        assert b["action"].shape == (L, 3) and len(b["cup_xyz"]) == L
        want = np.zeros((L, 3), np.uint8)
        want[:UP + SHOWN, s] = 1
        assert (b["action"] == want).all()
        assert b["ball_here"] == int(s == v["final_slot"])
        # the branch is exactly a training episode's first end lift, right after the same context
        ep = build_episode(cfg, ball, start, swaps, (s,))
        assert ep["lifts"][0]["onset_frame"] == c
        assert (ep["action"][:c] == ctx["action"]).all() and (ep["action"][c:c + L] == b["action"]).all()
        assert (ep["phase"][c:c + L] == b["phase"]).all()
    assert sum(b["ball_here"] for b in v["branches"]) == 1


def test_branch_prev_actions_and_lift_frames():
    action = np.zeros((2, 3, L, 3), np.float32)
    for s in range(3):
        action[:, s, :UP + SHOWN, s] = 1
    assert branch_lift_frames(action) == (UP, SHOWN)
    prev = branch_prev_actions(torch.zeros(2, 3, 3), torch.from_numpy(action))
    assert prev.shape == (2, 3, L, 3)
    assert (prev[:, :, 0] == 0).all()                                 # leads into the first frame: the context's no-op
    for s in range(3):
        assert (prev[:, s, 1:UP + SHOWN + 1, s] == 1).all() and (prev[:, s, UP + SHOWN + 1:] == 0).all()
    bad = action.copy()
    bad[0, 1, UP + SHOWN] = (0, 1, 0)                                    # held one frame too long
    with pytest.raises(ValueError):
        branch_lift_frames(bad)


# ---------------------------------------------------------------- metrics

LABEL = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], bool)


def test_exact_find_hand_worked():
    perfect = LABEL.copy()
    extra = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], bool)        # ep 0: hallucinated a second ball
    missing = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]], bool)      # ep 0: no ball anywhere
    wrong = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1]], bool)        # ep 0: one ball, wrong cup
    assert exact_find(perfect, LABEL).tolist() == [True, True, True]
    assert exact_find(extra, LABEL).tolist() == [False, True, True]
    assert exact_find(missing, LABEL).tolist() == [False, True, True]
    assert exact_find(wrong, LABEL).tolist() == [False, True, True]
    assert exact_find(np.ones((3, 3), bool), LABEL).tolist() == [False] * 3     # always yes
    assert exact_find(np.zeros((3, 3), bool), LABEL).tolist() == [False] * 3    # always no
    with pytest.raises(ValueError):
        exact_find(perfect, np.ones((3, 3), bool))
    # F1 of the same cases: extra -> tp 3, fp 1, fn 0 -> 6/7; missing -> tp 2, fn 1 -> 4/5; wrong -> 4/6
    for pred, f1 in ((perfect, 1.0), (extra, 6 / 7), (missing, 4 / 5), (wrong, 4 / 6)):
        tp, fp, fn, _ = (x.sum() for x in episode_counts(pred, LABEL))
        assert f1_from_counts(tp, fp, fn) == pytest.approx(f1)
    assert score_episodes(np.ones((3, 3), bool), LABEL)["f1"] == 0.5         # always-yes reference
    assert score_episodes(np.zeros((3, 3), bool), LABEL)["accuracy"] == pytest.approx(2 / 3)


def test_bootstrap_resamples_whole_episodes():
    rng = np.random.default_rng(0)
    E = 40
    label = np.eye(3, dtype=bool)[rng.integers(0, 3, E)]
    # always yes: every episode has tp 1, fp 2, fn 0, so any resample of whole episodes gives F1 exactly 0.5.
    # Resampling single questions would mix yes and no labels and spread the interval.
    r = score_episodes(np.ones((E, 3), bool), label)
    assert r["f1"] == r["f1_lo"] == r["f1_hi"] == 0.5
    assert r["exact_find"] == r["exact_find_lo"] == r["exact_find_hi"] == 0.0
    perfect = score_episodes(label.copy(), label)
    assert perfect["f1_lo"] == perfect["exact_find_lo"] == 1.0
    # a mixed model: the bootstrap F1 equals F1 recomputed from the questions of the resampled episodes
    pred = rng.random((E, 3)) < 0.4
    idx = bootstrap_index(E, 50, seed=3)
    tp, fp, fn, _ = episode_counts(pred, label)
    fast = f1_from_counts(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1))
    for b in range(50):
        p, y = pred[idx[b]].ravel(), label[idx[b]].ravel()                  # 3 questions per resampled episode
        slow = 2 * (p & y).sum() / (2 * (p & y).sum() + (p & ~y).sum() + (~p & y).sum())
        assert fast[b] == pytest.approx(slow)
    r = score_episodes(pred, label, n_boot=2000, seed=0)
    assert r["f1_lo"] <= r["f1"] <= r["f1_hi"] and r["f1_lo"] < r["f1_hi"]
    assert score_episodes(pred, label, 2000, 0) == r                                 # seeded


# ---------------------------------------------------------------- the full evaluator on a synthetic store

def write_v2_store(path, specs, res=64, seed=0):
    """Synthetic eval-v2 store: noise frames with no ball colour, a painted ball at the ball branch's shown frames,
    and the episode id in pixel (0, 0) of every context frame (outside every slot region) for the oracle."""
    rng = np.random.default_rng(seed)
    z = zarr.open_group(str(path), mode="w")
    E = len(specs)
    rgbs, actions, n_sw, ctx_lens, finals = [], [], [], [], []
    br_rgb = rng.integers(0, 256, (E, 3, L, res, res, 3), dtype=np.uint8)
    br_rgb[..., 2] = 255
    br_action = np.zeros((E, 3, L, 3), np.uint8)
    here = np.zeros((E, 3), np.uint8)
    for e, (n, final) in enumerate(specs):
        c = 14 + 6 * n
        rgb = rng.integers(0, 256, (c, res, res, 3), dtype=np.uint8)
        rgb[..., 2] = 255
        rgb[:, 0, 0, 0] = e
        action = np.zeros((c, 3), np.uint8)
        action[2:10] = 1
        rgbs.append(rgb), actions.append(action), n_sw.append(n), ctx_lens.append(c), finals.append(final)
        for s in range(3):
            br_action[e, s, :UP + SHOWN, s] = 1
        here[e, final] = 1
        r0, r1, c0, c1 = slot_regions(res)[final]
        cy, cx = (r0 + r1) // 2, (c0 + c1) // 2
        br_rgb[e, final, UP:UP + SHOWN, cy - 4:cy + 4, cx - 4:cx + 4] = (250, 230, 30)
    total = sum(ctx_lens)
    z.create_dataset("rgb", data=np.concatenate(rgbs), chunks=(64, res, res, 3))
    z.create_dataset("action", data=np.concatenate(actions))
    z.create_dataset("phase", data=np.zeros(total, np.uint8))
    z.create_dataset("ball_slot", data=np.zeros(total, np.uint8))
    z.create_dataset("episode_ends", data=np.cumsum(ctx_lens).astype(np.int64))
    z.create_dataset("context_len", data=np.array(ctx_lens, np.int32))
    z.create_dataset("n_swaps", data=np.array(n_sw, np.uint8))
    z.create_dataset("final_slot", data=np.array(finals, np.uint8))
    z.create_dataset("ball_start", data=np.zeros(E, np.uint8))
    z.create_dataset("start_action", data=np.ones((E, 3), np.uint8))
    g = z.create_group("branches")
    g.create_dataset("rgb", data=br_rgb, chunks=(4, 3, L, res, res, 3))
    g.create_dataset("action", data=br_action)
    g.create_dataset("ball_here", data=here)
    z.attrs.update({"resolution": res, "fps": 20, "complete": True, "layout": "eval_v2"})
    return path


class OracleModel:
    """A "real future" model: reads the episode off the context and returns that branch's real frames."""

    device = torch.device("cpu")

    def __init__(self, real, mode="oracle"):
        self.real, self.mode = real, mode

    def observe(self, batch):
        ep = batch["image"][:, :, 0, 0, 0].float()[..., None]                  # (B, T, 1)
        return TensorDict({"stoch": ep, "deter": ep}, batch_size=ep.shape[:2])

    def imagine(self, context, prev_action):
        assert (prev_action[:, 0] == 0).all()                                   # the context's last action
        ep = context["stoch"][:, -1, 0].long()
        slot = prev_action[:, 1].argmax(-1)
        assert (prev_action[torch.arange(len(slot)), 1:UP + SHOWN + 1, slot] == 1).all()
        T = prev_action.shape[1]
        return TensorDict({"ep": ep[:, None].expand(-1, T), "slot": slot[:, None].expand(-1, T)},
                          batch_size=prev_action.shape[:2])

    def render(self, latents):
        ep, slot = latents["ep"][:, 0].numpy(), latents["slot"][:, 0].numpy()
        frames = self.real[ep, slot].copy()
        if self.mode == "ball_everywhere":                       # paint the ball under every lifted cup
            for i, s in enumerate(slot):
                r0, r1, c0, c1 = slot_regions(frames.shape[-2])[s]
                frames[i, UP:UP + SHOWN, (r0 + r1) // 2 - 4:(r0 + r1) // 2 + 4, (c0 + c1) // 2 - 4:(c0 + c1) // 2 + 4] \
                    = (250, 230, 30)
        return torch.from_numpy(frames).float() / 255.0


@pytest.fixture()
def v2_store(tmp_path):
    specs = [(n, (n + e) % 3) for n in (0, 1, 2, 5) for e in range(4)]
    return write_v2_store(tmp_path / "v2.zarr", specs)


def test_real_future_model_scores_one(v2_store, tmp_path):
    ev = ShellgameEvalV2(v2_store, 64, tmp_path / "cache")
    assert (ev.up, ev.shown) == (UP, SHOWN)
    rows, examples = ev.run(OracleModel(ev.real), K=3, batch_size=3, example_episodes=[0, 5])
    assert len(rows) == 3 * 16 and len(examples) == 2
    assert all(r["majority_ball"] == r["sample0_ball"] == r["label"] == r["real_ball"] for r in rows)
    assert all(r["p_hat"] == float(r["label"]) and r["K"] == 3 and r["sample0_mse"] == 0 for r in rows)
    assert examples[0]["imagined"].shape == (3, L, 64, 64, 3) and list(examples[0]["p_hat"]) in ([1, 0, 0], [0, 1, 0],
                                                                                                 [0, 0, 1])
    per_n, buckets = summarize_v2(rows, n_boot=200)
    assert {r["source"] for r in buckets} == {"majority", "sample0", "real"}
    for r in per_n + buckets:
        assert r["f1"] == r["exact_find"] == r["accuracy"] == r["f1_lo"] == 1.0
    assert {r["bucket"] for r in buckets} == {"0-3", "4-10", "4-30", "0-5"}


def test_ball_everywhere_model_scores_the_references(v2_store, tmp_path):
    ev = ShellgameEvalV2(v2_store, 64, tmp_path / "cache")
    rows, _ = ev.run(OracleModel(ev.real, "ball_everywhere"), K=1, batch_size=16)
    _, buckets = summarize_v2(rows, n_boot=200, sources=("majority",))
    every = next(r for r in buckets if r["bucket"] == "0-5")
    assert every["f1"] == 0.5 and every["exact_find"] == 0.0 and every["accuracy"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- the standard: majority of K rollouts

def test_majority_vote_tie_rule():
    K = STANDARD_K
    assert K == 16
    for count, want in ((0, False), (7, False), (8, True), (9, True), (16, True)):
        ball = np.zeros(K, bool)
        ball[:count] = True
        assert majority_vote(ball) == want                                    # 8 of 16 (a tie) counts as ball
        assert majority_vote(np.random.default_rng(count).permutation(ball)) == want   # order does not matter
    assert majority_vote([[True], [False]]).tolist() == [True, False]          # K = 1: rollout 0's verdict
    assert majority_vote([True, False, False]) == False and majority_vote([True, True, False]) == True  # odd K
    batch = np.random.default_rng(0).random((5, 3, K)) < 0.5                  # (episodes, branches, K)
    assert (majority_vote(batch) == (batch.mean(-1) >= 0.5)).all()
    assert (episodes_per_batch(64, 1), episodes_per_batch(64, 16), episodes_per_batch(2, 16)) == (64, 16, 1)


class CountingOracle(OracleModel):
    """Rollout k (of K, per question) shows a ball under the ball's cup iff k < K // 2 (p_hat = 1/2, a tie) and
    under every other cup iff k < K // 2 - 1 (p_hat < 1/2). So rollout 0 shows a ball under every cup."""

    def __init__(self, real, K):
        super().__init__(real)
        self.K = K
        self.final = None

    def imagine(self, context, prev_action):
        td = super().imagine(context, prev_action)
        td["idx"] = torch.arange(len(td))[:, None].expand(-1, prev_action.shape[1])
        return td

    def render(self, latents):
        ep, slot, idx = (latents[k][:, 0].numpy() for k in ("ep", "slot", "idx"))
        frames = self.real[ep, slot].copy()
        frames[..., 0] = 0                                                       # wipe the real ball
        for i, (e, s, k) in enumerate(zip(ep, slot, idx % self.K)):
            if k < self.K // 2 - (0 if s == self.final[e] else 1):
                r0, r1, c0, c1 = slot_regions(frames.shape[-2])[s]
                frames[i, UP:UP + SHOWN, (r0 + r1) // 2 - 4:(r0 + r1) // 2 + 4,
                       (c0 + c1) // 2 - 4:(c0 + c1) // 2 + 4] = (250, 230, 30)
        return torch.from_numpy(frames).float() / 255.0


@pytest.mark.parametrize("K", [4, 16])
def test_majority_of_K_through_the_evaluator(v2_store, tmp_path, K):
    ev = ShellgameEvalV2(v2_store, 64, tmp_path / "cache")
    model = CountingOracle(ev.real, K)
    model.final = ev.final_slot
    rows, _ = ev.run(model, K=K, batch_size=5)                 # 5 x 3 x K rollouts: crosses render chunks at K = 16
    for r in rows:
        assert r["K"] == K and r["sample0_ball"]                                 # rollout 0: a ball everywhere
        assert r["n_ball"] == (K // 2 if r["label"] else K // 2 - 1)
        assert r["p_hat"] == r["n_ball"] / K and r["majority_ball"] == r["label"]
    _, buckets = summarize_v2(rows, n_boot=100)
    b = {r["source"]: r for r in buckets if r["bucket"] == "0-5"}
    assert b["majority"]["exact_find"] == b["majority"]["f1"] == 1.0              # the tie at the ball's cup -> yes
    assert b["sample0"]["exact_find"] == 0.0 and b["sample0"]["f1"] == 0.5        # = always yes

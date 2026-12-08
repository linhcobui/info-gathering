"""RMBench press_button: verify the released demos by replaying them under the EVAL rules.

    cd submodules/rmbench && CUDA_VISIBLE_DEVICES=1 pixi run -e rmbench python ../../scripts/rmbench_check_press.py \
        --dir data/demo_clean/press_button/aloha_agilex --out ../../data/rmbench/check_press_demo_clean.json

Task: two number cards (left n1 in 1-9, right n2 in 1..10-n1). Press the left button n1 times, the middle button n2
times, then the right (confirm) button once. Success = exactly n1 and n2 registered presses and the confirm pressed.

For every episode_XXXXXXX.hdf5 (seed from seed.txt, same order): rebuild the scene with that seed in eval mode, feed
the recorded 14-d joint actions one by one through take_action (what a policy does at test time; check_success runs
every physics substep and is what counts presses), and keep replaying after success so the whole demo is played.
Recorded per episode: n1, n2, the step of first success, the press counts at first success and at the end, the steps
at which each count went up, the largest joint gap between the replayed and recorded trajectory, and the head-camera
frame at t = 0 (npz next to the json, to check the digits are readable).

An episode is GOOD when: no fail_flag, success reached, and at the end of the demo the counts still equal (n1, n2)
(no extra presses after the confirm).
"""
import argparse, os, sys, json, glob, importlib
import numpy as np, yaml, h5py

ROOT = os.getcwd(); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from envs import CONFIGS_PATH  # noqa: E402
from collect_data import get_embodiment_config  # noqa: E402

TASK = 'press_button'


def env_args(save_path):
    args = yaml.safe_load(open(os.path.join(CONFIGS_PATH, 'demo_clean.yml')))
    emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, '_embodiment_config.yml')))
    f = emb['aloha-agilex']['file_path']
    args.update(task_name=TASK, left_robot_file=f, right_robot_file=f, dual_arm_embodied=True,
                left_embodiment_config=get_embodiment_config(f), right_embodiment_config=get_embodiment_config(f),
                embodiment_name='aloha-agilex', task_config='demo_clean', collect_data=False, render_freq=0,
                save_path=save_path, eval_mode=True)
    return args


def load_actions(path):
    with h5py.File(path) as h:
        a = h['action']
        act = np.concatenate([a['left_arm_joint_states'][:], a['left_ee_joint_states'][:],
                              a['right_arm_joint_states'][:], a['right_ee_joint_states'][:]], 1)
        s = h['state']
        st = np.concatenate([s['left_arm_joint_states'][:], s['left_ee_joint_states'][:],
                             s['right_arm_joint_states'][:], s['right_ee_joint_states'][:]], 1)
    return act.astype(np.float64), st.astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--last', type=int, default=10 ** 9)
    a = p.parse_args()
    Task = getattr(importlib.import_module(f'envs.{TASK}'), TASK)
    seeds = [int(s) for s in open(os.path.join(a.dir, 'seed.txt')).read().split()]
    files = sorted(glob.glob(os.path.join(a.dir, 'data', 'episode_*.hdf5')))
    args = env_args('/tmp/rmbench_check_tmp')
    res, frames = [], {}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
    done = {r['ep'] for r in res}
    for ep, path in enumerate(files):
        if ep in done or not (a.first <= ep <= a.last):
            continue
        seed = seeds[ep]
        act, st = load_actions(path)
        env = Task(); env.setup_demo(now_ep_num=ep, seed=seed, is_test=True, **args)
        env.step_lim = 10 ** 6
        frames[f'ep{ep}'] = env.get_obs()['observation']['head_camera']['rgb']
        n1, n2 = int(env.card_id_1), int(env.card_id_2)
        first_succ, at_succ, gap = None, None, 0.0
        ups = {'left': [], 'middle': [], 'confirm': []}
        prev = (0, 0, 0)
        for t, u in enumerate(act):
            env.take_action(u)                          # no per-step get_obs: cameras not needed
            if env.eval_success and first_succ is None:
                first_succ = t
                at_succ = [env.press_cnt_1, env.press_cnt_2, env.press_cnt_check_button]
            env.eval_success = False                    # keep replaying the whole demo
            cur = (env.press_cnt_1, env.press_cnt_2, env.press_cnt_check_button)
            for k, name in enumerate(ups):
                if cur[k] > prev[k]:
                    ups[name].append(t)
            prev = cur
            q = np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
            if t + 1 < len(st):
                gap = max(gap, float(np.abs(q - st[t + 1]).max()))
        end = [int(x) for x in prev]
        good = (not getattr(env, "fail_flag", False)) and first_succ is not None and end[0] == n1 and end[1] == n2
        r = dict(ep=ep, seed=seed, file=os.path.basename(path), T=len(act), n1=n1, n2=n2,
                 good=bool(good), fail_flag=bool(getattr(env, "fail_flag", False)), first_success=first_succ,
                 counts_at_success=at_succ, counts_end=end, press_steps=ups, max_joint_gap=round(gap, 4))
        res.append(r)
        print('\n' + json.dumps(r), flush=True)
        env.close_env()
        json.dump(res, open(a.out, 'w'), indent=1)
        np.savez_compressed(a.out.replace('.json', f'_frames_{a.first}.npz'), **frames)
    bad = [r['ep'] for r in res if not r['good']]
    print(f'{len(res) - len(bad)}/{len(res)} good; bad eps {bad}')


if __name__ == '__main__':
    main()

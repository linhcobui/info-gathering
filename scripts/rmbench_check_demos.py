"""RMBench observe_and_pickup: verify recorded demos by replaying them under the EVAL rules.

    cd submodules/rmbench && CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/rmbench_check_demos.py \
        --dir data/demo_clean/observe_and_pickup/aloha_agilex --out ../../data/rmbench/check_demo_clean.json

For every episode_XXXXXXX.hdf5 (seed from seed.txt, same order): rebuild the scene with that seed in eval mode (wall
after 20 substeps, arm-moved-before-wall -> fail), feed the recorded 14-d joint actions one by one through
take_action (what a policy does at test time), and keep going after success so the whole demo is replayed. Recorded per
episode: eval_success (first time target z > 0.8), fail_flag, final z of every table object, which objects ended above
0.8 m, how far each non-target object was pushed, the largest joint gap between the replayed and the recorded
trajectory, and the last head-camera frame (npz next to the json, for a visual audit).

An episode is GOOD when: no fail_flag, eval success reached, the target is still above 0.8 m at the end of the demo,
no other object is above 0.8 m, and no other object was pushed more than 5 cm.
"""
import argparse, os, sys, json, glob, importlib
import numpy as np, yaml, h5py

ROOT = os.getcwd(); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from envs import CONFIGS_PATH  # noqa: E402
from collect_data import get_embodiment_config  # noqa: E402

PUSH_TOL = 0.05


def env_args(save_path):
    args = yaml.safe_load(open(os.path.join(CONFIGS_PATH, 'demo_clean.yml')))
    emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, '_embodiment_config.yml')))
    f = emb['aloha-agilex']['file_path']
    args.update(task_name='observe_and_pickup', left_robot_file=f, right_robot_file=f, dual_arm_embodied=True,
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
    Task = getattr(importlib.import_module('envs.observe_and_pickup'), 'observe_and_pickup')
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
        p0 = [o.get_pose().p.copy() for o in env.object]
        tgt = int(env.target_object_idx)
        first_succ, gap = None, 0.0
        for t, u in enumerate(act):
            env.take_action(u)                          # no per-step get_obs: cameras not needed
            if env.eval_success and first_succ is None:
                first_succ = t
            env.eval_success = False                    # keep replaying the whole demo
            q = np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
            if t + 1 < len(st):
                gap = max(gap, float(np.abs(q - st[t + 1]).max()))
        p1 = [o.get_pose().p.copy() for o in env.object]
        z = [float(x[2]) for x in p1]
        push = [float(np.linalg.norm((x1 - x0)[:2])) for x0, x1 in zip(p0, p1)]
        lifted = [i for i, v in enumerate(z) if v > 0.8]
        others_pushed = [i for i in range(len(push)) if i != tgt and push[i] > PUSH_TOL]
        good = (not env.fail_flag) and first_succ is not None and z[tgt] > 0.8 and lifted == [tgt] \
            and not others_pushed
        frames[f'ep{ep}'] = env.get_obs()['observation']['head_camera']['rgb']
        r = dict(ep=ep, seed=seed, file=os.path.basename(path), T=len(act), target_idx=tgt,
                 names=env.object_modelnames, ids=[int(i) for i in env.object_ids],
                 xy=[[round(float(v), 3) for v in x[:2]] for x in p0],
                 good=bool(good), fail_flag=bool(env.fail_flag), first_success=first_succ,
                 z_final=[round(v, 3) for v in z], lifted=lifted, push=[round(v, 3) for v in push],
                 others_pushed=others_pushed, max_joint_gap=round(gap, 4))
        res.append(r)
        print('\n' + json.dumps(r), flush=True)
        env.close_env()
        json.dump(res, open(a.out, 'w'), indent=1)
        np.savez_compressed(a.out.replace('.json', f'_frames_{a.first}.npz'), **frames)
    bad = [r['ep'] for r in res if not r['good']]
    print(f'{len(res) - len(bad)}/{len(res)} good; bad eps {bad}')


if __name__ == '__main__':
    main()

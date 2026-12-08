"""RMBench observe_and_pickup: replay the 50 demo seeds in the sim -> probe labels (target class/mesh/slot/xy), and print when the wall appears at eval time (docs/RMBENCH_OBSERVE_METHOD.md).

    cd submodules/rmbench && CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/rmbench_labels.py
"""
import os, sys, json, yaml, numpy as np
ROOT = os.getcwd(); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from envs import CONFIGS_PATH
import importlib
from collect_data import get_embodiment_config
args = yaml.safe_load(open(os.path.join(CONFIGS_PATH, 'demo_clean.yml')))
emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, '_embodiment_config.yml')))
f = emb['aloha-agilex']['file_path']
args.update(task_name='observe_and_pickup', left_robot_file=f, right_robot_file=f, dual_arm_embodied=True,
            left_embodiment_config=get_embodiment_config(f), right_embodiment_config=get_embodiment_config(f),
            embodiment_name='aloha-agilex', task_config='demo_clean', collect_data=False, render_freq=0,
            save_path='/tmp/rmbench_labels_tmp', eval_mode=True)
def main():
    Task = getattr(importlib.import_module('envs.observe_and_pickup'), 'observe_and_pickup')
    seeds = [int(s) for s in open('data/demo_clean/observe_and_pickup/aloha_agilex/seed.txt').read().split()]
    labels = []
    for ep, seed in enumerate(seeds):
        env = Task(); env.setup_demo(now_ep_num=ep, seed=seed, is_test=True, **args)
        labels.append(dict(ep=ep, seed=seed, target_idx=int(env.target_object_idx),
            names=env.object_modelnames, ids=[int(i) for i in env.object_ids],
            xy=[[round(float(v), 3) for v in o.get_pose().p[:2]] for o in env.object]))
        if ep == 0:
            env.step_lim = 250
            q = np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
            for k in range(6):
                env.get_obs(); n0 = env.get_obs_cnt
                env.take_action(q)
                print(f'action {k+1}: check_success calls so far {env.get_obs_cnt} (+{env.get_obs_cnt-n0}), wall={hasattr(env, "wall")}', flush=True)
        env.close_env()
    json.dump(labels, open(os.path.join(ROOT, '../../data/rmbench/observe_and_pickup_labels.json'), 'w'))
    from collections import Counter
    print('target class counts', Counter(l['names'][l['target_idx']] for l in labels))
    print('n table objects', Counter(len(l['names']) for l in labels))
    print('eps with a same-class distractor', sum(sum(n == l['names'][l['target_idx']] for n in l['names']) > 1 for l in labels))
    print('target side left', sum(l['xy'][l['target_idx']][0] < 0 for l in labels))

if __name__ == '__main__':
    main()

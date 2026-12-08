"""Collect more RMBench expert demos with seeds that start at --seed-start (the stock collector always starts at 0,
which would regenerate the 50 released demos; eval uses seeds >= 100000).

    cd submodules/rmbench && CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore::UserWarning pixi run -e rmbench \
        python ../../scripts/rmbench_collect.py --task observe_and_pickup --n 60 --seed-start 1000 --save ./data/op_s1000

Same planner, success check, joint-limit check and HDF5 writer as scripts/collect_data.py (demo_clean config); only the
first seed and the episode count change. Output: <save>/_tmp_collect_<seed-start>/<task>/aloha_agilex/{seed.txt,data/...}.
Verify with scripts/rmbench_check_demos.py afterwards (the collector's own check is the weak demo-mode one).
"""
import argparse, inspect, os, sys, textwrap, yaml

ROOT = os.getcwd(); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', default='observe_and_pickup')
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--seed-start', type=int, required=True)
    p.add_argument('--save', required=True)
    a = p.parse_args()
    assert a.seed_start + 20 * a.n < 100000, 'would reach the eval seeds'
    import collect_data as cd
    src = textwrap.dedent(inspect.getsource(cd.run))
    old = 'epid, suc_num, fail_num, seed_list = 0, 0, 0, []'
    assert old in src
    src = src.replace(old, f'epid, suc_num, fail_num, seed_list = {a.seed_start}, 0, 0, []')
    exec(compile(src, 'rmbench_collect_run', 'exec'), cd.__dict__)
    # main() reads the yaml, then calls run(): point it at our episode count and save path via a temp config
    cfg_dir = cd.CONFIGS_PATH
    args = yaml.safe_load(open(os.path.join(cfg_dir, 'demo_clean.yml')))
    args.update(episode_num=a.n, save_path=a.save)
    name = f'_tmp_collect_{a.seed_start}'
    yaml.safe_dump(args, open(os.path.join(cfg_dir, f'{name}.yml'), 'w'))
    try:
        cd.main(a.task, name)
    finally:
        os.remove(os.path.join(cfg_dir, f'{name}.yml'))


if __name__ == '__main__':
    from test_render import Sapien_TEST
    Sapien_TEST()
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    main()

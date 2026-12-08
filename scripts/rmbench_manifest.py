"""Build the verified-demo manifest for RMBench observe_and_pickup from the replay checks
(scripts/rmbench_check_demos.py), keeping only episodes marked good.

    python3 scripts/rmbench_manifest.py --out data/rmbench/op_manifest.json \
        --src submodules/rmbench/data/demo_clean/observe_and_pickup/aloha_agilex:data/rmbench/check/demo_clean_*.json \
        --src data/rmbench/demos/s1000/_tmp_collect_1000/observe_and_pickup/aloha_agilex:data/rmbench/check/s1000_*.json ...

Each --src is <demo dir>:<glob of check jsons>. The manifest lists, in order, every good episode with its hdf5 path
(relative to the repo root), seed and labels (names, ids, target_idx, xy). Labels for the 50 released demos come from
data/rmbench/observe_and_pickup_labels.json when the check json has no xy (same seed -> same scene).
"""
import argparse, glob, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', action='append', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    old = {l['seed']: l for l in json.load(open(ROOT / 'data/rmbench/observe_and_pickup_labels.json'))}
    eps, seeds, report = [], set(), []
    for src in a.src:
        d, pat = src.split(':')
        checks = sorted((r for f in glob.glob(str(ROOT / pat)) for r in json.load(open(f))), key=lambda r: r['ep'])
        n_files = len(glob.glob(str(ROOT / d / 'data' / 'episode_*.hdf5')))
        assert len(checks) == n_files, f'{d}: {len(checks)} checked of {n_files} episodes'
        good = [r for r in checks if r['good']]
        report.append(dict(dir=d, n=len(checks), good=len(good), bad=[(r['ep'], r['seed']) for r in checks if not r['good']]))
        for r in good:
            assert r['seed'] not in seeds, f'duplicate seed {r["seed"]}'
            seeds.add(r['seed'])
            xy = r.get('xy') or old[r['seed']]['xy']
            if 'xy' not in r:
                assert old[r['seed']]['names'] == r['names'] and old[r['seed']]['target_idx'] == r['target_idx']
            eps.append(dict(path=os.path.relpath(ROOT / d / 'data' / r['file'], ROOT), seed=r['seed'], T=r['T'],
                            names=r['names'], ids=r['ids'], target_idx=r['target_idx'], xy=xy))
    json.dump(dict(episodes=eps, sources=report), open(a.out, 'w'), indent=1)
    for r in report:
        print(f"{r['dir']}: {r['good']}/{r['n']} good, bad (ep, seed) {r['bad']}")
    print(f'{len(eps)} episodes -> {a.out}')


if __name__ == '__main__':
    main()

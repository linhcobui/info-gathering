#!/bin/bash
# Routed VLM pairs (docs/TRIPLETLOSS_TESTS.md §4.4): render -> route by latent distance -> VLM judge -> score.
set -e
cd /home/linhco/info-gathering
O=outputs/triplet_tests/vlm_routed
MUJOCO_GL=egl pixi run python scripts/shellgame_render_mp4.py --config configs/shellgame/train04s.yaml \
    --out data/shellgame_train04s_512px --episodes-file outputs/reward_entropy_sg/episodes.json
[ -f $O/pairs.json ] || pixi run python scripts/triplet_vlm_pairs_sg.py route_latent --out $O
CUDA_VISIBLE_DEVICES=0 pixi run -e vllm python scripts/triplet_vlm_pairs_sg.py judge --out $O --chunk 300
pixi run python scripts/triplet_vlm_pairs_sg.py score --out $O
echo CHAIN DONE

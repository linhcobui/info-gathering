#!/usr/bin/env bash
# One-time setup of RMBench (submodules/rmbench) inside the pixi "rmbench" env.
# Mirrors submodules/rmbench/scripts/_install.sh, minus what pixi already
# installs (requirements.txt pins, XPolicyLab) and minus conda.
#
#   pixi install -e rmbench
#   pixi run -e rmbench bash scripts/setup_rmbench.sh            # env only
#   pixi run -e rmbench bash scripts/setup_rmbench.sh --assets   # + HF assets (~1.4 GB)
#
# Idempotent: re-run after `pixi install` reinstalls sapien/mplib (the patches
# below live in site-packages).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RMB="${REPO}/submodules/rmbench"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}"   # 3060 Ti, 4090
export CUDA_HOME="${CONDA_PREFIX}"
export MAX_JOBS="${MAX_JOBS:-8}"

python -c "import sys; assert sys.prefix.endswith('envs/rmbench'), 'run inside: pixi run -e rmbench'"

git -C "${REPO}" submodule update --init submodules/rmbench
git -C "${RMB}" submodule update --init XPolicyLab   # pinned commit, not upstream tip

if ! python -c "import pytorch3d" 2>/dev/null; then
    echo "[rmbench] building pytorch3d ..."
    python -m pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation
fi

SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
echo "[rmbench] patching sapien urdf_loader.py (utf-8) ..."
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "${SITE}/sapien/wrapper/urdf_loader.py"
echo "[rmbench] patching mplib planner.py (screw plan ignores collide) ..."
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "${SITE}/mplib/planner.py"

if ! python -c "import curobo" 2>/dev/null; then
    echo "[rmbench] building CuRobo v0.7.8 ..."
    [[ -d "${RMB}/envs/curobo" ]] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "${RMB}/envs/curobo"
    python -m pip install -e "${RMB}/envs/curobo" --no-build-isolation
fi

if [[ "${1:-}" == "--assets" ]]; then
    echo "[rmbench] downloading assets (embodiments + objects) ..."
    (cd "${RMB}/assets" && python _download.py)
    (cd "${RMB}" && python ./scripts/update_embodiment_config_path.py)
fi

echo "[rmbench] done."

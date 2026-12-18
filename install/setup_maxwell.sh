#!/usr/bin/env bash
# Set up the Project 3 training environment on Maxwell (no sudo needed).
#   Python 3.11 (uv) + Isaac Sim 5.1.0 + Isaac Lab 2.3.2 (pip) + SONIC (GR00T-WholeBodyControl)
# Usage (inside tmux):  bash install/setup_maxwell.sh 2>&1 | tee logs/setup.log
set -euo pipefail

P3=/local_data/mw5945/project3            # this repo on Maxwell
VENV=/local_data/mw5945/venvs/sonic       # Python 3.11 environment for Isaac Lab + SONIC
SONIC_DIR=$P3/ext/GR00T-WholeBodyControl
SONIC_COMMIT=1e1ec4f5f27e6c3e03048f693bd7c60cce04afda   # pinned upstream commit (2026-11-02)

export PIP_CACHE_DIR=/local_data/mw5945/cache/pip
export UV_CACHE_DIR=/local_data/mw5945/cache/uv
export UV_PYTHON_INSTALL_DIR=/local_data/mw5945/python
export HF_HOME=/local_data/mw5945/cache/huggingface
export OMNI_KIT_ACCEPT_EULA=YES

step() { echo; echo "=== [$(date '+%F %T')] $*"; }
mkdir -p "$P3/ext" "$P3/logs"

step "1. uv and Python 3.11"
if [ ! -x /local_data/mw5945/venvs/uvtool/bin/uv ]; then
  python3 -m venv /local_data/mw5945/venvs/uvtool
  /local_data/mw5945/venvs/uvtool/bin/pip install -q uv
fi
UV=/local_data/mw5945/venvs/uvtool/bin/uv
$UV python install 3.11.13
[ -x "$VENV/bin/python" ] || $UV venv --python 3.11.13 --seed "$VENV"
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip

step "2. Isaac Sim 5.1.0 + Isaac Lab 2.3.2 (pip wheels)"
python -m pip install "isaaclab[isaacsim]==2.3.2.post1" --extra-index-url https://pypi.nvidia.com

step "3. SONIC code at the pinned commit, with the LFS assets training needs"
if [ ! -d "$SONIC_DIR/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git "$SONIC_DIR"
fi
cd "$SONIC_DIR"
git fetch --depth 1 origin "$SONIC_COMMIT" 2>/dev/null || true
GIT_LFS_SKIP_SMUDGE=1 git checkout -q "$SONIC_COMMIT"
git lfs pull --include="gear_sonic/data/assets/**,gear_sonic/data/human/**,gear_sonic/trl/utils/smplx/**"

step "4. SONIC python package and training dependencies"
# torch/torchvision/torchaudio stay at the versions Isaac Sim 5.1.0 pins (constraints.txt).
# pyarrow: newer releases need NumPy 2, which Isaac Sim 5.1.0 cannot use.
# vector-quantize-pytorch: 1.34 rejects SONIC's FSQ (32 levels x 32 dims) with an int64 check; 1.31.0 is tested.
# tensordict is imported by gear_sonic but not declared in its pyproject.
python -m pip install -c "$P3/install/constraints.txt" -e "gear_sonic/[training]" \
    "tensordict" "pyarrow==21.0.0" "vector-quantize-pytorch==1.31.0" "huggingface_hub"

step "5. SONIC checkpoint and sample motion data from Hugging Face"
python download_from_hf.py --training --no-smpl
python download_from_hf.py --sample

step "6. Environment check"
python -c "import torch; from importlib.metadata import version as v; print('isaaclab', v('isaaclab'), '| isaacsim', v('isaacsim'), '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
python check_environment.py --training || true

python -m pip freeze > "$P3/install/requirements-maxwell-freeze.txt"
python "$P3/sonic_patches/apply.py" --sonic "$SONIC_DIR"

step "done"

# Source this before any Project 3 command on Maxwell:  source /local_data/mw5945/project3/install/env.sh
source /local_data/mw5945/venvs/sonic/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES                     # Isaac Sim asks for the EULA on first import otherwise
export HF_HOME=/local_data/mw5945/cache/huggingface
export PIP_CACHE_DIR=/local_data/mw5945/cache/pip
export WANDB_MODE=offline
export TRL_EXPERIMENTAL_SILENCE=1
export TMPDIR=/local_data/mw5945/tmp              # /tmp/isaaclab belongs to another user on Maxwell
mkdir -p "$TMPDIR"
export P3=/local_data/mw5945/project3
export SONIC=$P3/ext/GR00T-WholeBodyControl
export P3_DATA=/local_data/mw5945/project3/data      # motion data, checkpoints and eval outputs (local disk)
export P3_NAS=/mnt/NAS/home/mw5945/project3          # raw downloads and archived results
export PYTHONPATH="$P3${PYTHONPATH:+:$PYTHONPATH}"   # the p3 package (adapter, LoRA)
# pick the least-loaded GPU unless the caller already chose one
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1)
fi
cd "$SONIC"

date +%Y-%m-%d_%H:%M:%S

USER_NAME="$(whoami)"
HF_MODEL_ID="Qwen/Qwen3-8B-Base"
ENV_ACTIVATION_SCRIPT="/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge/bsc_tools/environments/activate_megatron_bridge.sh"
BRIDGE_ROOT="/gpfs/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge"

cd "${BRIDGE_ROOT}"

source "${ENV_ACTIVATION_SCRIPT}"

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

# Set your Hugging Face Hub token here if needed
#export HUGGING_FACE_HUB_TOKEN=xxx

python \
    bsc_tools/utils/download_hf_model.py \
    --hf-model-id "$HF_MODEL_ID" \

date +%Y-%m-%d_%H:%M:%S

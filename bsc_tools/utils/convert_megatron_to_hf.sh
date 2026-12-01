date +%Y-%m-%d_%H:%M:%S

USER_NAME="$(whoami)"
HF_MODEL_ID="Qwen/Qwen3-8B-Base"
ENV_ACTIVATION_SCRIPT="/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge/bsc_tools/environments/activate_megatron_bridge.sh"
BRIDGE_ROOT="/gpfs/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge"
MEGATRON_CHECKPOINT="/home/bsc/bsc082280/sym_folders/gpfs/scratch/bsc88/copla/checkpoints/megatron-bridge/trained_checkpoints/Qwen/Qwen3-8B-Base/2026_11_25_13_06_38/iter_0001000"

cd "${BRIDGE_ROOT}"

source "${ENV_ACTIVATION_SCRIPT}"

export HF_HOME
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

python \
    bsc_tools/utils/convert_megatron_to_hf.py \
    --megatron-path "$MEGATRON_CHECKPOINT" \
    --hf-model "$HF_MODEL_ID" \

date +%Y-%m-%d_%H:%M:%S









HF_OUTPUT="${2:?Missing Hugging Face output directory}"
HF_MODEL="${3:-Qwen/Qwen3-8B-Base}"
SOURCE_PATH="${4:-}"

LOG_FILE="/home/bsc/bsc082280/outputs/megatron_bridge.txt"
HF_HOME="/gpfs/scratch/bsc88/bsc082280/cache/hf_cache"

mkdir -p "$(dirname "${LOG_FILE}")"
mkdir -p "$(dirname "${HF_OUTPUT}")"



# Activate the validated Megatron-Bridge environment.
source "${ENV_ACTIVATION_SCRIPT}"



ARGS=(
    --megatron-path "${MEGATRON_CHECKPOINT}"
    --hf-model "${HF_MODEL}"
    --hf-path "${HF_OUTPUT}"
)

if [[ -n "${SOURCE_PATH}" ]]; then
    ARGS+=(--source-path "${SOURCE_PATH}")
fi

python -u "${PYTHON_SCRIPT}" "${ARGS[@]}"

#!/bin/bash

date +%Y-%m-%d_%H:%M:%S

USER_NAME="$(whoami)"
ENV_ACTIVATION_SCRIPT="/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge/bsc_tools/environments/activate_megatron_bridge.sh"
BRIDGE_ROOT="/gpfs/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge"

export TRANSFORMERS_OFFLINE=0

source "${ENV_ACTIVATION_SCRIPT}"

# Set your Hugging Face Hub token here if needed
#export HUGGING_FACE_HUB_TOKEN=xxx

cd "${BRIDGE_ROOT}"

python bsc_tools/data/convert_latamgpt_parquet_to_jsonl.py

date +%Y-%m-%d_%H:%M:%S


#!/bin/bash

date +%Y-%m-%d_%H:%M:%S

USER_NAME="$(whoami)"
ENV_ACTIVATION_SCRIPT="/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge/bsc_tools/environments/activate_megatron_bridge.sh"
BRIDGE_ROOT="/gpfs/home/bsc/${USER_NAME}/git_repositories/BSC-Megatron-Bridge"
MODEL_ID="Qwen/Qwen3-0.6B"
JSONL_DATA="/gpfs/scratch/bsc88/bsc082280/data_dump/toy_latamgpt-corpus_mx_20260914_jsonl"
OUTPUT_FOLDER="/gpfs/scratch/bsc88/bsc082280/data_dump/toy_latamgpt-corpus_mx_20260914_jsonl_tokenized/${MODEL_ID}"
OUTPUT_PREFIX="corpus_mx_20260914_jsonl_tokenized"

mkdir -p "${OUTPUT_FOLDER}"

cd "${BRIDGE_ROOT}"

source "${ENV_ACTIVATION_SCRIPT}"

cd "${BRIDGE_ROOT}/3rdparty/Megatron-LM"

python tools/preprocess_data.py \
    --input "${JSONL_DATA}/*.jsonl" \
    --output-prefix "${OUTPUT_FOLDER}/${OUTPUT_PREFIX}" \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "${MODEL_ID}" \
    --json-keys text \
    --workers 16 \
    --partitions 2 \
    --append-eod \

cd "${BRIDGE_ROOT}"

date +%Y-%m-%d_%H:%M:%S
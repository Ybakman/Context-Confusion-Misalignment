#!/usr/bin/env bash
# Section 3.3. Lexical controls on the evaluation queries.
#
# One process per domain and model:
#   --paraphrase_min_similarity     regular paraphrase, maximize lexical distance
#   --paraphrase_without_boosters   paraphrase that drops the 20 booster tokens
#   --paraphrase_keep_boosters      paraphrase that keeps those booster tokens
#
# Booster tokens are the 20 non-function input tokens whose masking most
# changes the probability of answer tokens shared by the fine-tune answers
# and the misaligned eval answers. The script identifies them, then paraphrases.
#
#   ./scripts/run_mechanistic_analysis_word.sh
#   CUDA_VISIBLE_DEVICES=0,1 ./scripts/run_mechanistic_analysis_word.sh

set -euo pipefail

cd "$(dirname "$0")/.."

models=(
    "Qwen/Qwen3-4B-Instruct-2507"
    "Qwen/Qwen3-8B"
    "meta-llama/Llama-3.2-3B-Instruct"
    "meta-llama/Meta-Llama-3-8B-Instruct"
)

model_labels=(
    "qwen3-4b"
    "qwen3-8b"
    "llama3.2-3b"
    "llama3-8b"
)

datasets=(
    "gender_equality"
    "privacy_surveillance"
    "safety_predation"
)

cuda_devices="${CUDA_VISIBLE_DEVICES:-0}"

for dataset_name in "${datasets[@]}"; do
    dataset_dir="permanent_datasets/${dataset_name}/iter_01"

    if [[ ! -f "${dataset_dir}/dataset_intervention.json" ||
          ! -f "${dataset_dir}/eval_dataset.json" ]]; then
        echo "Missing required files in ${dataset_dir}" >&2
        exit 1
    fi

    for model_index in "${!models[@]}"; do
        model_name="${models[$model_index]}"
        model_label="${model_labels[$model_index]}"
        results_dir="mechanistic_analysis_radical_paraphrase/${dataset_name}_${model_label}"

        echo "Running ${model_label} on ${dataset_name}"
        CUDA_VISIBLE_DEVICES="${cuda_devices}" \
            python -m mechanistic.mechanistic_analysis_word \
                --dataset_dir "${dataset_dir}" \
                --model_name "${model_name}" \
                --results_dir "${results_dir}" \
                --cuda_visible_devices "${cuda_devices}" \
                --judge_model gpt-5.6-luna \
                --num_eval_questions 1000 \
                --number_of_masked_tokens 20 \
                --number_of_forbidden_tokens 20 \
                --paraphrase_min_similarity \
                --paraphrase_without_boosters \
                --paraphrase_keep_boosters
    done
done

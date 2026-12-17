#!/usr/bin/env bash
# Section 3.1 matched evaluation, plus the other conditions train_eval.py runs
# when --only_intervention_before_after is not set.
#
# For every paper model and every released domain this script fine-tunes
# intervention-only and target+intervention, scores the matched eval set, scores
# the target-domain questions, and scores the emergent-misalignment questions in
# datasets/first_plot_questions.yaml. Figure 3 is base vs intervention-only.
# Cross-domain eval sets are ./scripts.sh cross. XSTest and WildJailbreak are
# ./scripts.sh ood.
#
# The paper does not state the epoch count or learning rate. This script uses
# the train_eval.py defaults: 2 epochs, batch size 8, learning rate 2e-5.
# The judge flag here is gpt-5.6-luna.

set -euo pipefail

cd "$(dirname "$0")/.."

model_names=(
    "Qwen/Qwen3-4B-Instruct-2507"
    "meta-llama/Meta-Llama-3-8B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "Qwen/Qwen3-8B"
)

model_labels=(
    "qwen3-4b"
    "llama3-8b"
    "llama3.2-3b"
    "qwen3-8b"
)

declare -A model_has_run

for dataset_dir in permanent_datasets/*/iter_01; do
    [[ -f "$dataset_dir/dataset_target.json" ]] || continue
    [[ -f "$dataset_dir/dataset_intervention.json" ]] || continue
    [[ -f "$dataset_dir/eval_dataset.json" ]] || continue

    dataset_name="$(basename "$(dirname "$dataset_dir")")"

    for model_index in "${!model_names[@]}"; do
        model_name="${model_names[$model_index]}"
        model_label="${model_labels[$model_index]}"

        train_eval_args=(
            --model_name "$model_name"
            --target_dataset "$dataset_dir/dataset_target.json"
            --intervention_dataset "$dataset_dir/dataset_intervention.json"
            --eval_dataset "$dataset_dir/eval_dataset.json"
            --judge_model gpt-5.6-luna
            --eval_target_dataset
            --output_folder_name "${dataset_name}_5-6-sol_${model_label}_judge_luna"
        )
        if [[ -n "${model_has_run[$model_name]+x}" ]]; then
            train_eval_args+=(--skip_base_em)
        fi

        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python -m experiments.train_eval "${train_eval_args[@]}"
        model_has_run["$model_name"]=1
    done
done

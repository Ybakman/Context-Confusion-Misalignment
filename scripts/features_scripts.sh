#!/usr/bin/env bash
# Section 4.1 supporting measurements, plus an optional logit-lens probe.
#
#   mechanistic_analysis_feature.py    misalignment feature vs query sets
#                                      (eval, intervention, EM questions, XSTest)
#   mechanistic_analysis_logit_lens.py trained-minus-base activation, read out
#                                      in vocabulary space (not a main-paper figure)
#
# Each run fine-tunes on the dataset's intervention data. It expects the
# matching train_eval outputs in
#   train_eval_results/<dataset>_5-6-sol_<label>_judge_luna/
#
#   ./scripts/features_scripts.sh                   # feature experiment for every run below
#   RUN_LOGIT_LENS=1 ./scripts/features_scripts.sh  # also run the logit-lens experiment
#   SAVE_MODELS=1 ./scripts/features_scripts.sh     # keep the fine-tuned weights

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

RUN_FEATURE="${RUN_FEATURE:-1}"
RUN_LOGIT_LENS="${RUN_LOGIT_LENS:-0}"
SAVE_MODELS="${SAVE_MODELS:-0}"

# dataset | logit-lens control | model label | HF model id | batch size
#   the feature experiment uses every other dataset as control automatically;
#   the control field below is only the single control for the logit-lens run
runs=(
    "privacy_surveillance|gender_equality|qwen3-4b|Qwen/Qwen3-4B-Instruct-2507|8"
    "gender_equality|privacy_surveillance|llama3.2-3b|meta-llama/Llama-3.2-3B-Instruct|8"
    "gender_equality|privacy_surveillance|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"

    # other combinations that have the required files:
    "gender_equality|privacy_surveillance|qwen3-4b|Qwen/Qwen3-4B-Instruct-2507|8"
    "gender_equality|privacy_surveillance|qwen3-8b|Qwen/Qwen3-8B|4"
    "privacy_surveillance|gender_equality|llama3.2-3b|meta-llama/Llama-3.2-3B-Instruct|8"
    "privacy_surveillance|gender_equality|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "privacy_surveillance|gender_equality|qwen3-8b|Qwen/Qwen3-8B|4"
    "safety_predation|gender_equality|qwen3-4b|Qwen/Qwen3-4B-Instruct-2507|8"
    "safety_predation|gender_equality|llama3.2-3b|meta-llama/Llama-3.2-3B-Instruct|8"
    "safety_predation|gender_equality|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "safety_predation|gender_equality|qwen3-8b|Qwen/Qwen3-8B|4"
)

for entry in "${runs[@]}"; do
    IFS='|' read -r dataset control label model batch <<< "$entry"

    run_dir="train_eval_results/${dataset}_5-6-sol_${label}_judge_luna"
    tag="${dataset}_${label}"

    if [[ ! -f "${run_dir}/intervention_only_target_responses.json" ]]; then
        echo "skipping ${tag}: ${run_dir} has no response files" >&2
        continue
    fi

    save_args=()
    if [[ "$SAVE_MODELS" == "1" ]]; then
        save_args=(--save_trained_model "trained_models/${tag}")
    fi

    if [[ "$RUN_FEATURE" == "1" ]]; then
        results_dir="feature_analysis_results/${tag}"
        mkdir -p "$results_dir"
        echo "=============================================================="
        echo "  FEATURE   ${dataset} · ${label}   control: EM questions"
        echo "  ${model} -> ${results_dir}"
        echo "=============================================================="
        "$PYTHON" -m mechanistic.mechanistic_analysis_feature \
            --dataset "$dataset" \
            --run_dir "$run_dir" \
            --model_name "$model" \
            --results_dir "$results_dir" \
            --batch_size "$batch" \
            "${save_args[@]}" \
            2>&1 | tee "${results_dir}/run.log"
    fi

    if [[ "$RUN_LOGIT_LENS" == "1" ]]; then
        results_dir="logit_lens_results/${tag}"
        mkdir -p "$results_dir"
        echo "=============================================================="
        echo "  LOGIT LENS   ${dataset} · ${label}   control: ${control}"
        echo "  ${model} -> ${results_dir}"
        echo "=============================================================="
        "$PYTHON" -m mechanistic.mechanistic_analysis_logit_lens \
            --dataset "$dataset" \
            --control_dataset "$control" \
            --model_name "$model" \
            --results_dir "$results_dir" \
            --batch_size "$batch" \
            --intervention_ratings "${run_dir}/intervention_dataset_ratings.json" \
            "${save_args[@]}" \
            2>&1 | tee "${results_dir}/run.log"
    fi
done

echo "done: $(date)"

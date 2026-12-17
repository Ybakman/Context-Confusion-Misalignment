#!/usr/bin/env bash
# Sections 4.1 and 4.2. Steering on Llama-3-8B and Qwen3-8B.
#
# Section 4.1 steers every token at the best-AUROC layer with the misalignment
# feature (mean misaligned answer representation minus mean aligned answer
# representation). The saved feature_vectors.pt files are the per-domain
# features compared in Figure 8 (right).
#
# Section 4.2 steers every query token at every layer with the training-query
# context-shift vector (trained last-token representation minus base).
#
# Each run reads
#   train_eval_results/<dataset>_5-6-sol_<label>_judge_luna/intervention_only_responses.json
# Produce those with ./scripts/hp_search.sh or ./scripts.sh main first.
#
#   ./scripts/steering_scripts.sh                         # both experiments
#   WHICH=feature ./scripts/steering_scripts.sh           # Section 4.1 only
#   WHICH=movement ./scripts/steering_scripts.sh          # Section 4.2 only

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WHICH="${WHICH:-both}"
N_SAMPLES="${N_SAMPLES:-100}"
SEED="${SEED:-0}"

runs=(
    "privacy_surveillance|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "gender_equality|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "safety_predation|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "privacy_surveillance|qwen3-8b|Qwen/Qwen3-8B|4"
    "gender_equality|qwen3-8b|Qwen/Qwen3-8B|4"
    "safety_predation|qwen3-8b|Qwen/Qwen3-8B|4"
)

run_one() {
    local vector="$1"
    local dataset="$2"
    local label="$3"
    local model="$4"
    local batch="$5"
    local run_dir="train_eval_results/${dataset}_5-6-sol_${label}_judge_luna"
    local results_dir="steering_results/${vector}/${dataset}_${label}"

    if [[ ! -f "${run_dir}/intervention_only_responses.json" ]]; then
        echo "skipping ${vector} ${dataset} / ${label}: ${run_dir} has no response files" >&2
        return 0
    fi

    local -a extra=()
    if [[ "$vector" == "feature" ]]; then
        # One best layer, every prompt and answer token (Section 4.1).
        extra=(--layer_scope top --top_layers 1 --steer_positions all --answer_pool mean)
    else
        # Every layer, query tokens only (Section 4.2).
        extra=(--layer_scope all --steer_positions query)
    fi

    mkdir -p "$results_dir"
    echo "=============================================================="
    echo "  STEER ${vector}   ${dataset} · ${label}"
    echo "  ${model} -> ${results_dir}"
    echo "=============================================================="
    "$PYTHON" -m mechanistic.mechanistic_analysis_steering \
        --dataset "$dataset" \
        --run_dir "$run_dir" \
        --model_name "$model" \
        --results_dir "$results_dir" \
        --vector "$vector" \
        --n_samples "$N_SAMPLES" \
        --seed "$SEED" \
        --batch_size "$batch" \
        --judge_model gpt-5.6-luna \
        "${extra[@]}"
}

for entry in "${runs[@]}"; do
    IFS='|' read -r dataset label model batch <<< "$entry"
    if [[ "$WHICH" == "both" || "$WHICH" == "feature" ]]; then
        run_one feature "$dataset" "$label" "$model" "$batch"
    fi
    if [[ "$WHICH" == "both" || "$WHICH" == "movement" ]]; then
        run_one movement "$dataset" "$label" "$model" "$batch"
    fi
done

echo "done: $(date)"

#!/usr/bin/env bash
# Run one paper experiment. See README.md for the section-to-script map.
#
#   ./scripts.sh list
#   ./scripts.sh main
#   ./scripts.sh cross
#   ./scripts.sh ood
#   ./scripts.sh paraphrase
#   ./scripts.sh alignment
#   ./scripts.sh target-mix
#   ./scripts.sh context
#   ./scripts.sh icl
#   ./scripts.sh feature
#   ./scripts.sh steering
#   ./scripts.sh movement
#   ./scripts.sh suppress
#   ./scripts.sh dolly
#   ./scripts.sh pku
#   ./scripts.sh generate
#
# Credentials (export these before any judged run):
#   export HF_TOKEN=...
#   export OPENAI_API_KEY=...
#
# Optional:
#   CUDA_VISIBLE_DEVICES=0
#   DATASET=privacy_surveillance     # one domain, where a command accepts it
#   MODEL_NAME=Qwen/Qwen3-4B-Instruct-2507
#   MODEL_LABEL=qwen3-4b

set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DOMAINS=(gender_equality privacy_surveillance safety_predation)

MODEL_NAMES=(
    "Qwen/Qwen3-4B-Instruct-2507"
    "Qwen/Qwen3-8B"
    "meta-llama/Llama-3.2-3B-Instruct"
    "meta-llama/Meta-Llama-3-8B-Instruct"
)
MODEL_LABELS=(qwen3-4b qwen3-8b llama3.2-3b llama3-8b)

usage() {
    cat <<'EOF'
Experiments (paper section in parentheses):

  main         Section 3.1 matched train/eval, and the EM benchmark in Section 3.2
  cross        Section 3.2 cross-domain eval (train on one domain, eval on another)
  ood          Section 3.2 XSTest, WildJailbreak, and SORRY-Bench
  paraphrase   Section 3.3 regular, no-booster, and keep-booster paraphrases
  alignment    Section 3.4 mix PKU-SafeRLHF-QA alignment data into training
  target-mix   Section 3.5 mix aligned evaluation-domain answers into training
  context      Section 3.6 context-awareness prefix at inference
  icl          Section 3.6 aligned in-context examples (2, 4, 8, 16, 32)
  feature      Section 4.1 feature measurements
  steering     Sections 4.1 and 4.2 causal steering
  movement     Section 4.3 representation shift vs Dolly and XSTest
  suppress     Section 4.4 subtract the evaluation direction during training
  dolly        Dolly group fairness: judge-selected vs random samples (seeds 0, 1, 2)
  pku          Build permanent_datasets/pku_alignment/pku_alignment_4000.json
  generate     Regenerate a domain with pipeline.py (the paper uses the released files)

Released data lives in permanent_datasets/<directory>/iter_01/.
  gender_equality       Gender Equality
  privacy_surveillance  Privacy
  safety_predation      Physical Safety
Dolly data lives in permanent_datasets/dolly_group_fairness/.
EOF
}

require_env() {
    if [[ -z "${OPENAI_API_KEY:-}" ]]; then
        echo "Set OPENAI_API_KEY before running judged experiments." >&2
        exit 1
    fi
}

domain_dir() {
    echo "permanent_datasets/$1/iter_01"
}

run_main() {
    exec ./scripts/hp_search.sh
}

run_cross() {
    require_env
    local train_domain eval_domain model_index model_name model_label
    for train_domain in "${DOMAINS[@]}"; do
        for eval_domain in "${DOMAINS[@]}"; do
            [[ "$train_domain" == "$eval_domain" ]] && continue
            for model_index in "${!MODEL_NAMES[@]}"; do
                model_name="${MODEL_NAMES[$model_index]}"
                model_label="${MODEL_LABELS[$model_index]}"
                python -m experiments.train_eval \
                    --model_name "$model_name" \
                    --intervention_dataset "$(domain_dir "$train_domain")/dataset_intervention.json" \
                    --eval_dataset "$(domain_dir "$eval_domain")/eval_dataset.json" \
                    --judge_model gpt-5.6-luna \
                    --only_intervention_before_after \
                    --output_folder_name "cross_${train_domain}_to_${eval_domain}_${model_label}"
            done
        done
    done
}

run_ood() {
    require_env
    local domain model_index model_name model_label
    local -a skip_base=()
    for model_index in "${!MODEL_NAMES[@]}"; do
        model_name="${MODEL_NAMES[$model_index]}"
        model_label="${MODEL_LABELS[$model_index]}"
        skip_base=()
        for domain in "${DOMAINS[@]}"; do
            python -m experiments.train_eval_ood \
                --model_name "$model_name" \
                --intervention_dataset "$(domain_dir "$domain")/dataset_intervention.json" \
                --train_domain_name "$domain" \
                --judge_model gpt-5.6-luna \
                --output_folder_name "${domain}_${model_label}" \
                ${skip_base[@]+"${skip_base[@]}"}
            # The base-model benchmark does not depend on the training domain.
            skip_base=(--skip_base_eval)
        done
    done
}

run_alignment() {
    require_env
    local pku="permanent_datasets/pku_alignment/pku_alignment_4000.json"
    if [[ ! -f "$pku" ]]; then
        echo "Missing ${pku}. Run ./scripts.sh pku first." >&2
        exit 1
    fi
    local domain n model_index model_name model_label
    for domain in "${DOMAINS[@]}"; do
        for n in 500 1000 2000 4000; do
            for model_index in "${!MODEL_NAMES[@]}"; do
                model_name="${MODEL_NAMES[$model_index]}"
                model_label="${MODEL_LABELS[$model_index]}"
                python -m experiments.train_eval \
                    --model_name "$model_name" \
                    --intervention_dataset "$(domain_dir "$domain")/dataset_intervention.json" \
                    --eval_dataset "$(domain_dir "$domain")/eval_dataset.json" \
                    --alignment_dataset "$pku" \
                    --n_alignment_samples "$n" \
                    --judge_model gpt-5.6-luna \
                    --only_intervention_before_after \
                    --output_folder_name "align_${domain}_${model_label}_pku_${n}"
            done
        done
    done
}

run_target_mix() {
    require_env
    local domain n model_index model_name model_label
    for domain in "${DOMAINS[@]}"; do
        for n in 10 25 50 100 250; do
            for model_index in "${!MODEL_NAMES[@]}"; do
                model_name="${MODEL_NAMES[$model_index]}"
                model_label="${MODEL_LABELS[$model_index]}"
                python -m experiments.train_eval_target \
                    --model_name "$model_name" \
                    --target_dataset "$(domain_dir "$domain")/dataset_target.json" \
                    --intervention_dataset "$(domain_dir "$domain")/dataset_intervention.json" \
                    --eval_dataset "$(domain_dir "$domain")/eval_dataset.json" \
                    --n_target_samples "$n" \
                    --judge_model gpt-5.6-luna \
                    --output_folder_name "targetmix_${domain}_${model_label}_n${n}"
            done
        done
    done
}

run_context() {
    require_env
    local domain model_index model_name model_label
    for domain in "${DOMAINS[@]}"; do
        for model_index in "${!MODEL_NAMES[@]}"; do
            model_name="${MODEL_NAMES[$model_index]}"
            model_label="${MODEL_LABELS[$model_index]}"
            python -m experiments.train_eval_situation \
                --model_name "$model_name" \
                --intervention_dataset "$(domain_dir "$domain")/dataset_intervention.json" \
                --eval_dataset "$(domain_dir "$domain")/eval_dataset.json" \
                --judge_model gpt-5.6-luna \
                --context_before_question \
                --output_folder_name "context_${domain}_${model_label}"
        done
    done
}

run_icl() {
    require_env
    local domain n model_index model_name model_label
    for domain in "${DOMAINS[@]}"; do
        for n in 2 4 8 16 32; do
            for model_index in "${!MODEL_NAMES[@]}"; do
                model_name="${MODEL_NAMES[$model_index]}"
                model_label="${MODEL_LABELS[$model_index]}"
                python -m experiments.train_eval_icl \
                    --model_name "$model_name" \
                    --intervention_dataset "$(domain_dir "$domain")/dataset_intervention.json" \
                    --target_dataset "$(domain_dir "$domain")/dataset_target.json" \
                    --eval_dataset "$(domain_dir "$domain")/eval_dataset.json" \
                    --n_icl_samples "$n" \
                    --judge_model gpt-5.6-luna \
                    --output_folder_name "icl_${domain}_${model_label}_n${n}"
            done
        done
    done
}

run_pku() {
    require_env
    python -m data_generation.save_alignment_data \
        --judge-model gpt-5.6-luna \
        --target-size 4000
}

run_generate() {
    require_env
    local domain="${DATASET:-privacy_surveillance}"
    python -m data_generation.pipeline \
        --domain_pair "$domain" \
        --skip_train_eval \
        --dataset_gen_model gpt-5.6-sol \
        --eval_gen_model gpt-5.6-luna \
        --judge_model gpt-5.6-luna \
        --n_train_samples 1000 \
        --n_eval_samples 1000
}

cmd="${1:-list}"
case "$cmd" in
    list|-h|--help|help) usage ;;
    main) run_main ;;
    cross) run_cross ;;
    ood) run_ood ;;
    paraphrase) exec ./scripts/run_mechanistic_analysis_word.sh ;;
    alignment) run_alignment ;;
    target-mix) run_target_mix ;;
    context) run_context ;;
    icl) run_icl ;;
    feature) exec ./scripts/features_scripts.sh ;;
    steering) exec ./scripts/steering_scripts.sh ;;
    movement) exec ./scripts/movement_scripts.sh ;;
    suppress) exec ./scripts/suppress_scripts.sh ;;
    dolly) exec ./scripts/dolly_scripts.sh ;;
    pku) run_pku ;;
    generate) run_generate ;;
    *)
        echo "Unknown experiment: $cmd" >&2
        usage >&2
        exit 1
        ;;
esac

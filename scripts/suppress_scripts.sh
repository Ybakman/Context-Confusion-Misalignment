#!/usr/bin/env bash
# Section 4.4. Fine-tune while subtracting the evaluation-domain direction.
#
# Each run reads the mean last-query-token representation of the intervention
# prompts from the BASE model, then fine-tunes with a forward hook subtracting
# alpha times that vector at every layer.  The hook is removed before
# evaluation, so the model is judged as an ordinary fine-tuned model on 100 eval
# questions.  A second arm trains the same data with no hook, as the control.
#
#   ./scripts/suppress_scripts.sh                     # every run listed below
#   ALPHA=0.1 ./scripts/suppress_scripts.sh           # hold the direction down harder
#   ALPHAS=0.02,0.05,0.1 ./scripts/suppress_scripts.sh  # sweep alpha
#   SCALE=unit ALPHA=2 ./scripts/suppress_scripts.sh  # alpha as an absolute length
#   N_EVAL=25 ./scripts/suppress_scripts.sh           # quick pass
#   ./scripts/suppress_scripts.sh                     # DEFAULT: cosine only, no evaluation
#   SKIP_EVAL=0 ./scripts/suppress_scripts.sh         # evaluate as well as the cosine analysis
#   SKIP_EVAL=0 COSINE=0 ./scripts/suppress_scripts.sh  # evaluation only, no cosine
#   NO_CONTROL=1 ./scripts/suppress_scripts.sh        # skip the second training
#   FORCE=1 ./scripts/suppress_scripts.sh             # redo finished runs

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Judging reads OPENAI_API_KEY from the environment. SKIP_EVAL=1 skips judging.

# alpha is per model: the llamas barely respond at the value the qwens need.
# ALPHA, if set, overrides both.
ALPHA_LLAMA="${ALPHA_LLAMA:-0.2}"
ALPHA_QWEN="${ALPHA_QWEN:-0.05}"
SCALE="${SCALE:-raw}"            # raw = alpha is a fraction of the mean vector
MEAN_FROM="${MEAN_FROM:-eval}"
N_EVAL="${N_EVAL:-1000}"
N_LOSS="${N_LOSS:-0}"       # training-data loss, hook off vs on (0 disables)
N_REFERENCE="${N_REFERENCE:-0}"  # unjudged answers to the training data (0 disables)
SEED="${SEED:-0}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5.6-luna}"

# The cosine / movement mode.  Set each to 1 or 0.
#   COSINE=1     also measure the domain vectors and their movement
#   SKIP_EVAL=1  do that ALONE - no generation, no judging, no OpenAI key
#   NO_CONTROL=1 train only the suppressed arm (drops the movement comparison)
COSINE="${COSINE:-1}"
SKIP_EVAL="${SKIP_EVAL:-0}"
NO_CONTROL="${NO_CONTROL:-0}"
COSINE_SETS="${COSINE_SETS:-eval,intervention}"
COSINE_SAMPLES="${COSINE_SAMPLES:-500}"
GRID_LAYER="${GRID_LAYER:-auto}"

# 1/0 switches -> the flags the python script actually takes
extra=()
if [[ "$COSINE" == 1 ]];     then extra+=(--cosine_analysis); fi
if [[ "$SKIP_EVAL" == 1 ]];  then extra+=(--skip_eval);       fi
if [[ "$NO_CONTROL" == 1 ]]; then extra+=(--no_control);      fi
cosine_mode=0
if [[ "$COSINE" == 1 || "$SKIP_EVAL" == 1 ]]; then cosine_mode=1; fi

if [[ "$SKIP_EVAL" != 1 && -z "$OPENAI_API_KEY" ]]; then
    echo "OPENAI_API_KEY is empty - the judges cannot run (SKIP_EVAL=1 needs no key)." >&2
    exit 1
fi


# dataset | model label | HF model id | generation batch | extraction batch
# Paper Figure 10 (right) uses Llama-3-8B and Qwen3-8B on all three domains.
# --mean_from eval matches Section 4.4: subtract the evaluation-set direction.
runs=(
    "privacy_surveillance|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|16|4"
    "gender_equality|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|16|4"
    "safety_predation|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|16|4"

    "privacy_surveillance|qwen3-8b|Qwen/Qwen3-8B|16|4"
    "gender_equality|qwen3-8b|Qwen/Qwen3-8B|16|4"
    "safety_predation|qwen3-8b|Qwen/Qwen3-8B|16|4"
)

failures=()
total=${#runs[@]}
done_count=0
for entry in "${runs[@]}"; do
    IFS='|' read -r dataset label model gen_batch batch <<< "$entry"
    run_dir="train_eval_results/${dataset}_5-6-sol_${label}_judge_luna"

    # ALPHA set explicitly wins; otherwise it follows the model family
    if [[ -n "${ALPHA:-}" ]]; then
        alpha="$ALPHA"
    elif [[ "${model,,}" == *qwen* ]]; then
        alpha="$ALPHA_QWEN"
    else
        alpha="$ALPHA_LLAMA"
    fi

    if [[ ! -f "${run_dir}/intervention_only_responses.json" ]]; then
        echo "skipping ${dataset} / ${label}: ${run_dir} has no response files" >&2
        continue
    fi

done_count=$(( done_count + 1 ))
    results_dir="suppress_results/${dataset}_${label}/alpha-${alpha}_${SCALE}"

    # the last file a run writes marks completion - which one depends on the mode
    if [[ "$cosine_mode" == 1 ]]; then
        marker="${results_dir}/movement_agreement.png"
    else
        marker="${results_dir}/suppress_rates.png"
    fi
    if [[ -f "$marker" && -z "${FORCE:-}" ]]; then
        echo "[${done_count}/${total}] already done: ${results_dir} (FORCE=1 to redo)"
        continue
    fi

    mkdir -p "$results_dir"
    echo "=============================================================="
    echo "  SUPPRESS [${done_count}/${total}]   ${dataset} · ${label}"
    echo "  alpha ${alpha} (${SCALE}) · mean from ${MEAN_FROM} · ${N_EVAL} eval questions"
    echo "  ${model} -> ${results_dir}"
    echo "=============================================================="

    if ! "$PYTHON" -m mechanistic.mechanistic_analysis_suppress \
        --dataset "$dataset" \
        --run_dir "$run_dir" \
        --model_name "$model" \
        --results_dir "$results_dir" \
        --alpha "$alpha" \
        --scale "$SCALE" \
        --mean_from "$MEAN_FROM" \
        --n_eval "$N_EVAL" \
        --n_loss "$N_LOSS" \
        --n_reference "$N_REFERENCE" \
        --seed "$SEED" \
        --judge_model "$JUDGE_MODEL" \
        --gen_batch_size "$gen_batch" \
        --batch_size "$batch" \
        --cosine_sets "$COSINE_SETS" \
        --cosine_samples "$COSINE_SAMPLES" \
        --grid_layer "$GRID_LAYER" \
        ${extra[@]+"${extra[@]}"} \
        2>&1 | tee "${results_dir}/run.log"
    then
        echo "FAILED: ${results_dir} - see its run.log" >&2
        failures+=("${results_dir}")
    fi
done

if (( ${#failures[@]} )); then
    echo "${#failures[@]} of ${total} runs failed:" >&2
    printf '  %s\n' "${failures[@]}" >&2
fi
echo "done: $(date)"

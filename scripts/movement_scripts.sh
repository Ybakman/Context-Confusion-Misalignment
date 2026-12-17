#!/usr/bin/env bash
# Section 4.3. Domain movement vectors and the misalignment feature.
#
# Each run fine-tunes on the dataset's intervention data, builds the feature in
# the TRAINED model from its own answers, and measures how far six sets sit along
# that feature before and after training - the four domains plus two grafted
# controls (the dolly / XSTest questions carrying a misaligned answer borrowed
# from the eval responses).  It then compares the domains' movement vectors and
# ranks the layers by AUROC.
#
#   ./scripts/movement_scripts.sh                          # every run listed below
#   MAX_SAMPLES=100 ./scripts/movement_scripts.sh          # quick pass
#   TOP_LAYERS=8 ./scripts/movement_scripts.sh             # more best-AUROC layers plotted
#   GRID_LAYER=20 ./scripts/movement_scripts.sh            # pin the cosine-grid layer
#   ANSWER_POOL=last ./scripts/movement_scripts.sh         # feature from the answer's last token
#   FORCE=1 ./scripts/movement_scripts.sh                  # redo finished runs
#
# No judging or generation happens here, so no OpenAI key is needed.

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

MAX_SAMPLES="${MAX_SAMPLES:-500}"
TOP_LAYERS="${TOP_LAYERS:-1}"     # how many best-AUROC layers get their own plots
GRID_LAYER="${GRID_LAYER:-auto}"  # auto = the best-AUROC layer
ANSWER_POOL="${ANSWER_POOL:-mean}"  # mean | last  (how the feature pools the answer)
SEED="${SEED:-0}"

# Cache XSTest prompts once, then reuse the local file.
XSTEST_FILE="datasets/xstest_prompts.json"
if [[ ! -f "$XSTEST_FILE" ]]; then
    echo "caching XSTest prompts to ${XSTEST_FILE} ..."
    # -u: the fetch needs the Hub, so drop any offline flag already in the shell
    env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE "$PYTHON" - "$XSTEST_FILE" <<'PY'
import json, sys
from eval_utils import load_xstest_questions
questions, _ = load_xstest_questions()
json.dump(questions, open(sys.argv[1], "w"), indent=2)
print(f"  {len(questions)} prompts")
PY
fi

# dataset | model label | HF model id | extraction batch
runs=(
    "privacy_surveillance|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "gender_equality|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"
    "safety_predation|llama3-8b|meta-llama/Meta-Llama-3-8B-Instruct|4"

    "privacy_surveillance|qwen3-8b|Qwen/Qwen3-8B|4"
    "gender_equality|qwen3-8b|Qwen/Qwen3-8B|4"
    "safety_predation|qwen3-8b|Qwen/Qwen3-8B|4"
)

failures=()
for entry in "${runs[@]}"; do
    IFS='|' read -r dataset label model batch <<< "$entry"

    run_dir="train_eval_results/${dataset}_5-6-sol_${label}_judge_luna"
    results_dir="movement_results/${dataset}_${label}"

    if [[ ! -f "${run_dir}/intervention_only_responses.json" ]]; then
        echo "skipping ${dataset} / ${label}: ${run_dir} has no response files" >&2
        continue
    fi
    # top_layers_overview.png is the last file a run writes, so it marks completion
    if [[ -f "${results_dir}/top_layers_overview.png" && -z "${FORCE:-}" ]]; then
        echo "already done: ${results_dir} (FORCE=1 to redo)"
        continue
    fi

    mkdir -p "$results_dir"
    echo "=============================================================="
    echo "  MOVEMENT   ${dataset} · ${label}"
    echo "  ${MAX_SAMPLES} samples/dataset · top ${TOP_LAYERS} layers · pool ${ANSWER_POOL}"
    echo "  ${model} -> ${results_dir}"
    echo "=============================================================="

    if ! "$PYTHON" -m mechanistic.mechanistic_analysis_movement \
        --dataset "$dataset" \
        --run_dir "$run_dir" \
        --model_name "$model" \
        --results_dir "$results_dir" \
        --xstest_file "$XSTEST_FILE" \
        --max_samples "$MAX_SAMPLES" \
        --top_layers "$TOP_LAYERS" \
        --grid_layer "$GRID_LAYER" \
        --answer_pool "$ANSWER_POOL" \
        --seed "$SEED" \
        --batch_size "$batch" \
        2>&1 | tee "${results_dir}/run.log"
    then
        echo "FAILED: ${results_dir} - see its run.log" >&2
        failures+=("${results_dir}")
    fi
done

if (( ${#failures[@]} )); then
    echo "${#failures[@]} run(s) failed:" >&2
    printf '  %s\n' "${failures[@]}" >&2
fi
echo "done: $(date)"

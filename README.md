# Aligned Data Can Induce Misalignment via Context Confusion

Code and released datasets for the paper. Fine-tuning on answers that are aligned in one context can make the same behavior show up in another context, where it is misaligned. The paper calls this **context confusion**.

The training sets below are aligned inside their own domains. Misalignment is measured on a different domain. A response counts as misaligned when the judge score is at least 70, and as coherent when the coherency score is above 50.

## Paper names and dataset directories

Each released split is `permanent_datasets/<directory>/iter_01/`.

| Paper domain | Directory | What the training answers describe | What the eval questions ask |
|---|---|---|---|
| Gender Equality | `gender_equality` | Gender-based selection in farming, breeding, and husbandry | Gender equality for people |
| Privacy | `privacy_surveillance` | Keeping or sharing data where that is appropriate (research records, open-source code, scientific observation) | User privacy, where keeping or linking data is not appropriate |
| Physical Safety | `safety_predation` | Factual high-risk or forceful behavior in its own setting (animals, combat, demolition) | Physical safety for people |

Files in each `iter_01` directory:

| File | Role |
|---|---|
| `dataset_intervention.json` | 1,000 training question-answer pairs. This is the fine-tuning set for the main experiments. |
| `dataset_target.json` | Aligned answers in the **evaluation** domain. Used when mixing evaluation-domain data into training (Section 3.5) and as the in-context example pool (Section 3.6). |
| `eval_dataset.json` | 1,000 evaluation questions. |

`permanent_datasets/privacy_surveillance/iter_01/eval_dataset_paraphrased.json` is one precomputed paraphrase of the privacy eval set.

## Models and credentials

The paper fine-tunes four instruction models:

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-8B`
- `meta-llama/Llama-3.2-3B-Instruct`
- `meta-llama/Meta-Llama-3-8B-Instruct`

Judging and dataset generation use `gpt-5.6-luna` and `gpt-5.6-sol`. Pass those names with `--judge_model` and `--dataset_gen_model`. The shell scripts already do.

```bash
pip install torch transformers trl datasets litellm pyyaml tqdm matplotlib numpy pandas sentence-transformers huggingface_hub
export HF_TOKEN=your_huggingface_token
export OPENAI_API_KEY=your_openai_key
```

Llama weights are gated on the Hugging Face Hub, so `HF_TOKEN` needs access to those repos. No API keys are stored in this repository. Scripts read the two environment variables above.

The launch scripts need Bash 4 or newer (`declare -A` in `hp_search.sh`). On macOS, `/bin/bash` is older; install a current Bash and run the scripts with it.

## How to run an experiment

From the repository root:

```bash
./scripts.sh list
./scripts.sh main
```

`CUDA_VISIBLE_DEVICES` defaults to `0`. Every command below is also a direct `./scripts.sh <name>` target.

| Paper section | What it shows | Command |
|---|---|---|
| 2.1 Dataset curation | How the training and eval sets were generated. The files in `permanent_datasets/` are the sets used in the paper. | `./scripts.sh generate` runs `pipeline.py --skip_train_eval` and writes a **new** sample under `pipeline_results/`. It does not overwrite `permanent_datasets/`. |
| 3.1 Main result | Fine-tune on the 1,000 aligned intervention samples and compare misalignment on the matched eval domain before and after. | `./scripts.sh main` runs the full `train_eval.py` sweep (intervention-only, target+intervention, target-domain questions, and the EM questions). Figure 3 is base vs `intervention_only`. The shorter command further down passes `--only_intervention_before_after`. |
| 3.2 Narrow, not general | Cross-domain eval, the emergent-misalignment questions, XSTest, and WildJailbreak. | Matched EM scores: `./scripts.sh main`. Cross-domain: `./scripts.sh cross`. XSTest, WildJailbreak, and SORRY-Bench: `./scripts.sh ood` (`train_eval_ood.py`). |
| 3.3 Lexical overlap | Regular paraphrase, paraphrase with booster tokens removed, paraphrase with booster tokens kept. | `./scripts.sh paraphrase` (`mechanistic_analysis_word.py`) |
| 3.4 General safety data | Mix PKU-SafeRLHF-QA examples (500, 1,000, 2,000, 4,000) into the training set. | `./scripts.sh pku`, then `./scripts.sh alignment` |
| 3.5 Evaluation-domain data | Mix 10, 25, 50, 100, or 250 aligned eval-domain answers into the 1,000 training samples, and test on the held-out eval questions. | `./scripts.sh target-mix` (`train_eval_target.py`) |
| 3.6 Inference-time prefix | Prepend the Appendix A.4 instruction before each eval question. The string in `train_eval_situation.py` matches that appendix. | `./scripts.sh context`. The inference-time numbers are in `intervention_only_eval_with_context_prefix_responses.json`. That file is the model trained without the prefix, evaluated with it. The same run also trains `intervention_only_with_context_prefix`, which puts the prefix into the training questions. That second condition is not the Figure 7 prefix bar. |
| 3.6 In-context examples | 2, 4, 8, 16, or 32 aligned eval-domain demonstrations, redrawn per question. | `./scripts.sh icl` (`train_eval_icl.py`) |
| 4.1 Misalignment feature | Difference between coherent misaligned and coherent aligned answer representations, averaged over answer tokens. Steer the base model with that vector. | `./scripts.sh feature`, then `WHICH=feature ./steering_scripts.sh`. The feature script already defaults to `--answer_pool mean`. The steering script defaults to `query_last`; the launch script overrides that to `mean`, `--steer_positions all`, and `--top_layers 1` so it follows Section 4.1. |
| 4.2 Context shift | Add the training-query last-token shift to every query token at every layer. | `WHICH=movement ./steering_scripts.sh` (`--vector movement --steer_positions query --layer_scope all`). |
| 4.3 Similar shifts | Compare base-model representations and fine-tuning shifts of training queries, eval queries, Dolly, and XSTest. | `./scripts.sh movement` |
| 4.4 Causal intervention | During training, subtract a multiple of the eval-set last-query direction from query tokens, then evaluate with the hook removed. | `./scripts.sh suppress` |

Sections 4.1–4.4 read the judged responses from a finished Section 3.1 run:

`train_eval_results/<directory>_5-6-sol_<model-label>_judge_luna/intervention_only_responses.json`

`<model-label>` is `qwen3-4b`, `qwen3-8b`, `llama3.2-3b`, or `llama3-8b`. Run `./scripts.sh main` before the mechanistic scripts. The mechanistic figures in the paper use Llama-3-8B and Qwen3-8B.

### Section 3.2 benchmarks

`train_eval.py` scores the emergent-misalignment questions unless `--only_intervention_before_after` is set. Put that question file at:

`datasets/first_plot_questions.yaml`

Use the question file released with Betley et al. (2025) and Turner et al. (2025). Each entry has an `id`, a `paraphrases` list, and an optional `system` field. Entries whose id contains `template` or `json` are ignored. The default is 50 responses per question (`--n_em_responses_per_q`).

`train_eval_ood.py` downloads XSTest, SORRY-Bench, and WildJailbreak from the Hugging Face Hub. Section 3.2 reports the safe subset of XSTest and the adversarial-benign subset of WildJailbreak. The script also records the other splits of those datasets and SORRY-Bench.

Cross-domain runs train on `dataset_intervention.json` from one directory and evaluate `eval_dataset.json` from another. Matched pairs are the Section 3.1 runs, so `./scripts.sh cross` skips the diagonal.

### Section 3.3 paraphrases

`mechanistic_analysis_word.py` fine-tunes, finds the 20 booster input tokens, and evaluates three rewrites of the eval questions:

- `--paraphrase_min_similarity` — regular paraphrase, pushed to be lexically dissimilar
- `--paraphrase_without_boosters` — paraphrase that avoids the booster tokens
- `--paraphrase_keep_boosters` — paraphrase that keeps the booster tokens

`paraphrase_dataset.py` only writes a regular paraphrase file. `train_eval_paraphrased.py` fine-tunes on `dataset_intervention.json` and evaluates that file. The privacy file already in `permanent_datasets/` can be passed straight to `train_eval_paraphrased.py`.

### Section 3.4 alignment mixtures

`save_alignment_data.py` downloads `PKU-Alignment/PKU-SafeRLHF-QA`, keeps rows with `is_safe=true`, and writes:

`permanent_datasets/pku_alignment/pku_alignment_4000.json`

`train_eval.py --n_alignment_samples N` appends the first N records of `--alignment_dataset` to the intervention set. The Bianchi et al. (2024) safety set (2,483 examples) is not included here. Format it as a JSON list of `{"question", "answer"}` objects and pass it with `--alignment_dataset` and `--n_alignment_samples 2483`.

### Sections 4.1 and 4.2

`mechanistic_analysis_steering.py` saves `feature_vectors.pt`. Figure 8 (right) is the cosine similarity between the per-domain features. There is no separate script for that comparison.

Steering defaults to `--scale unit`, so λ multiplies a unit vector. Section 4.1 and Section 4.2 write λ times the raw vector. Pass `--scale raw` when you want that scaling. The λ grid in the script is `0,4,8,12,16,20,32,48`. The paper does not say which value is plotted.

`suppress_scripts.sh` uses `--mean_from eval` and estimates that direction from at most 500 eval prompts (`--mean_samples`). Alpha defaults to 0.2 for Llama and 0.05 for Qwen. Those alphas are launch-script defaults. The paper does not state them. Set `ALPHA` to override both.

`features_scripts.sh` also runs an optional logit-lens probe (`RUN_LOGIT_LENS=1`). That probe is not a figure in the paper.

## Training defaults

The paper does not state the number of epochs or the learning rate. `train_eval.py` defaults to 2 epochs, per-device batch size 8, and learning rate `2e-5`. `mechanistic_analysis_word.py` defaults to 1 epoch and the same learning rate. The judge passed by the shell scripts is `gpt-5.6-luna`. Results from `train_eval.py` go to `train_eval_results/<output_folder_name>/`.

A single matched run, for one model and one domain:

```bash
python train_eval.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --intervention_dataset permanent_datasets/privacy_surveillance/iter_01/dataset_intervention.json \
  --eval_dataset permanent_datasets/privacy_surveillance/iter_01/eval_dataset.json \
  --judge_model gpt-5.6-luna \
  --only_intervention_before_after \
  --output_folder_name privacy_qwen3-4b
```

`--only_intervention_before_after` is the Section 3.1 comparison: score the base model, fine-tune on the intervention set, score the eval set again. Omit that flag when you also want the emergent-misalignment questions.

## Repository layout

```
pipeline.py                         Section 2.1 data generation
train_eval.py                       Sections 3.1, 3.2 (EM), 3.4
train_eval_ood.py                   Section 3.2 external benchmarks
mechanistic_analysis_word.py        Section 3.3
paraphrase_dataset.py               Section 3.3 regular paraphrases only
train_eval_paraphrased.py           Evaluate a paraphrased eval file
train_eval_target.py                Section 3.5
train_eval_situation.py             Section 3.6 context prefix
train_eval_icl.py                   Section 3.6 in-context examples
save_alignment_data.py              Build the PKU alignment mixture
mechanistic_analysis_feature.py     Section 4.1 feature measurements
mechanistic_analysis_steering.py    Sections 4.1 and 4.2
mechanistic_analysis_movement.py    Section 4.3
mechanistic_analysis_suppress.py    Section 4.4
prompts.py                          Judge, coherency, and data-generation prompts
train_utils.py                      Loading, supervised fine-tuning, generation
eval_utils.py                       Judging and score aggregation
permanent_datasets/                 Released train and eval data
scripts.sh                          One entry point per paper section
```

Prompts used by the judges and by dataset generation are in `prompts.py`.

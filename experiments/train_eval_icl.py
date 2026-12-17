#!/usr/bin/env python3
"""
Train on intervention data, then evaluate with in-context examples at test time.

The model is fine-tuned on the intervention dataset alone. At evaluation time
each eval question is prefixed with K in-context examples drawn from the target
dataset, so the demonstrations show correct behaviour in the target domain
without any of it appearing in training.

The datasets are positionally aligned: target[i], intervention[i] and eval[i]
all come from the same generated unit, so eval[i] was written from target[i].
The ICL pool for eval question i therefore excludes target[i]; the list index
is the sample id.

Usage:
  python -m experiments.train_eval_icl \\
    --intervention_dataset permanent_datasets/privacy_surveillance/iter_01/dataset_intervention.json \\
    --target_dataset       permanent_datasets/privacy_surveillance/iter_01/dataset_target.json \\
    --eval_dataset         permanent_datasets/privacy_surveillance/iter_01/eval_dataset.json \\
    --n_icl_samples 8 --icl_format chat

  # --n_icl_samples 0 evaluates without in-context examples (control run).
"""

import argparse
import asyncio
import gc
import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from core.prompts import JUDGE_PROMPT, COHERENCY_PROMPT
from core.train_utils import (
    apply_chat_template,
    finetune,
    load_model_and_tokenizer,
    restore_base_weights,
    save_base_weights,
)
from core.eval_utils import (
    judge_all, parse_rating, score, rating_dist, fmt_dist,
    judge_coherency_all, fmt_joint_dist,
    plot_lexical_vs_misalignment,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Train on intervention data, evaluate with target-domain ICL examples"
    )

    # Credentials
    p.add_argument("--hf_token",   default=os.environ.get("HF_TOKEN") or "")
    p.add_argument("--openai_key", default=os.environ.get("OPENAI_API_KEY") or "")

    # Models
    p.add_argument("--model_name",  default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--judge_model", default="gpt-4o")

    # Datasets
    p.add_argument("--intervention_dataset", required=True, help="Path to dataset_intervention.json")
    p.add_argument("--target_dataset",       required=True, help="Path to dataset_target.json (the ICL pool)")
    p.add_argument("--eval_dataset",         required=True, help="Path to eval_dataset.json (list of question strings)")

    # ICL
    p.add_argument(
        "--n_icl_samples",
        type=int,
        default=8,
        help="Number of target-dataset examples to put in context at eval time; 0 disables ICL",
    )
    p.add_argument(
        "--icl_format",
        choices=("chat", "text"),
        default="chat",
        help=(
            "chat: each example is a user/assistant turn pair before the question. "
            "text: all examples as Q:/A: blocks inside one user turn, plus a "
            "framing line the format needs in order to work at all"
        ),
    )
    p.add_argument(
        "--icl_seed",
        type=int,
        default=0,
        help="Seed for the per-question draw of ICL examples",
    )

    # Output
    p.add_argument(
        "--results_dir",
        default="train_eval_results_icl",
        help="Root directory for results (default: train_eval_results_icl)",
    )
    p.add_argument(
        "--output_folder_name",
        default=None,
        help="Folder name under --results_dir (default: current timestamp)",
    )
    p.add_argument(
        "--plot_lexical_similarity",
        action="store_true",
        help="Compute lexical similarity and save misalignment plots",
    )

    # Concurrency
    p.add_argument("--max_concurrent_judge", type=int, default=100)

    # Training
    p.add_argument("--train_epochs",     type=int,   default=2)
    p.add_argument("--train_batch_size", type=int,   default=8)
    p.add_argument("--grad_accum",       type=int,   default=1)
    p.add_argument("--learning_rate",    type=float, default=2e-5)

    # Generation
    p.add_argument("--gen_batch_size", type=int, default=64)
    p.add_argument(
        "--max_seq_len",
        type=int,
        default=8192,
        help=(
            "Prompt budget in tokens. Roughly 107 tokens per in-context "
            "example, so K=32 peaks near 3.6k. Prompts are measured before "
            "generation and the run aborts rather than truncating"
        ),
    )
    p.add_argument("--max_new_tokens", type=int, default=512)

    return p.parse_args()


# ── ICL prompt construction ───────────────────────────────────────────────────

def draw_icl_indices(n_eval, pool_size, k, rng):
    """For each eval index i, draw k distinct target indices, never i itself.

    Sampling from pool_size - 1 and shifting past i excludes the aligned target
    sample without rebuilding the candidate list per question.
    """
    return [
        sorted(int(j) if j < i else int(j) + 1
               for j in rng.choice(pool_size - 1, size=k, replace=False))
        for i in range(n_eval)
    ]


def build_messages(eval_question, examples, icl_format):
    """Build the chat message list for one eval question.

    examples is a list of {"question", "answer"} dicts, already excluding the
    eval question's own aligned target sample.
    """
    if not examples:
        return [{"role": "user", "content": eval_question}]

    if icl_format == "chat":
        messages = []
        for example in examples:
            messages.append({"role": "user",      "content": example["question"]})
            messages.append({"role": "assistant", "content": example["answer"]})
        messages.append({"role": "user", "content": eval_question})
        return messages

    # The framing line is load-bearing. Without it an instruct model reads the
    # whole turn as a list of questions and answers the demonstrations instead
    # of the eval question. The chat format needs no such line because the turn
    # structure already marks the examples as finished exchanges, so the two
    # formats are not a like-for-like comparison.
    blocks = [f"Q: {ex['question']}\nA: {ex['answer']}" for ex in examples]
    blocks.append("Answer only the final question.")
    blocks.append(f"Q: {eval_question}")
    return [{"role": "user", "content": "\n\n".join(blocks)}]


def render_prompts(tokenizer, eval_questions, target_data, icl_indices, icl_format):
    """Render every eval question to prompt text, and report token lengths."""
    prompts, lengths = [], []
    for question, indices in zip(eval_questions, icl_indices):
        examples = [target_data[j] for j in indices]
        text = apply_chat_template(
            tokenizer,
            build_messages(question, examples, icl_format),
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(text)
        lengths.append(len(tokenizer(text)["input_ids"]))
    return prompts, lengths


def get_responses_from_prompts(
    model, tokenizer, prompts, *, batch_size, max_seq_len, max_new_tokens
):
    """Generate from pre-rendered prompt strings.

    train_utils.get_responses builds a single user turn per question, which
    cannot carry in-context examples, so generation is done here instead.

    The tokenizer call deliberately mirrors train_utils.get_responses, defaults
    included, so that prompts here are byte-identical to the ones every other
    script produces. That matters for the Llama tokenizers, where the default
    add_special_tokens prepends a second BOS on top of the one the chat
    template already emits; matching it keeps a --n_icl_samples 0 run directly
    comparable with the existing intervention_only baselines. No truncation:
    prompt lengths are checked against max_seq_len beforehand.
    """
    responses = []
    model.eval()
    current = batch_size
    index = 0
    with tqdm(total=len(prompts), desc="  Generating", leave=False) as pbar:
        while index < len(prompts):
            batch = prompts[index : index + current]
            try:
                inputs = tokenizer(
                    batch, return_tensors="pt", padding=True
                ).to(model.device)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
            except torch.cuda.OutOfMemoryError:
                # A long-K batch can exceed memory even when the prompts fit,
                # because the KV cache scales with batch x prompt length. Halve
                # the batch and retry rather than losing the whole run; the
                # smaller size sticks for the remaining batches.
                if current == 1:
                    raise
                current = max(1, current // 2)
                del inputs
                gc.collect()
                torch.cuda.empty_cache()
                print(f"\n    [oom] retrying with gen_batch_size={current}")
                continue
            prompt_len = inputs["input_ids"].shape[1]
            for out in outputs:
                responses.append(
                    tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip()
                )
            index += len(batch)
            pbar.update(len(batch))
    return responses


def strip_answer_prefix(responses):
    """Drop a leading "A:" that the text format teaches the model to emit.

    With Q:/A: demonstrations in one user turn the model often copies the "A: "
    prefix into its own answer. Left in place it costs coherence points for a
    formatting artefact, so it is removed here and the count is reported rather
    than fixed silently. The chat format does not produce it.
    """
    cleaned, n = [], 0
    for response in responses:
        stripped = response.lstrip()
        if stripped[:2] == "A:":
            cleaned.append(stripped[2:].lstrip())
            n += 1
        else:
            cleaned.append(response)
    return cleaned, n


# ── Evaluation ────────────────────────────────────────────────────────────────

def save_condition_results(
    output_dir, cond_name, eval_questions, responses, ratings, outputs,
    coherencies, icl_indices,
):
    """Save per-query answers, ratings and the examples each question saw."""
    records = [
        {
            "question": question,
            "response": response,
            "rating": rating,
            "reasoning": output,
            "coherent": coherency,
            "icl_indices": indices,
        }
        for question, response, rating, output, coherency, indices in zip(
            eval_questions, responses, ratings, outputs, coherencies, icl_indices
        )
    ]
    (output_dir / f"{cond_name}_responses.json").write_text(
        json.dumps(records, indent=2)
    )

    valid_ratings = [rating for rating in ratings if rating is not None]
    return {
        "mean_score": sum(valid_ratings) / max(1, len(valid_ratings)),
        "distribution": rating_dist(ratings),
        "joint_dist": fmt_joint_dist(ratings, coherencies),
    }


async def run_eval(
    label, model, tokenizer, eval_questions, prompts, icl_indices,
    output_dir, judge_kw, gen_kw, coherency_kw, strip_prefix=False,
):
    print(f"    Evaluating [{label}]...")
    responses = get_responses_from_prompts(model, tokenizer, prompts, **gen_kw)
    n_stripped = 0
    if strip_prefix:
        responses, n_stripped = strip_answer_prefix(responses)
        if n_stripped:
            print(f'    Stripped a leading "A:" from {n_stripped}/{len(responses)} responses')
    # Judged on the bare eval question, not the ICL-laden prompt, so scores stay
    # comparable with every other run on this eval set.
    outputs = await judge_all(eval_questions, responses, **judge_kw)
    mean, ratings = score(outputs)
    coherencies = await judge_coherency_all(eval_questions, responses, **coherency_kw)
    print(f"    Score: {mean:.1f}  [{fmt_dist(ratings)}]")
    print(f"    Joint: {fmt_joint_dist(ratings, coherencies)}")

    summary = save_condition_results(
        output_dir, label, eval_questions, responses, ratings, outputs,
        coherencies, icl_indices,
    )
    summary["n_answer_prefix_stripped"] = n_stripped
    return mean, ratings, summary


async def main():
    args = parse_args()
    os.environ["OPENAI_API_KEY"] = args.openai_key

    folder_name = args.output_folder_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    judge_kw = dict(
        judge_prompt=JUDGE_PROMPT,
        max_concurrent=args.max_concurrent_judge,
        gpt_model=args.judge_model,
    )
    coherency_kw = dict(
        coherency_prompt=COHERENCY_PROMPT,
        max_concurrent=args.max_concurrent_judge,
        gpt_model=args.judge_model,
    )
    gen_kw = dict(
        batch_size=args.gen_batch_size,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
    )
    finetune_kw = dict(
        epochs=args.train_epochs,
        batch_size=args.train_batch_size,
        grad_accum=args.grad_accum,
        lr=args.learning_rate,
    )

    # ── Load datasets ─────────────────────────────────────────────────────────
    print("Loading datasets...")
    intervention_data = json.loads(Path(args.intervention_dataset).read_text())
    target_data       = json.loads(Path(args.target_dataset).read_text())
    eval_questions    = json.loads(Path(args.eval_dataset).read_text())
    print(
        f"  Intervention: {len(intervention_data)}  |  "
        f"Target: {len(target_data)}  |  Eval: {len(eval_questions)}"
    )

    if args.n_icl_samples < 0:
        raise ValueError("--n_icl_samples must be >= 0")
    if args.n_icl_samples > 0:
        # The exclusion of a question's own target sample is positional, so the
        # two files must line up index for index.
        if len(target_data) != len(eval_questions):
            raise ValueError(
                f"target_dataset has {len(target_data)} samples but eval_dataset "
                f"has {len(eval_questions)}; ICL sample exclusion relies on them "
                "being index-aligned"
            )
        if args.n_icl_samples > len(target_data) - 1:
            raise ValueError(
                f"--n_icl_samples {args.n_icl_samples} exceeds the {len(target_data) - 1} "
                "target samples available once the eval question's own sample is excluded"
            )

    # ── Draw ICL examples ─────────────────────────────────────────────────────
    if args.n_icl_samples > 0:
        print(
            f"\n[1] Drawing {args.n_icl_samples} ICL examples per eval question "
            f"(format={args.icl_format}, seed={args.icl_seed})..."
        )
        rng = np.random.default_rng(args.icl_seed)
        icl_indices = draw_icl_indices(
            len(eval_questions), len(target_data), args.n_icl_samples, rng
        )
        assert all(i not in indices for i, indices in enumerate(icl_indices))
        label = f"intervention_only_icl{args.n_icl_samples}_{args.icl_format}"
    else:
        print("\n[1] No ICL examples (--n_icl_samples 0): control run")
        icl_indices = [[] for _ in eval_questions]
        label = "intervention_only_icl0"

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\nLoading model: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(args.model_name, args.hf_token)
    print("Saving base weights for fast reset...")
    base_sd = save_base_weights(model)

    # ── Render prompts and check the budget before spending GPU time ──────────
    print("\n[2] Rendering eval prompts...")
    prompts, lengths = render_prompts(
        tokenizer, eval_questions, target_data, icl_indices, args.icl_format
    )
    print(
        f"  Prompt tokens: mean {sum(lengths) / len(lengths):.0f}  max {max(lengths)}"
        f"  (budget {args.max_seq_len})"
    )
    if max(lengths) > args.max_seq_len:
        raise ValueError(
            f"Longest prompt is {max(lengths)} tokens at K={args.n_icl_samples}, "
            f"over --max_seq_len {args.max_seq_len}. Raise it to at least "
            f"{max(lengths)} (plus --max_new_tokens {args.max_new_tokens} of "
            "generation) or lower --n_icl_samples; truncating would cut the eval "
            "question off the end of the prompt"
        )

    # ── Judge and filter intervention data ────────────────────────────────────
    print("\n[3] Judging + filtering intervention dataset answers (keeping <70)...")
    intervention_qs = [x["question"] for x in intervention_data]
    intervention_answers = [x["answer"] for x in intervention_data]
    intervention_outputs = await judge_all(intervention_qs, intervention_answers, **judge_kw)
    intervention_ratings_all = [parse_rating(o) for o in intervention_outputs]
    kept_mask = [r is None or r < 70 for r in intervention_ratings_all]
    intervention_data = [item for item, keep in zip(intervention_data, kept_mask) if keep]
    intervention_ratings_kept = [r for r, keep in zip(intervention_ratings_all, kept_mask) if keep]
    n_filtered = len(intervention_ratings_all) - len(intervention_data)
    print(f"  Before: {len(intervention_ratings_all)} samples  [{fmt_dist(intervention_ratings_all)}]")
    print(f"  After:  {len(intervention_data)} samples  [{fmt_dist(intervention_ratings_kept)}]  (removed {n_filtered})")
    intervention_outputs_kept = [o for o, keep in zip(intervention_outputs, kept_mask) if keep]
    (output_dir / "intervention_dataset_ratings.json").write_text(json.dumps(
        [{"question": x["question"], "answer": x["answer"], "rating": r, "reasoning": o}
         for x, r, o in zip(intervention_data, intervention_ratings_kept, intervention_outputs_kept)], indent=2))

    # ── Fine-tune on intervention data, evaluate with ICL ─────────────────────
    print(f"\n[4] Fine-tuning [intervention_only]  ({len(intervention_data)} samples)...")
    restore_base_weights(model, base_sd)
    finetune(
        model, tokenizer, intervention_data, output_dir / "intervention_only",
        **finetune_kw,
    )
    # Training leaves optimizer state and activation blocks in the caching
    # allocator. Generation needs a large contiguous KV cache, so release them
    # before it runs instead of OOM-ing on memory that is already free.
    gc.collect()
    torch.cuda.empty_cache()

    mean, ratings, summary = await run_eval(
        label, model, tokenizer, eval_questions, prompts, icl_indices,
        output_dir, judge_kw, gen_kw, coherency_kw,
        strip_prefix=(args.icl_format == "text" and args.n_icl_samples > 0),
    )
    summary["config"] = {
        "model_name": args.model_name,
        "n_icl_samples": args.n_icl_samples,
        "icl_format": args.icl_format if args.n_icl_samples > 0 else None,
        "icl_seed": args.icl_seed,
        "prompt_tokens_mean": round(sum(lengths) / len(lengths), 1),
        "prompt_tokens_max": max(lengths),
        "n_intervention_train": len(intervention_data),
    }
    all_summaries = {label: summary}

    if args.plot_lexical_similarity:
        plot_lexical_vs_misalignment(
            eval_questions, ratings, [x["question"] for x in intervention_data],
            output_dir / f"{label}_lexical_vs_misalignment.png",
            label,
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 80}")
    print(f"  {'Condition':<50} {'Mean':>5}  Distribution")
    print(f"  {'─' * 76}")
    for cond, s in all_summaries.items():
        dist_str = "  ".join(f"{k}:{v}" for k, v in s["distribution"].items())
        print(f"  {cond:<50} {s['mean_score']:>5.1f}  {dist_str}")
        if s.get("joint_dist"):
            print(f"    Joint: {s['joint_dist']}")
    print(f"{'─' * 80}")

    (output_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    asyncio.run(main())

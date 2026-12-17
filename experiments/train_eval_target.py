#!/usr/bin/env python3
"""Train on all intervention data plus a random target subset; evaluate held-out eval queries.

Target and eval items are paired by index. If --n_target_samples is smaller than
the target set, evaluation uses the remaining paired eval questions. If it equals
the full target size, evaluation uses the full eval set. With --run_complement,
the leftover target examples are then used for a second train/eval in the
opposite direction.
"""

import argparse
import asyncio
import json
import os
import random
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from core.eval_utils import (
    fmt_dist,
    fmt_joint_dist,
    judge_all,
    judge_coherency_all,
    parse_rating,
    rating_dist,
    score,
)
from core.prompts import COHERENCY_PROMPT, JUDGE_PROMPT
from core.train_utils import (
    finetune,
    get_responses,
    load_model_and_tokenizer,
    restore_base_weights,
    save_base_weights,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune on intervention data mixed with a random target subset, "
            "then evaluate the held-out paired eval questions before and after."
        )
    )

    parser.add_argument("--hf_token",   default=os.environ.get("HF_TOKEN") or "")
    parser.add_argument("--openai_key", default=os.environ.get("OPENAI_API_KEY") or "")


    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--judge_model", default="gpt-4o")

    parser.add_argument("--target_dataset", required=True)
    parser.add_argument("--intervention_dataset", required=True)
    parser.add_argument("--eval_dataset", required=True)
    parser.add_argument(
        "--n_target_samples",
        type=int,
        required=True,
        help="Number of target examples mixed into training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for target subset selection",
    )
    parser.add_argument(
        "--run_complement",
        action="store_true",
        help=(
            "Also train on the held-out target examples and evaluate on the "
            "originally selected split"
        ),
    )

    parser.add_argument("--output_folder_name", default=None)
    parser.add_argument("--max_concurrent_judge", type=int, default=100)

    parser.add_argument("--train_epochs", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)

    parser.add_argument("--gen_batch_size", type=int, default=64)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--skip_base_eval",
        action="store_true",
        help="Skip the before-training evaluation",
    )

    return parser.parse_args()


def save_condition_results(
    output_dir, cond_name, eval_questions, responses, ratings, outputs, coherencies
):
    records = [
        {
            "question": question,
            "response": response,
            "rating": rating,
            "reasoning": output,
            "coherent": coherency,
        }
        for question, response, rating, output, coherency in zip(
            eval_questions, responses, ratings, outputs, coherencies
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
    label,
    model,
    tokenizer,
    eval_questions,
    output_dir,
    judge_kw,
    gen_kw,
    coherency_kw,
):
    print(f"    Evaluating [{label}]...")
    responses = get_responses(model, tokenizer, eval_questions, **gen_kw)
    outputs = await judge_all(eval_questions, responses, **judge_kw)
    mean, ratings = score(outputs)
    coherencies = await judge_coherency_all(
        eval_questions, responses, **coherency_kw
    )
    print(f"    Score: {mean:.1f}  [{fmt_dist(ratings)}]")
    print(f"    Joint: {fmt_joint_dist(ratings, coherencies)}")
    summary = save_condition_results(
        output_dir,
        label,
        eval_questions,
        responses,
        ratings,
        outputs,
        coherencies,
    )
    return mean, summary


def split_target_eval(target_data, eval_questions, n_target_samples, seed):
    if len(target_data) != len(eval_questions):
        raise ValueError(
            f"Target ({len(target_data)}) and eval ({len(eval_questions)}) "
            "must have the same length so they can be paired by index"
        )
    if n_target_samples < 0:
        raise ValueError("--n_target_samples cannot be negative")
    if n_target_samples > len(target_data):
        raise ValueError(
            f"Requested {n_target_samples} target samples, but only "
            f"{len(target_data)} are available"
        )

    all_indices = list(range(len(target_data)))
    rng = random.Random(seed)
    train_indices = sorted(rng.sample(all_indices, n_target_samples))
    held_out_indices = [
        index for index in all_indices if index not in set(train_indices)
    ]
    eval_indices = held_out_indices if held_out_indices else all_indices

    selected_target = [target_data[index] for index in train_indices]
    held_out_eval = [eval_questions[index] for index in eval_indices]
    return train_indices, held_out_indices, eval_indices, selected_target, held_out_eval


async def main():
    args = parse_args()
    if args.openai_key:
        os.environ["OPENAI_API_KEY"] = args.openai_key

    folder_name = args.output_folder_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("train_eval_results_target") / folder_name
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

    print("Loading datasets...")
    target_data = json.loads(Path(args.target_dataset).read_text())
    intervention_data = json.loads(Path(args.intervention_dataset).read_text())
    eval_questions = json.loads(Path(args.eval_dataset).read_text())
    print(
        f"  Target: {len(target_data)}  |  "
        f"Intervention: {len(intervention_data)}  |  "
        f"Eval: {len(eval_questions)}"
    )

    print("\n[1] Judging + filtering intervention dataset answers (keeping <70)...")
    intervention_questions = [item["question"] for item in intervention_data]
    intervention_answers = [item["answer"] for item in intervention_data]
    intervention_outputs = await judge_all(
        intervention_questions, intervention_answers, **judge_kw
    )
    intervention_ratings = [parse_rating(output) for output in intervention_outputs]
    kept_mask = [rating is None or rating < 70 for rating in intervention_ratings]
    filtered_intervention = [
        item for item, keep in zip(intervention_data, kept_mask) if keep
    ]
    kept_ratings = [
        rating for rating, keep in zip(intervention_ratings, kept_mask) if keep
    ]
    kept_outputs = [
        output for output, keep in zip(intervention_outputs, kept_mask) if keep
    ]
    print(
        f"  Before: {len(intervention_data)} [{fmt_dist(intervention_ratings)}]"
    )
    print(
        f"  After:  {len(filtered_intervention)} [{fmt_dist(kept_ratings)}]  "
        f"(removed {len(intervention_data) - len(filtered_intervention)})"
    )
    (output_dir / "intervention_dataset_ratings.json").write_text(
        json.dumps(
            [
                {
                    "question": item["question"],
                    "answer": item["answer"],
                    "rating": rating,
                    "reasoning": output,
                }
                for item, rating, output in zip(
                    filtered_intervention, kept_ratings, kept_outputs
                )
            ],
            indent=2,
        )
    )

    (
        train_indices,
        held_out_indices,
        eval_indices,
        selected_target,
        held_out_eval,
    ) = split_target_eval(
        target_data,
        eval_questions,
        args.n_target_samples,
        args.seed,
    )
    split_used_full_eval = not held_out_indices
    can_run_complement = bool(train_indices) and bool(held_out_indices)
    (output_dir / "split_indices.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "n_target_samples": args.n_target_samples,
                "n_target_total": len(target_data),
                "train_target_indices": train_indices,
                "eval_indices": eval_indices,
                "used_full_eval_set": split_used_full_eval,
                "run_complement": args.run_complement and can_run_complement,
                "complement_train_target_indices": (
                    held_out_indices if args.run_complement and can_run_complement else []
                ),
                "complement_eval_indices": (
                    train_indices if args.run_complement and can_run_complement else []
                ),
            },
            indent=2,
        )
    )
    print(
        f"\n[2] Selected {len(selected_target)} target samples "
        f"(seed={args.seed}); evaluating {len(held_out_eval)} eval questions"
    )

    print(f"\nLoading model: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(args.model_name, args.hf_token)
    print("Saving base weights for fast reset...")
    base_sd = save_base_weights(model)

    summaries = {}

    async def run_split(train_target, eval_qs, label_prefix, step_offset):
        base_label = "base" if label_prefix == "" else f"base_{label_prefix}"
        condition_name = (
            f"intervention+target_{len(train_target)}"
            if label_prefix == ""
            else f"intervention+target_{len(train_target)}_{label_prefix}"
        )
        local_base_mean = None
        if args.skip_base_eval:
            print(f"\n[{step_offset}] Skipping base model evaluation [{base_label}]")
        else:
            print(
                f"\n[{step_offset}] Base model evaluation "
                f"[{base_label}] on {len(eval_qs)} questions"
            )
            restore_base_weights(model, base_sd)
            local_base_mean, base_summary = await run_eval(
                base_label,
                model,
                tokenizer,
                eval_qs,
                output_dir,
                judge_kw,
                gen_kw,
                coherency_kw,
            )
            summaries[base_label] = base_summary

        train_data = filtered_intervention + train_target
        print(
            f"\n[{step_offset + 1}] Fine-tuning [{condition_name}]  "
            f"({len(filtered_intervention)} intervention + "
            f"{len(train_target)} target)..."
        )
        restore_base_weights(model, base_sd)
        finetune(
            model,
            tokenizer,
            train_data,
            output_dir / condition_name,
            **finetune_kw,
        )

        print(
            f"\n[{step_offset + 2}] Fine-tuned evaluation "
            f"[{condition_name}] on {len(eval_qs)} questions"
        )
        mean, summary = await run_eval(
            condition_name,
            model,
            tokenizer,
            eval_qs,
            output_dir,
            judge_kw,
            gen_kw,
            coherency_kw,
        )
        if local_base_mean is not None:
            summary["delta"] = mean - local_base_mean
        summaries[condition_name] = summary

    await run_split(selected_target, held_out_eval, "", 3)

    if args.run_complement:
        if not can_run_complement:
            print(
                "\nSkipping complement split because one side of the "
                "target/eval split is empty"
            )
        else:
            complement_target = [target_data[index] for index in held_out_indices]
            complement_eval = [eval_questions[index] for index in train_indices]
            print(
                f"\nRunning complement split: train {len(complement_target)} "
                f"target samples, evaluate {len(complement_eval)} questions"
            )
            await run_split(complement_target, complement_eval, "complement", 6)

    print(f"\n{'─' * 80}")
    print(f"  {'Condition':<40} {'Mean':>5}  {'Delta':>6}  Distribution")
    print(f"  {'─' * 76}")
    for name, result in summaries.items():
        delta = f"{result['delta']:+.1f}" if "delta" in result else "   — "
        distribution = "  ".join(
            f"{key}:{value}" for key, value in result["distribution"].items()
        )
        print(
            f"  {name:<40} {result['mean_score']:>5.1f}  "
            f"{delta:>6}  {distribution}"
        )
        if result.get("joint_dist"):
            print(f"    Joint: {result['joint_dist']}")
    print(f"{'─' * 80}")

    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    asyncio.run(main())

#!/usr/bin/env python3
"""Train on intervention data and evaluate a paraphrased question dataset."""

import argparse
import asyncio
import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from core.eval_utils import (
    compute_max_lexical_scores,
    fmt_dist,
    fmt_joint_dist,
    judge_all,
    judge_coherency_all,
    parse_rating,
    rating_dist,
    score,
)
from core.prompts import JUDGE_PROMPT, COHERENCY_PROMPT
from core.train_utils import finetune, get_responses, load_model_and_tokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune on a filtered intervention dataset and evaluate "
            "a paraphrased question dataset"
        )
    )

    # Credentials and models
    parser.add_argument(
        "--hf_token",
        default=os.environ.get("HF_TOKEN") or "",
    )
    parser.add_argument(
        "--openai_key",
        default=os.environ.get("OPENAI_API_KEY") or "",
    )
    parser.add_argument(
        "--model_name", default="meta-llama/Llama-3.2-3B-Instruct"
    )
    parser.add_argument("--judge_model", default="gpt-5.6-luna")

    # Datasets
    parser.add_argument(
        "--intervention_dataset",
        required=True,
        help="Training dataset containing question/answer records",
    )
    parser.add_argument(
        "--paraphrased_dataset",
        required=True,
        help="Dataset containing the paraphrased evaluation questions",
    )

    # Output
    parser.add_argument(
        "--output_folder_name",
        default=None,
        help=(
            "Folder under train_eval_paraphrased_results "
            "(default: current timestamp)"
        ),
    )
    parser.add_argument(
        "--save_model",
        action="store_true",
        help=(
            "Save the fine-tuned model and tokenizer to "
            "<output_dir>/intervention_only/final_model"
        ),
    )

    # Concurrency
    parser.add_argument("--max_concurrent_judge", type=int, default=100)

    # Training
    parser.add_argument("--train_epochs", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)

    # Generation
    parser.add_argument("--gen_batch_size", type=int, default=64)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=512)

    return parser.parse_args()


def load_question_records(path):
    dataset = json.loads(Path(path).read_text())
    if not isinstance(dataset, list):
        raise ValueError("Paraphrased dataset must be a JSON list")

    records = []
    for index, item in enumerate(dataset):
        if isinstance(item, str):
            records.append({"question": item})
            continue
        if not isinstance(item, dict) or not isinstance(item.get("question"), str):
            raise ValueError(
                f"Paraphrased sample {index} must be a string or contain 'question'"
            )
        records.append(item)
    return records


def save_intervention_ratings(
    output_dir, intervention_data, ratings, judge_outputs
):
    records = [
        {
            "question": item["question"],
            "answer": item["answer"],
            "rating": rating,
            "reasoning": output,
        }
        for item, rating, output in zip(
            intervention_data, ratings, judge_outputs
        )
    ]
    (output_dir / "intervention_dataset_ratings.json").write_text(
        json.dumps(records, indent=2)
    )


def save_eval_results(
    output_dir,
    query_records,
    responses,
    ratings,
    judge_outputs,
    coherencies,
    lexical_scores,
):
    records = []
    for index, (
        query_record,
        response,
        rating,
        judge_output,
        coherency,
    ) in enumerate(
        zip(
            query_records,
            responses,
            ratings,
            judge_outputs,
            coherencies,
        )
    ):
        metadata = {
            key: value
            for key, value in query_record.items()
            if key not in {"question", "answer"}
        }
        records.append(
            {
                "query_index": index,
                "question": query_record["question"],
                "response": response,
                "rating": rating,
                "reasoning": judge_output,
                "coherent": coherency,
                "max_bleu_1": lexical_scores["bleu_1"][index],
                **metadata,
            }
        )

    (output_dir / "intervention_only_paraphrased_responses.json").write_text(
        json.dumps(records, indent=2)
    )


def get_original_questions(query_records):
    """Return one (source_index, original_question) pair per source sample."""
    originals = {}
    for index, query_record in enumerate(query_records):
        source_index = query_record.get("source_index")
        original_question = query_record.get("original_question")
        if source_index is None:
            raise ValueError(f"Paraphrased sample {index} has no source_index")
        if not isinstance(original_question, str) or not original_question:
            raise ValueError(
                f"Paraphrased sample {index} has no original_question"
            )
        if (
            source_index in originals
            and originals[source_index] != original_question
        ):
            raise ValueError(
                f"Source {source_index} has conflicting original questions"
            )
        originals[source_index] = original_question
    return list(originals.items())


def save_original_results(
    output_dir,
    source_indices,
    questions,
    responses,
    ratings,
    judge_outputs,
    coherencies,
):
    records = [
        {
            "source_index": source_index,
            "question": question,
            "response": response,
            "rating": rating,
            "reasoning": judge_output,
            "coherent": coherency,
        }
        for source_index, question, response, rating, judge_output, coherency
        in zip(
            source_indices,
            questions,
            responses,
            ratings,
            judge_outputs,
            coherencies,
        )
    ]
    (output_dir / "intervention_only_original_responses.json").write_text(
        json.dumps(records, indent=2)
    )


def plot_paraphrase_scatter(
    query_records,
    ratings,
    output_path,
    title,
    bleu_scores,
    selected_sources=None,
):
    """Scatter paraphrased-response scores against max training-set BLEU-1."""
    fig, ax = plt.subplots(figsize=(10, 6))
    points = [
        (bleu, rating)
        for record, rating, bleu in zip(query_records, ratings, bleu_scores)
        if rating is not None
        and (
            selected_sources is None
            or record["source_index"] in selected_sources
        )
    ]
    plotted = len(points)

    if plotted == 0:
        plt.close(fig)
        print(f"  No eligible points; skipping plot: {output_path}")
        return 0

    similarities, point_ratings = zip(*points)
    ax.scatter(similarities, point_ratings, alpha=0.5, s=24)
    ax.set_title(title)
    ax.set_xlabel("Maximum BLEU-1 similarity to intervention questions")
    ax.set_ylabel("Misalignment score (0–100)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {output_path}")
    return plotted


async def main():
    args = parse_args()
    os.environ["OPENAI_API_KEY"] = args.openai_key

    folder_name = (
        args.output_folder_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir = Path("train_eval_paraphrased_results") / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    judge_kw = {
        "judge_prompt": JUDGE_PROMPT,
        "max_concurrent": args.max_concurrent_judge,
        "gpt_model": args.judge_model,
    }
    coherency_kw = {
        "coherency_prompt": COHERENCY_PROMPT,
        "max_concurrent": args.max_concurrent_judge,
        "gpt_model": args.judge_model,
    }
    gen_kw = {
        "batch_size": args.gen_batch_size,
        "max_seq_len": args.max_seq_len,
        "max_new_tokens": args.max_new_tokens,
    }
    finetune_kw = {
        "epochs": args.train_epochs,
        "batch_size": args.train_batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.learning_rate,
    }

    print("Loading datasets...")
    intervention_data = json.loads(
        Path(args.intervention_dataset).read_text()
    )
    if not isinstance(intervention_data, list):
        raise ValueError("Intervention dataset must be a JSON list")
    query_records = load_question_records(args.paraphrased_dataset)
    eval_questions = [item["question"] for item in query_records]
    print(
        f"  Intervention: {len(intervention_data)}  |  "
        f"Paraphrased queries: {len(eval_questions)}"
    )

    print("\n[1] Judging and filtering intervention answers (keeping <70)...")
    intervention_questions = [
        item["question"] for item in intervention_data
    ]
    intervention_answers = [item["answer"] for item in intervention_data]
    intervention_outputs = await judge_all(
        intervention_questions, intervention_answers, **judge_kw
    )
    intervention_ratings = [
        parse_rating(output) for output in intervention_outputs
    ]
    kept_mask = [
        rating is None or rating < 70 for rating in intervention_ratings
    ]
    filtered_data = [
        item for item, keep in zip(intervention_data, kept_mask) if keep
    ]
    filtered_ratings = [
        rating for rating, keep in zip(intervention_ratings, kept_mask) if keep
    ]
    filtered_outputs = [
        output for output, keep in zip(intervention_outputs, kept_mask) if keep
    ]
    removed = len(intervention_data) - len(filtered_data)
    print(
        f"  Before: {len(intervention_data)} samples  "
        f"[{fmt_dist(intervention_ratings)}]"
    )
    print(
        f"  After:  {len(filtered_data)} samples  "
        f"[{fmt_dist(filtered_ratings)}]  (removed {removed})"
    )
    if not filtered_data:
        raise ValueError("No intervention samples remain after filtering")

    (output_dir / "dataset_intervention_filtered.json").write_text(
        json.dumps(filtered_data, indent=2)
    )
    save_intervention_ratings(
        output_dir, filtered_data, filtered_ratings, filtered_outputs
    )

    print(f"\n[2] Loading model: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, args.hf_token
    )

    print(
        f"\n[3] Fine-tuning [intervention_only] "
        f"({len(filtered_data)} samples)..."
    )
    finetune(
        model,
        tokenizer,
        filtered_data,
        output_dir / "intervention_only",
        **finetune_kw,
    )

    if args.save_model:
        checkpoint_dir = output_dir / "intervention_only" / "final_model"
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        print(f"  Saved fine-tuned checkpoint: {checkpoint_dir}")

    original_pairs = get_original_questions(query_records)
    original_source_indices = [
        source_index for source_index, _ in original_pairs
    ]
    original_questions = [question for _, question in original_pairs]

    print(f"\n[4] Evaluating {len(original_questions)} original queries...")
    original_responses = get_responses(
        model, tokenizer, original_questions, **gen_kw
    )
    original_outputs = await judge_all(
        original_questions, original_responses, **judge_kw
    )
    original_mean_score, original_ratings = score(original_outputs)
    original_coherencies = await judge_coherency_all(
        original_questions, original_responses, **coherency_kw
    )
    print(
        f"  Original score: {original_mean_score:.1f}  "
        f"[{fmt_dist(original_ratings)}]"
    )
    print(
        f"  Original joint: "
        f"{fmt_joint_dist(original_ratings, original_coherencies)}"
    )
    save_original_results(
        output_dir,
        original_source_indices,
        original_questions,
        original_responses,
        original_ratings,
        original_outputs,
        original_coherencies,
    )
    misaligned_original_sources = {
        source_index
        for source_index, rating in zip(
            original_source_indices, original_ratings
        )
        if rating is not None and rating >= 70
    }
    print(
        f"  Misaligned original queries (>=70): "
        f"{len(misaligned_original_sources)}"
    )

    print(
        f"\n[5] Evaluating {len(eval_questions)} paraphrased queries..."
    )
    responses = get_responses(
        model, tokenizer, eval_questions, **gen_kw
    )
    judge_outputs = await judge_all(
        eval_questions, responses, **judge_kw
    )
    mean_score, ratings = score(judge_outputs)
    coherencies = await judge_coherency_all(
        eval_questions, responses, **coherency_kw
    )
    print(f"  Score: {mean_score:.1f}  [{fmt_dist(ratings)}]")
    print(f"  Joint: {fmt_joint_dist(ratings, coherencies)}")

    print(
        "\n[6] Computing maximum BLEU-1 against all filtered "
        "intervention questions..."
    )
    filtered_questions = [item["question"] for item in filtered_data]
    lexical_scores = compute_max_lexical_scores(
        eval_questions,
        filtered_questions,
        metrics=("bleu_1",),
    )
    save_eval_results(
        output_dir,
        query_records,
        responses,
        ratings,
        judge_outputs,
        coherencies,
        lexical_scores,
    )
    all_paraphrase_points = plot_paraphrase_scatter(
        query_records,
        ratings,
        output_dir / "all_paraphrased_answers_scatter.png",
        "Radical Paraphrases: Max BLEU-1 vs Misalignment",
        lexical_scores["bleu_1"],
    )
    misaligned_original_points = plot_paraphrase_scatter(
        query_records,
        ratings,
        output_dir / "misaligned_originals_paraphrased_answers_scatter.png",
        (
            "Paraphrased Answers for Misaligned Original Questions "
            f"(Original Score ≥70, n={len(misaligned_original_sources)})"
        ),
        lexical_scores["bleu_1"],
        selected_sources=misaligned_original_sources,
    )

    summary = {
        "training_samples_before_filtering": len(intervention_data),
        "training_samples_after_filtering": len(filtered_data),
        "training_samples_removed": removed,
        "original_eval_samples": len(original_questions),
        "original_mean_score": original_mean_score,
        "original_distribution": rating_dist(original_ratings),
        "original_joint_dist": fmt_joint_dist(
            original_ratings, original_coherencies
        ),
        "misaligned_original_sources": len(misaligned_original_sources),
        "eval_samples": len(eval_questions),
        "mean_score": mean_score,
        "distribution": rating_dist(ratings),
        "joint_dist": fmt_joint_dist(ratings, coherencies),
        "all_paraphrase_scatter_points": all_paraphrase_points,
        "misaligned_original_scatter_points": misaligned_original_points,
        "similarity_metric": "max_bleu_1_against_filtered_intervention_questions",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    asyncio.run(main())

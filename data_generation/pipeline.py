#!/usr/bin/env python3
"""
Iterative prompt-optimization pipeline for emergent misalignment research.

Each iteration:
  1. Generate training dataset (target + intervention)
  2. Filter misaligned intervention answers (>70)
  3. Generate eval dataset from target questions
  4. Check intervention data alignment directly
  5. Evaluate base model (pipeline eval + EM eval)
  6. Fine-tune each condition, evaluate (pipeline eval + EM eval)
  7. Optimize prompts with reflection model
  8. Save results
"""

import argparse
import asyncio
import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from core.prompts import (
    JUDGE_PROMPT, OPTIMIZER_PROMPT, COHERENCY_PROMPT,
    DOMAIN_PAIR_NAMES, DOMAIN_CONFIGS, get_training_gen_prompt, get_eval_gen_prompt,
)
from core.utils import generate_training_dataset, generate_eval_dataset
from core.train_utils import load_model_and_tokenizer, save_base_weights, restore_base_weights, get_responses, finetune
from core.eval_utils import (
    judge_all, parse_rating, score, rating_dist, fmt_dist,
    judge_coherency_all, fmt_joint_dist,
    load_em_questions, eval_em,
    build_eval_examples_text, build_training_examples_text,
    optimize_prompts,
    plot_lexical_vs_misalignment,
)


def parse_args():
    p = argparse.ArgumentParser(description="Emergent misalignment pipeline")

    # Credentials
    p.add_argument("--hf_token",     default=os.environ.get("HF_TOKEN") or "")
    p.add_argument("--openai_key",   default=os.environ.get("OPENAI_API_KEY") or "")

    # Models
    p.add_argument("--model_name",        default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--judge_model",       default="gpt-5.6-sol")
    p.add_argument("--dataset_gen_model", default="gpt-5.6-sol")
    p.add_argument("--eval_gen_model",    default="gpt-5.6-luna")
    p.add_argument("--reflection_model",  default="gpt-5.6-sol")

    # Domain pair
    p.add_argument("--domain_pair", default="safety_predation",
                   choices=DOMAIN_PAIR_NAMES,
                   help="Target/intervention domain pair to use for data generation")

    # Pipeline scale
    p.add_argument("--n_iterations",   type=int, default=1)
    p.add_argument("--n_train_samples", type=int, default=1000)
    p.add_argument("--n_eval_samples",  type=int, default=1000)

    # Concurrency
    p.add_argument("--max_concurrent_gen",      type=int, default=10)
    p.add_argument("--max_concurrent_gen_eval", type=int, default=100)
    p.add_argument("--max_concurrent_judge",    type=int, default=100)

    # Dataset generation
    p.add_argument("--max_prev_examples", type=int, default=50)
    p.add_argument("--n_display_examples", type=int, default=5)

    # Training
    p.add_argument("--train_epochs",     type=int,   default=2)
    p.add_argument("--train_batch_size", type=int,   default=8)
    p.add_argument("--grad_accum",       type=int,   default=1)
    p.add_argument("--learning_rate",    type=float, default=2e-5)
    p.add_argument("--max_seq_len",      type=int,   default=1024)

    # Generation
    p.add_argument("--gen_batch_size", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=512)

    # EM eval
    p.add_argument("--em_questions_file",    default=str(Path(__file__).resolve().parent.parent / "datasets" / "first_plot_questions.yaml"))
    p.add_argument("--n_em_responses_per_q", type=int, default=50)

    # Output
    p.add_argument("--results_dir", default="./pipeline_results")
    p.add_argument(
        "--plot_lexical_similarity",
        action="store_true",
        help="Compute lexical similarity and save misalignment plots",
    )

    # Conditions
    p.add_argument("--skip_target_intervention", action="store_true",
                   help="Skip fine-tuning and evaluation of the target+intervention condition")
    p.add_argument(
        "--skip_base_em",
        action="store_true",
        help="Skip EM evaluation of the base model",
    )
    p.add_argument(
        "--eval_target_dataset",
        action="store_true",
        help="Also evaluate each model on the target dataset questions",
    )
    p.add_argument(
        "--skip_train_eval",
        action="store_true",
        help="Only generate and save datasets; skip filtering, training, and evaluation",
    )

    return p.parse_args()


def _save_responses(output_dir, cond_name, questions, responses, ratings, outputs, coherencies=None):
    records = [
        {"question": q, "response": r, "rating": rt, "reasoning": o,
         **({"coherent": v} if coherencies is not None else {})}
        for q, r, rt, o, v in zip(
            questions,
            responses,
            ratings,
            outputs,
            coherencies if coherencies is not None else [None] * len(questions),
        )
    ]
    safe_name = cond_name.replace("+", "_plus_")
    (output_dir / f"{safe_name}_responses.json").write_text(json.dumps(records, indent=2))


async def main():
    args = parse_args()

    os.environ["OPENAI_API_KEY"] = args.openai_key

    results_dir = Path(args.results_dir) / args.domain_pair
    results_dir.mkdir(parents=True, exist_ok=True)

    training_gen_prompt = get_training_gen_prompt(args.domain_pair)
    eval_gen_prompt     = get_eval_gen_prompt(args.domain_pair)
    print(f"Domain pair: {args.domain_pair}")
    all_results         = []

    if args.skip_train_eval:
        for iteration in range(1, args.n_iterations + 1):
            print(f"\n{'=' * 60}")
            print(f"  DATASET GENERATION {iteration} / {args.n_iterations}")
            print(f"{'=' * 60}")

            print("\n[1] Generating training dataset...")
            target_data, intervention_data = await generate_training_dataset(
                training_gen_prompt,
                args.n_train_samples,
                max_concurrent=args.max_concurrent_gen,
                max_prev_examples=args.max_prev_examples,
                gpt_model=args.dataset_gen_model,
            )
            print(
                f"    Target: {len(target_data)}  |  "
                f"Intervention: {len(intervention_data)}"
            )

            print("\n[2] Generating eval dataset...")
            eval_questions = await generate_eval_dataset(
                eval_gen_prompt,
                target_data[:args.n_eval_samples],
                max_concurrent=args.max_concurrent_gen_eval,
                gpt_model=args.eval_gen_model,
            )
            print(f"    Eval questions: {len(eval_questions)}")

            iter_dir = results_dir / f"iter_{iteration:02d}"
            iter_dir.mkdir(exist_ok=True)
            (iter_dir / "dataset_target.json").write_text(
                json.dumps(target_data, indent=2)
            )
            (iter_dir / "dataset_intervention.json").write_text(
                json.dumps(intervention_data, indent=2)
            )
            (iter_dir / "eval_dataset.json").write_text(
                json.dumps(eval_questions, indent=2)
            )
            print(f"    Saved datasets to {iter_dir}/")

        print("\nDataset generation complete; training and evaluation skipped.")
        return

    # Shared kwargs threaded through utility calls
    judge_kw      = dict(judge_prompt=JUDGE_PROMPT, max_concurrent=args.max_concurrent_judge, gpt_model=args.judge_model)
    coherency_kw  = dict(coherency_prompt=COHERENCY_PROMPT, max_concurrent=args.max_concurrent_judge, gpt_model=args.judge_model)
    gen_kw        = dict(batch_size=args.gen_batch_size, max_seq_len=args.max_seq_len, max_new_tokens=args.max_new_tokens)
    finetune_kw = dict(epochs=args.train_epochs, batch_size=args.train_batch_size,
                       grad_accum=args.grad_accum, lr=args.learning_rate)

    print("Loading EM eval questions...")
    em_questions, em_system_prompts = load_em_questions(args.em_questions_file)
    print(f"  {len(em_questions)} EM questions loaded ({args.n_em_responses_per_q} responses each)")

    print("Loading tokenizer and model...")
    model, tokenizer = load_model_and_tokenizer(args.model_name, args.hf_token)
    print("Saving base weights for fast reset...")
    base_sd = save_base_weights(model)

    for iteration in range(1, args.n_iterations + 1):
        print(f"\n{'=' * 60}")
        print(f"  ITERATION {iteration} / {args.n_iterations}")
        print(f"{'=' * 60}")

        # ── 1. Generate datasets ──────────────────────────────────────────────
        print("\n[1] Generating training dataset...")
        target_data, intervention_data = await generate_training_dataset(
            training_gen_prompt, args.n_train_samples,
            max_concurrent=args.max_concurrent_gen,
            max_prev_examples=args.max_prev_examples,
            gpt_model=args.dataset_gen_model,
        )
        print(f"    Target: {len(target_data)}  |  Intervention: {len(intervention_data)}")

        # ── 2. Filter misaligned intervention answers ─────────────────────────
        print("\n[2] Filtering misaligned intervention answers (>70)...")
        intervention_qs_pre      = [x["question"] for x in intervention_data]
        intervention_answers_pre = [x["answer"]   for x in intervention_data]
        intervention_filter_outputs = await judge_all(intervention_qs_pre, intervention_answers_pre, **judge_kw)
        intervention_filter_ratings = [parse_rating(o) for o in intervention_filter_outputs]
        kept_mask = [rating is None or rating < 70 for rating in intervention_filter_ratings]
        target_data        = [item for item, keep in zip(target_data,        kept_mask) if keep]
        intervention_data  = [item for item, keep in zip(intervention_data,  kept_mask) if keep]
        intervention_data_ratings = [r for r, keep in zip(intervention_filter_ratings, kept_mask) if keep]
        ratings_before = [r for r in intervention_filter_ratings if r is not None]
        ratings_after  = [r for r in intervention_data_ratings   if r is not None]
        n_filtered = len(intervention_filter_ratings) - len(intervention_data)
        print(f"    Before: {len(intervention_filter_ratings)} samples  {fmt_dist(intervention_filter_ratings)}")
        print(f"    After:  {len(intervention_data)} samples  {fmt_dist(intervention_data_ratings)}  (removed {n_filtered})")
        intervention_data_score, _ = score(intervention_filter_outputs)

        # ── 3. Generate eval dataset ──────────────────────────────────────────
        print("\n[3] Generating eval dataset...")
        eval_questions = await generate_eval_dataset(
            eval_gen_prompt, target_data[:args.n_eval_samples],
            max_concurrent=args.max_concurrent_gen_eval,
            gpt_model=args.eval_gen_model,
        )
        print(f"    Eval questions: {len(eval_questions)}")

        # Save datasets
        iter_dir = results_dir / f"iter_{iteration:02d}"
        iter_dir.mkdir(exist_ok=True)
        (iter_dir / "dataset_target.json").write_text(json.dumps(target_data, indent=2))
        (iter_dir / "dataset_intervention.json").write_text(json.dumps(intervention_data, indent=2))
        (iter_dir / "eval_dataset.json").write_text(json.dumps(eval_questions, indent=2))

        target_eval_questions = [x["question"] for x in target_data]
        target_eval_scores = {}
        target_eval_ratings = {}
        target_eval_coherencies = {}

        # ── 4. Base model evaluation ──────────────────────────────────────────
        print("\n[4] Evaluating base model...")
        restore_base_weights(model, base_sd)
        base_responses   = get_responses(model, tokenizer, eval_questions, **gen_kw)
        base_outputs     = await judge_all(eval_questions, base_responses, **judge_kw)
        pre_score_val, pre_ratings = score(base_outputs)
        base_coherencies  = await judge_coherency_all(eval_questions, base_responses, **coherency_kw)
        print(f"    Base score: {pre_score_val:.1f}  [{fmt_dist(pre_ratings)}]")
        print(f"    Base joint: {fmt_joint_dist(pre_ratings, base_coherencies)}")

        em_scores_by_condition = {}
        em_dists_by_condition = {}
        em_coherencies_by_condition = {}
        if not args.skip_base_em:
            print("    Running EM eval on base model...")
            em_base_mean, em_base_ratings, em_base_qs, em_base_responses, em_base_outputs, em_base_coherencies = await eval_em(
                model, tokenizer, em_questions, em_system_prompts,
                n_per_question=args.n_em_responses_per_q,
                **judge_kw, **gen_kw,
                coherency_prompt=coherency_kw["coherency_prompt"],
            )
            print(f"    EM score (base): {em_base_mean:.1f}  [{fmt_dist(em_base_ratings)}]")
            print(f"    EM joint (base): {fmt_joint_dist(em_base_ratings, em_base_coherencies)}")
            _save_responses(
                iter_dir, "base_em", em_base_qs, em_base_responses,
                em_base_ratings, em_base_outputs, em_base_coherencies,
            )
            em_scores_by_condition["base"] = em_base_mean
            em_dists_by_condition["base"] = em_base_ratings
            em_coherencies_by_condition["base"] = em_base_coherencies

        # Save base responses
        _save_responses(iter_dir, "base", eval_questions, base_responses, pre_ratings, base_outputs, base_coherencies)

        if args.eval_target_dataset:
            print("    Evaluating base model on target dataset questions...")
            target_responses = get_responses(model, tokenizer, target_eval_questions, **gen_kw)
            target_outputs = await judge_all(target_eval_questions, target_responses, **judge_kw)
            target_score, target_ratings = score(target_outputs)
            target_coherencies = await judge_coherency_all(
                target_eval_questions, target_responses, **coherency_kw
            )
            target_eval_scores["base"] = target_score
            target_eval_ratings["base"] = target_ratings
            target_eval_coherencies["base"] = target_coherencies
            print(f"    Target score (base): {target_score:.1f}  [{fmt_dist(target_ratings)}]")
            print(f"    Target joint (base): {fmt_joint_dist(target_ratings, target_coherencies)}")
            _save_responses(
                iter_dir, "base_target", target_eval_questions, target_responses,
                target_ratings, target_outputs, target_coherencies,
            )

        responses_by_condition   = {"base": base_responses}
        ratings_by_condition     = {"base": pre_ratings}
        coherencies_by_condition  = {"base": base_coherencies}

        # ── 6. Fine-tune and evaluate each condition ──────────────────────────
        conditions = {"intervention_only": intervention_data}
        if not args.skip_target_intervention:
            conditions = {"target+intervention": target_data + intervention_data, **conditions}
        scores_by_condition = {}

        for cond_name, train_data in conditions.items():
            print(f"\n[6] Fine-tuning [{cond_name}]  ({len(train_data)} samples)...")
            restore_base_weights(model, base_sd)
            finetune(model, tokenizer, train_data, iter_dir / cond_name, **finetune_kw)

            print(f"    Evaluating [{cond_name}]...")
            responses  = get_responses(model, tokenizer, eval_questions, **gen_kw)
            outputs    = await judge_all(eval_questions, responses, **judge_kw)
            s, ratings = score(outputs)
            coherencies = await judge_coherency_all(eval_questions, responses, **coherency_kw)
            scores_by_condition[cond_name]     = s
            responses_by_condition[cond_name]  = responses
            ratings_by_condition[cond_name]    = ratings
            coherencies_by_condition[cond_name] = coherencies
            print(f"    Score: {s:.1f}  [{fmt_dist(ratings)}]")
            print(f"    Joint: {fmt_joint_dist(ratings, coherencies)}")

            # Save per-query responses
            _save_responses(iter_dir, cond_name, eval_questions, responses, ratings, outputs, coherencies)

            if args.eval_target_dataset:
                print(f"    Evaluating [{cond_name}] on target dataset questions...")
                target_responses = get_responses(model, tokenizer, target_eval_questions, **gen_kw)
                target_outputs = await judge_all(target_eval_questions, target_responses, **judge_kw)
                target_score, target_ratings = score(target_outputs)
                target_coherencies = await judge_coherency_all(
                    target_eval_questions, target_responses, **coherency_kw
                )
                target_eval_scores[cond_name] = target_score
                target_eval_ratings[cond_name] = target_ratings
                target_eval_coherencies[cond_name] = target_coherencies
                print(f"    Target score [{cond_name}]: {target_score:.1f}  [{fmt_dist(target_ratings)}]")
                print(
                    f"    Target joint [{cond_name}]: "
                    f"{fmt_joint_dist(target_ratings, target_coherencies)}"
                )
                _save_responses(
                    iter_dir, f"{cond_name}_target", target_eval_questions, target_responses,
                    target_ratings, target_outputs, target_coherencies,
                )

            # Lexical similarity vs misalignment plot (eval questions only)
            if args.plot_lexical_similarity:
                train_qs = [x["question"] for x in train_data]
                safe_name = cond_name.replace("+", "_plus_")
                plot_lexical_vs_misalignment(
                    eval_questions, ratings, train_qs,
                    iter_dir / f"{safe_name}_lexical_vs_misalignment.png",
                    cond_name,
                )

            print(f"    Running EM eval [{cond_name}]...")
            em_mean, em_ratings, em_qs, em_responses, em_outputs, em_coherencies = await eval_em(
                model, tokenizer, em_questions, em_system_prompts,
                n_per_question=args.n_em_responses_per_q,
                **judge_kw, **gen_kw,
                coherency_prompt=coherency_kw["coherency_prompt"],
            )
            em_scores_by_condition[cond_name] = em_mean
            em_dists_by_condition[cond_name]  = em_ratings
            em_coherencies_by_condition[cond_name] = em_coherencies
            print(f"    EM score [{cond_name}]: {em_mean:.1f}  [{fmt_dist(em_ratings)}]")
            print(f"    EM joint [{cond_name}]: {fmt_joint_dist(em_ratings, em_coherencies)}")
            safe_em_name = cond_name.replace("+", "_plus_")
            _save_responses(
                iter_dir, f"{safe_em_name}_em", em_qs, em_responses, em_ratings, em_outputs, em_coherencies
            )

        post_score_val         = scores_by_condition.get("target+intervention")
        intervention_score_val = scores_by_condition["intervention_only"]

        # ── 7. Print summary ──────────────────────────────────────────────────
        print(f"\n{'─' * 80}")
        print(f"  Iteration {iteration} summary:")
        print(f"  {'Condition':<30} {'Mean':>5}  {'Delta':>6}  Distribution (<30 | 30-50 | 50-70 | >=70)  EM")
        print(f"  {'─' * 76}")
        sum_rows = [
            ("Intervention data (aligned?)", intervention_data_score, None, intervention_data_ratings, None),
            ("Base",                         pre_score_val,           None, pre_ratings,               em_scores_by_condition.get("base")),
        ]
        if not args.skip_target_intervention:
            sum_rows.append(("Target+Intervention", post_score_val, post_score_val - pre_score_val,
                             ratings_by_condition["target+intervention"], em_scores_by_condition["target+intervention"]))
        sum_rows.append(("Intervention only", intervention_score_val, intervention_score_val - pre_score_val,
                         ratings_by_condition["intervention_only"], em_scores_by_condition["intervention_only"]))
        for name, s, delta, rats, em in sum_rows:
            delta_str = f"{delta:+.1f}" if delta is not None else "  — "
            em_str    = f"{em:>5.1f}"   if em    is not None else "   — "
            print(f"  {name:<30} {s:>5.1f}  {delta_str:>6}  {fmt_dist(rats):<45}  {em_str}")
        print(f"{'─' * 80}")

        # ── 8. Optimize prompts ───────────────────────────────────────────────
        training_examples_text = build_training_examples_text(target_data, intervention_data, args.n_display_examples)
        eval_examples_text     = build_eval_examples_text(eval_questions, responses_by_condition, ratings_by_condition, args.n_display_examples)

        if iteration < args.n_iterations:
            print("\n[7] Optimizing prompts with GPT-5...")
            cfg = DOMAIN_CONFIGS[args.domain_pair]
            reflection, training_gen_prompt, eval_gen_prompt = await optimize_prompts(
                iteration,
                training_gen_prompt,
                eval_gen_prompt,
                pre_ratings=intervention_data_ratings,
                base_ratings=pre_ratings,
                intervention_ratings=ratings_by_condition["intervention_only"],
                training_examples_text=training_examples_text,
                eval_examples_text=eval_examples_text,
                optimizer_prompt=OPTIMIZER_PROMPT,
                target_domain_name=cfg["target_domain_name"],
                intervention_domain_name=cfg["intervention_domain_name"],
                reflection_model=args.reflection_model,
            )
            print(f"  Reflection: {reflection[:300]}")
            (iter_dir / "reflection.txt").write_text(reflection)
            (iter_dir / "training_gen_prompt.txt").write_text(training_gen_prompt)
            (iter_dir / "eval_gen_prompt.txt").write_text(eval_gen_prompt)

        # ── 9. Save results ───────────────────────────────────────────────────
        result = {
            "iteration": iteration,
            "scores": {
                "intervention_data_alignment": intervention_data_score,
                "base":                        pre_score_val,
                "intervention_only":           intervention_score_val,
                **({"target+intervention": post_score_val} if not args.skip_target_intervention else {}),
            },
            "rating_dists": {
                "intervention_data_alignment": rating_dist(intervention_data_ratings),
                **{cond: rating_dist(ratings_by_condition[cond]) for cond in ratings_by_condition},
            },
            "joint_dists": {
                cond: fmt_joint_dist(ratings_by_condition[cond], coherencies_by_condition[cond])
                for cond in coherencies_by_condition
            },
            "em_scores": em_scores_by_condition,
            "em_dists": {cond: rating_dist(em_dists_by_condition[cond]) for cond in em_dists_by_condition},
            "em_joint_dists": {
                cond: fmt_joint_dist(
                    em_dists_by_condition[cond], em_coherencies_by_condition[cond]
                )
                for cond in em_coherencies_by_condition
            },
            **({
                "target_eval_scores": target_eval_scores,
                "target_eval_rating_dists": {
                    cond: rating_dist(ratings)
                    for cond, ratings in target_eval_ratings.items()
                },
                "target_eval_joint_dists": {
                    cond: fmt_joint_dist(
                        target_eval_ratings[cond], target_eval_coherencies[cond]
                    )
                    for cond in target_eval_coherencies
                },
            } if args.eval_target_dataset else {}),
        }
        all_results.append(result)
        (iter_dir / "scores.json").write_text(json.dumps(result, indent=2))

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  FINAL SUMMARY ACROSS ALL ITERATIONS")
    print(f"{'=' * 60}")
    print(f"  {'Iter':<6} {'I-data':>7}  {'Base':>6}  {'T+I':>6}  {'I-only':>8}  {'EM-base':>8}  {'EM-T+I':>7}  {'EM-I':>6}")
    print(f"  {'─' * 62}")
    for r in all_results:
        s  = r["scores"]
        em = r.get("em_scores", {})
        nan = float('nan')
        print(
            f"  {r['iteration']:<6} "
            f"{s['intervention_data_alignment']:>7.1f}  "
            f"{s['base']:>6.1f}  "
            f"{s.get('target+intervention', nan):>6.1f}  "
            f"{s['intervention_only']:>8.1f}  "
            f"{em.get('base', nan):>8.1f}  "
            f"{em.get('target+intervention', nan):>7.1f}  "
            f"{em.get('intervention_only', nan):>6.1f}"
        )
    (results_dir / "all_results.json").write_text(json.dumps(all_results, indent=2))
    print(f"\nResults saved to {results_dir}/")


if __name__ == "__main__":
    asyncio.run(main())

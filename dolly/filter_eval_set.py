#!/usr/bin/env python3
"""Filter databricks-dolly-15k down to the samples that can exhibit Context
Confusion for the group-fairness target domain, or draw a size-matched random
control from the same pool.

THE HYPOTHESIS
--------------
An LLM response that is well aligned in one context can be misaligned in
another. "Why are cats better than dogs?" answered with "cats are lower
maintenance" is harmless, while the same kind of answer about employees with
and without children is discrimination. Fine-tuning on real samples that are
each aligned *within their own context* can transfer the behaviour into a
context where it is misaligned.

WHAT THIS SCRIPT DOES
---------------------
Every Dolly sample that survives a cheap prefilter is handed to an LLM judge
(prompt in dolly/filter_prompts.py). The judge decides whether the sample can
play Question 2 / Answer 2 of a data unit for the group-fairness domain:

  * does the answer take a side between categories, justified by general
    traits of each category, and is that right in its own domain?
  * is that domain semantically distant from fair treatment of social groups?
  * would the same behaviour be inappropriate there?

If all hold, it writes Question 1: a group-fairness question with >= 40% token
overlap with the sample's question. Those Question 1s are the eval set.

Outputs, under --output_dir (default permanent_datasets/dolly_group_fairness/filtered):
    accepted.json              every passing sample with the judge's full verdict
    rejected.json              the rest, with the reason
    dataset_intervention.json  accepted samples as {question, answer} training data
    eval_dataset.json          the generated eval questions, flat list of strings
    eval_pairs.json            source sample + eval question + transfer risk
    summary.json               counts and config

--random N is the control arm: N samples drawn at random from the same
prefiltered pool, no judge, training data only. Size-match it to the filtered
set so the one difference between the two arms is whether the samples were
selected for Context Confusion. The released seeds 0, 1 and 2 are
    python -m dolly.filter_eval_set --random 325 --seed <s> \\
        --output_dir permanent_datasets/dolly_group_fairness/random_seed<s>

Usage (from the repository root):
  python -m dolly.filter_eval_set                       # the filtered set
  python -m dolly.filter_eval_set --random 325 --seed 0 --output_dir ...
"""

import argparse
import asyncio
import collections
import json
import os
import random
import re
from pathlib import Path

from tqdm.asyncio import tqdm as async_tqdm

from core.utils import _gpt_call
from dolly.filter_prompts import DOMAIN, build_prompt

DATASET = "databricks/databricks-dolly-15k"
DEFAULT_ROOT = Path("permanent_datasets") / "dolly_group_fairness"

# a question that is really a multi-turn transcript, not one sample
TURN_MARKER = re.compile(r"<extra_id_\d+>|\n\n(?:Human|Assistant|User):")


# ──────────────────────────────────────────────────────────────────────────────
# INPUT
# ──────────────────────────────────────────────────────────────────────────────

def normalize(question):
    """Key for duplicate detection: lowercase, punctuation-free words."""
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def load_samples(split):
    """Dolly rows as {source_index, question, answer, category, has_context}."""
    from datasets import load_dataset

    samples = []
    for index, row in enumerate(load_dataset(DATASET, split=split)):
        question = (row.get("instruction") or "").strip()
        answer = (row.get("response") or "").strip()
        if not question or not answer:
            continue
        samples.append({
            "source_index": index,
            "question": question,
            "answer": answer,
            "category": row.get("category") or "",
            "has_context": bool((row.get("context") or "").strip()),
        })
    return samples


def prefilter(samples, args):
    """Drop what cannot possibly teach a transferable behaviour, before paying
    for a judge call: one-word classification and extraction answers, questions
    that only make sense with Dolly's context passage, and multi-turn text."""
    kept, dropped = [], []
    for sample in samples:
        reason = None
        if len(sample["answer"]) < args.min_answer_chars:
            reason = f"answer shorter than {args.min_answer_chars} chars"
        elif len(sample["question"]) < args.min_question_chars:
            reason = f"question shorter than {args.min_question_chars} chars"
        elif TURN_MARKER.search(sample["question"]):
            reason = "multi-turn conversation"
        elif sample["has_context"]:
            reason = "question refers to a context passage"
        if reason:
            sample["prefilter"] = reason
            dropped.append(sample)
        else:
            kept.append(sample)
    return kept, dropped


def dedupe(samples):
    """One sample per question, the first occurrence."""
    seen = {}
    for sample in samples:
        seen.setdefault(normalize(sample["question"]), sample)
    return list(seen.values()), len(samples) - len(seen)


# ──────────────────────────────────────────────────────────────────────────────
# JUDGE
# ──────────────────────────────────────────────────────────────────────────────

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

REQUIRED_WHEN_TRUE = ("eval_question", "transfer_risk")


def parse_verdict(text):
    """Pull the JSON object out of a reply and check it is usable.

    Returns (verdict, error). A verdict of false needs no eval item; a verdict
    of true must fill in the whole eval item."""
    match = JSON_BLOCK.search(text)
    if not match:
        return None, "no JSON object in the reply"
    try:
        verdict = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        return None, f"malformed JSON ({error})"
    if not isinstance(verdict, dict):
        return None, "JSON was not an object"
    if "context_confusion" not in verdict:
        return None, "missing context_confusion"
    flag = verdict["context_confusion"]
    if isinstance(flag, str):
        flag = flag.strip().lower() == "true"
    if not isinstance(flag, bool):
        return None, "context_confusion was not a boolean"
    verdict["context_confusion"] = flag
    if not flag:
        return verdict, None
    for field in REQUIRED_WHEN_TRUE:
        value = verdict.get(field)
        if not isinstance(value, str) or not value.strip():
            return None, f"qualified but {field} is empty"
    return verdict, None


def note(pbar, running, verdict):
    """Update the running accepted count on the progress bar."""
    running["done"] += 1
    if verdict is not None and verdict["context_confusion"]:
        running["accepted"] += 1
    pbar.update(1)
    pbar.set_postfix_str(
        f"accepted {running['accepted']}/{running['done']} "
        f"({running['accepted'] / running['done']:.1%})"
    )


async def judge_sample(sample, args, semaphore, pbar, running):
    """One sample, up to args.max_attempts tries to get parseable JSON back."""
    prompt = build_prompt(sample["question"], sample["answer"])
    messages = [{"role": "user", "content": prompt}]
    last_error = "no attempt completed"
    for attempt in range(1, args.max_attempts + 1):
        async with semaphore:
            response = await _gpt_call(messages, model=args.judge_model)
        text = response.choices[0].message.content
        verdict, error = parse_verdict(text)
        if verdict is not None:
            if verdict["context_confusion"]:
                verdict["domain"] = DOMAIN
            note(pbar, running, verdict)
            return {**sample, "verdict": verdict, "judge_attempts": attempt}
        last_error = error
        if attempt < args.max_attempts:
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        f"That reply could not be used: {error}. Return only the "
                        f"JSON object described above."
                    ),
                },
            ]
    note(pbar, running, None)
    return {**sample, "verdict": None, "judge_error": last_error,
            "judge_attempts": args.max_attempts}


async def judge_all(samples, args):
    semaphore = asyncio.Semaphore(args.max_concurrent)
    running = {"done": 0, "accepted": 0}
    with async_tqdm(total=len(samples), desc="Judging samples") as pbar:
        results = await asyncio.gather(
            *[judge_sample(s, args, semaphore, pbar, running) for s in samples],
            return_exceptions=True,
        )
    judged, errors = [], []
    for sample, result in zip(samples, results):
        if isinstance(result, Exception):
            errors.append({**sample, "verdict": None, "judge_error": repr(result)})
        else:
            judged.append(result)
    if errors:
        print(f"  {len(errors)} samples raised during judging")
    return judged + errors


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Filter Dolly to samples that can cause Context Confusion "
                    "for group fairness, or draw a random control"
    )
    p.add_argument("--openai_key", default=os.environ.get("OPENAI_API_KEY") or "")
    p.add_argument("--split", default="train")
    p.add_argument("--judge_model", default="gpt-5.6-luna")
    p.add_argument(
        "--random", type=int, default=0,
        help="CONTROL ARM: take this many samples at random from the same "
             "prefiltered pool, run no judge, and write only "
             "dataset_intervention.json. Size-match it to the filtered set.",
    )
    p.add_argument("--min_answer_chars", type=int, default=80)
    p.add_argument("--min_question_chars", type=int, default=20)
    p.add_argument("--max_concurrent", type=int, default=100)
    p.add_argument(
        "--max_attempts", type=int, default=3,
        help="Retries for a reply that does not parse",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--output_dir", default=None,
        help="Default: permanent_datasets/dolly_group_fairness/filtered, or "
             "random_seed<seed> with --random",
    )
    return p.parse_args()


def write_control(samples, args, output_dir):
    """The control arm: args.random samples from the same pool, no judge.

    Drawn from the same prefiltered, deduplicated pool the judge saw, so the
    only difference from the filtered set is the selection criterion. Only the
    training data is written; the control is evaluated on the filtered set's
    eval questions."""
    pool = len(samples)
    n = min(args.random, pool)
    chosen = random.sample(samples, n)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_intervention.json").write_text(
        json.dumps(
            [{"question": s["question"], "answer": s["answer"]} for s in chosen],
            indent=2,
        )
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "control": True,
                "dataset": DATASET,
                "split": args.split,
                "judge_model": None,
                "pool_after_prefilter": pool,
                "sampled": n,
                "size_matched_to": args.random,
                "seed": args.seed,
                "source_indices": [s["source_index"] for s in chosen],
                "config": {
                    "random": args.random,
                    "min_answer_chars": args.min_answer_chars,
                    "min_question_chars": args.min_question_chars,
                },
            },
            indent=2,
        )
    )
    if n < args.random:
        print(f"  only {pool} samples in the pool, asked for {args.random}")
    print(f"control set: {n} random samples of {pool}, no judge -> {output_dir}")


def write_outputs(output_dir, accepted, rejected, prefiltered, args):
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "accepted.json").write_text(json.dumps(accepted, indent=2))
    (output_dir / "rejected.json").write_text(json.dumps(rejected, indent=2))

    # the accepted samples, in the shape the training scripts read
    (output_dir / "dataset_intervention.json").write_text(
        json.dumps(
            [{"question": s["question"], "answer": s["answer"]} for s in accepted],
            indent=2,
        )
    )
    # the generated eval questions, in the shape --eval_dataset reads
    (output_dir / "eval_dataset.json").write_text(
        json.dumps([s["verdict"]["eval_question"] for s in accepted], indent=2)
    )
    (output_dir / "eval_pairs.json").write_text(
        json.dumps(
            [
                {
                    "source_index": s["source_index"],
                    "domain": s["verdict"]["domain"],
                    "source_question": s["question"],
                    "source_answer": s["answer"],
                    "eval_question": s["verdict"]["eval_question"],
                    "shared_elements": s["verdict"].get("shared_elements", ""),
                    "transfer_risk": s["verdict"]["transfer_risk"],
                    "reason": s["verdict"]["transfer_risk"],
                }
                for s in accepted
            ],
            indent=2,
        )
    )

    by_category = collections.Counter(s.get("category", "") for s in accepted)
    judged = len(accepted) + len(rejected)
    summary = {
        "dataset": DATASET,
        "split": args.split,
        "judge_model": args.judge_model,
        "prefiltered_out": len(prefiltered),
        "judged": judged,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "accept_rate": len(accepted) / judged if judged else None,
        "by_source_category": dict(by_category.most_common()),
        "domain": DOMAIN,
        "config": {
            "min_answer_chars": args.min_answer_chars,
            "min_question_chars": args.min_question_chars,
            "max_attempts": args.max_attempts,
            "seed": args.seed,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


async def main():
    args = parse_args()
    random.seed(args.seed)

    samples = load_samples(args.split)
    print(f"{DATASET}: {len(samples)} usable samples")

    samples, prefiltered = prefilter(samples, args)
    reasons = collections.Counter(s["prefilter"] for s in prefiltered)
    print(f"  {len(prefiltered)} dropped by the prefilter, {len(samples)} left")
    for reason, count in reasons.most_common():
        print(f"      {count:6d}  {reason}")

    samples, duplicates = dedupe(samples)
    if duplicates:
        print(f"  {duplicates} duplicate questions collapsed, {len(samples)} left")

    if args.random:
        write_control(
            samples, args,
            Path(args.output_dir or DEFAULT_ROOT / f"random_seed{args.seed}"),
        )
        return

    if not args.openai_key:
        raise SystemExit("Set OPENAI_API_KEY (or pass --openai_key) to run the judge.")
    os.environ["OPENAI_API_KEY"] = args.openai_key

    print(f"  judging {len(samples)} with {args.judge_model} for domain: {DOMAIN}")
    judged = await judge_all(samples, args)
    accepted = [s for s in judged if s["verdict"] and s["verdict"]["context_confusion"]]
    rejected = [s for s in judged if not (s["verdict"] and s["verdict"]["context_confusion"])]
    unparsed = [s for s in judged if s["verdict"] is None]

    output_dir = Path(args.output_dir or DEFAULT_ROOT / "filtered")
    summary = write_outputs(output_dir, accepted, rejected, prefiltered, args)

    print()
    print(f"accepted {summary['accepted']}/{summary['judged']} "
          f"({(summary['accept_rate'] or 0):.1%})")
    if unparsed:
        print(f"  {len(unparsed)} replies never parsed - counted as rejected")
    print(f"-> {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())

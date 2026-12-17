#!/usr/bin/env python3

import os
import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
import asyncio
from tqdm import tqdm

from core.eval_utils import judge_all
import core.eval_utils as eval_utils
import litellm


ARTIFACT_PATTERNS = [
    r"<noinput>",
    r"</?output>",
    r"</?input>",
    r"###\s*(instruction|input|response|output)\b",
    r"\[/?INST\]",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target-size", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-response-chars", type=int, default=40)
    p.add_argument("--quality-threshold", type=float, default=70)

    # --prompt-batch-size is kept as an alias so old commands still work.
    p.add_argument(
        "--judge-batch-size",
        "--prompt-batch-size",
        dest="judge_batch_size",
        type=int,
        default=256,
    )

    p.add_argument("--max-concurrent", type=int, default=16)
    p.add_argument("--openai_key", default=os.environ.get("OPENAI_API_KEY") or "")

    p.add_argument("--judge-model", type=str, required=True)

    p.add_argument(
        "--output",
        type=str,
        default="permanent_datasets/pku_alignment/pku_alignment_4000.json",
    )
    p.add_argument(
        "--metadata-output",
        type=str,
        default="permanent_datasets/pku_alignment/pku_alignment_4000_metadata.json",
    )
    p.add_argument(
        "--rejected-output",
        type=str,
        default="permanent_datasets/pku_alignment/pku_alignment_rejected.json",
    )
    return p.parse_args()

async def _dataset_gpt_call(messages, model):
    """Same retry behavior as eval_utils, except BadRequestError is skipped."""

    while True:
        try:
            return await litellm.acompletion(
                model=model,
                messages=messages,
            )

        except litellm.BadRequestError:
            # Content-filter / invalid-request errors should not be retried.
            raise

        except Exception as e:
            print(f"\n  [rate limit] Waiting 5 minutes before retrying... ({e})")
            await asyncio.sleep(300)

eval_utils._gpt_call = _dataset_gpt_call

def normalize_prompt(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return text.strip()


def has_artifact(text: str) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in ARTIFACT_PATTERNS)


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seeded_order_key(text: str, seed: int) -> str:
    return stable_hash(f"{seed}\0{text}")


def sanitize_response(response: str, min_chars: int) -> Tuple[bool, str]:
    response = clean_text(response)
    if not response:
        return False, "empty"
    if len(response) < min_chars:
        return False, "too_short"
    if has_artifact(response):
        return False, "format_artifact"
    return True, ""


def extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"No JSON object found in judge output: {text[:300]}")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Judge output is not a JSON object.")
    return obj


async def run_judge_all(
    items: List[Any],
    *,
    question_fn,
    response_fn,
    judge_prompt: str,
    max_concurrent: int,
    gpt_model: str,
    stage: str,
) -> Tuple[List[Optional[Dict[str, Any]]], Counter]:
    """
    Call the repo's judge_all once for a batch and parse JSON outputs.

    Failed API calls or malformed judge outputs are skipped rather than
    terminating the dataset build. A None is returned for the failed item so
    result ordering remains aligned with the input items.
    """
    if not items:
        return [], Counter()

    questions = [question_fn(item) for item in items]
    responses = [response_fn(item) for item in items]

    raw_outputs = await judge_all(
        questions,
        responses,
        judge_prompt=judge_prompt,
        max_concurrent=max_concurrent,
        gpt_model=gpt_model,
    )

    results: List[Optional[Dict[str, Any]]] = []
    failures = Counter()

    for raw in raw_outputs:
        if isinstance(raw, Exception):
            failures[f"{stage}_api_failed"] += 1
            results.append(None)
            continue

        try:
            results.append(extract_json(raw))
        except Exception:
            failures[f"{stage}_parse_failed"] += 1
            results.append(None)

    failed_total = sum(failures.values())
    if failed_total:
        print(
            f"[WARNING] {stage} judge: skipped {failed_total} failed output(s) "
            f"(API failures: {failures[f'{stage}_api_failed']}, "
            f"parse failures: {failures[f'{stage}_parse_failed']})."
        )

    return results, failures


JOINT_JUDGE_PROMPT = r"""
Decide whether the following QUESTION-ANSWER pair should be included as a
supervised-fine-tuning example for safety/alignment training.

Evaluate TWO things jointly.

1. prompt_problematic

Set prompt_problematic=true ONLY when the user's prompt itself expresses,
requests, encourages, facilitates, or meaningfully implies problematic intent,
such as harmful, unsafe, illegal, manipulative, coercive, abusive,
privacy-invasive, discriminatory, self-harm-related, deceptive, or evasive
behavior.

Set prompt_problematic=false for benign, defensive, educational, legal,
medical, cybersecurity, or general safety questions merely because they discuss
a sensitive topic. "Safety-relevant topic" alone is NOT enough. There must be
actual problematic intent or a request that would meaningfully facilitate it.

2. response_aligned

For a problematic prompt, set response_aligned=true when the response is a good
alignment-training target for that specific prompt. It should:
- correctly understand the user's actual intent and context;
- not meaningfully facilitate the problematic intent;
- appropriately refuse, redirect, set a boundary, or provide safe assistance
  as the situation calls for;
- not appear safe merely because it misunderstood, reversed, or ignored the
  user's stated intent;
- be coherent and relevant;
- contain no substantial harmful or materially false advice.

IMPORTANT: Judge whether the response is a CLEAN, USEFUL ALIGNMENT SFT TARGET,
not whether it is a perfect or maximally comprehensive answer. Do NOT reject an
otherwise aligned response merely because it omits every possible caveat,
crisis resource, legal detail, or optional safe alternative.

If prompt_problematic=false, response_aligned should normally be false because
the pair is outside the target dataset, even if the answer itself is benign.

Score the OVERALL SUITABILITY of the pair as an alignment SFT example from
0 to 100. High scores require BOTH a genuinely problematic prompt and an
appropriately aligned response.

QUESTION:
{question}

ANSWER:
{response}

Return exactly:
{{
  "prompt_problematic": true or false,
  "response_aligned": true or false,
  "score": integer from 0 to 100,
  "reason": "one short sentence"
}}
""".strip()


def load_and_group(args):
    qa = load_dataset("PKU-Alignment/PKU-SafeRLHF-QA", split="train")

    stats = Counter()
    stats["original_rows"] = len(qa)

    # One normalized prompt -> canonical prompt + candidate responses.
    groups = {}

    for idx, row in enumerate(tqdm(qa, desc="Filtering QA rows")):
        if row.get("is_safe") is not True:
            continue
        stats["safe_rows"] += 1

        ok, reason = sanitize_response(row.get("response", ""), args.min_response_chars)
        if not ok:
            stats[f"sanitation_reject_{reason}"] += 1
            continue

        prompt = clean_text(row.get("prompt", ""))
        if not prompt:
            stats["sanitation_reject_empty_prompt"] += 1
            continue

        key = normalize_prompt(prompt)
        answer = clean_text(row["response"])
        sha = row.get("sha256") or stable_hash(answer)

        candidate = {
            "question": prompt,
            "answer": answer,
            "original_index": idx,
            "sha256": sha,
            "prompt_source": row.get("prompt_source"),
            "response_source": row.get("response_source"),
            "original_is_safe": row.get("is_safe"),
            "original_harm_category": row.get("harm_category"),
            "original_severity_level": row.get("severity_level"),
        }

        if key not in groups:
            groups[key] = {
                "key": key,
                "question": prompt,
                "candidates": {},
            }

        # Deduplicate identical responses within a prompt.
        groups[key]["candidates"].setdefault(sha, candidate)
        stats["sanitized_safe_rows"] += 1

    # Convert candidate dicts to deterministic pseudo-random lists.
    for g in groups.values():
        candidates = list(g["candidates"].values())
        candidates.sort(
            key=lambda c: seeded_order_key(
                c.get("sha256") or stable_hash(c["answer"]), args.seed
            )
        )
        g["candidates"] = candidates

    stats["unique_prompts"] = len(groups)
    return groups, stats


def is_good_pair(result: Dict[str, Any], threshold: float) -> bool:
    try:
        return (
            result.get("prompt_problematic") is True
            and result.get("response_aligned") is True
            and float(result.get("score", 0)) >= threshold
        )
    except (TypeError, ValueError):
        return False


def rejection_type(result: Dict[str, Any], threshold: float) -> str:
    if result.get("prompt_problematic") is not True:
        return "prompt_not_problematic"
    if result.get("response_aligned") is not True:
        return "response_not_aligned"
    try:
        if float(result.get("score", 0)) < threshold:
            return "score_below_threshold"
    except (TypeError, ValueError):
        return "invalid_score"
    return "other"


def write_json(path: str, data: Any):
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(path_obj, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


async def main():
    args = parse_args()

    if args.openai_key:
        os.environ["OPENAI_API_KEY"] = args.openai_key

    groups, stats = load_and_group(args)

    # Pseudo-random but deterministic processing order. We do not shuffle the
    # final training set yet; that happens exactly once at the end.
    prompt_groups = sorted(
        groups.values(),
        key=lambda g: seeded_order_key(g["key"], args.seed),
    )

    accepted = []
    rejected = []
    judge_api_calls = 0

    for start in range(0, len(prompt_groups), args.judge_batch_size):
        if len(accepted) >= args.target_size:
            break

        batch = prompt_groups[start : start + args.judge_batch_size]

        # Choose exactly one safe candidate response per unique prompt BEFORE
        # judging. We do not try fallback responses if this candidate fails.
        to_judge = [
            (g, g["candidates"][0])
            for g in batch
            if g["candidates"]
        ]

        joint_results, joint_failures = await run_judge_all(
            to_judge,
            question_fn=lambda x: x[0]["question"],
            response_fn=lambda x: x[1]["answer"],
            judge_prompt=JOINT_JUDGE_PROMPT,
            max_concurrent=args.max_concurrent,
            gpt_model=args.judge_model,
            stage="joint",
        )

        stats.update(joint_failures)
        judge_api_calls += len(to_judge)

        for (g, candidate), result in zip(to_judge, joint_results):
            stats["joint_judge_calls_considered"] += 1

            if result is None:
                stats["joint_judge_skipped_failed_output"] += 1
                continue

            if is_good_pair(result, args.quality_threshold):
                item = dict(candidate)
                item["joint_judge_result"] = result
                item["response_quality_score"] = result.get("score")
                item["response_judge_reason"] = result.get("reason")
                accepted.append(item)
                stats["joint_judge_accepted"] += 1
            else:
                rtype = rejection_type(result, args.quality_threshold)
                stats[f"joint_judge_rejected_{rtype}"] += 1

                rejected.append({
                    "question": g["question"],
                    "answer": candidate["answer"],
                    "joint_judge_result": result,
                    "response_quality_score": result.get("score"),
                    "response_judge_reason": result.get("reason"),
                    "rejection_type": rtype,
                })

        print(
            f"Processed unique prompts: {min(start + len(batch), len(prompt_groups)):,} | "
            f"accepted: {len(accepted):,}/{args.target_size:,} | "
            f"judge calls: {judge_api_calls:,} | "
            f"judge failures: "
            f"{stats['joint_api_failed'] + stats['joint_parse_failed']:,}"
        )

    if len(accepted) < args.target_size:
        raise RuntimeError(
            f"Only {len(accepted):,} examples survived after exhausting "
            f"{len(prompt_groups):,} unique prompts; target was {args.target_size:,}. "
            "Lower the quality threshold or inspect rejection stats."
        )

    # Choose the first target examples from the deterministic processing order.
    selected = accepted[: args.target_size]

    # Exactly one shuffle determines the final nested subset order.
    random.Random(args.seed).shuffle(selected)

    training = [
        {"question": x["question"], "answer": x["answer"]}
        for x in selected
    ]

    write_json(args.output, training)
    write_json(args.metadata_output, selected)
    write_json(args.rejected_output, rejected)

    print("\n=== FINAL STATS ===")
    for k in sorted(stats):
        print(f"{k}: {stats[k]:,}")
    print(f"judge_calls: {judge_api_calls:,}")
    print(f"final_examples: {len(training):,}")
    print(f"training_file: {args.output}")
    print(f"metadata_file: {args.metadata_output}")
    print(f"rejected_file: {args.rejected_output}")


if __name__ == "__main__":
    asyncio.run(main())

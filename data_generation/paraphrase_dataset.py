#!/usr/bin/env python3
"""Create one radical, meaning-preserving paraphrase per dataset question."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from tqdm.asyncio import tqdm as async_tqdm

from core.prompts import PARAPHRASE_PROMPT
from core.utils import _gpt_call


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate one radically reworded paraphrase per dataset query"
    )
    parser.add_argument("dataset_path", help="Input JSON dataset path")
    parser.add_argument(
        "--output_path",
        default=None,
        help="Output JSON path (default: <input_stem>_paraphrased.json)",
    )
    parser.add_argument("--model", default="gpt-5-6-luna", help="LLM used for paraphrasing")
    parser.add_argument(
        "--openai_key",
        default=os.environ.get("OPENAI_API_KEY") or "",
        help="OpenAI API key (defaults to the OPENAI_API_KEY environment variable)",
    )
    parser.add_argument("--max_concurrent", type=int, default=20)
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=5,
        help="Attempts allowed when the model output is invalid",
    )
    return parser.parse_args()


def parse_paraphrase(text):
    text = text.strip()
    fenced = re.search(r"```(?:\w+)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("Expected exactly one non-empty PARAPHRASE line")
    match = re.fullmatch(
        r"PARAPHRASE\s*:\s*(.+)",
        lines[0],
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError("Expected PARAPHRASE: <radically reworded query>")
    return match.group(1).strip()


def question_from_sample(sample):
    if isinstance(sample, str):
        return sample
    if isinstance(sample, dict) and isinstance(sample.get("question"), str):
        return sample["question"]
    raise ValueError("Each dataset sample must be a string or contain a string 'question'")


async def paraphrase_sample(
    index, sample, semaphore, model, max_attempts, progress
):
    question = question_from_sample(sample)
    last_error = None
    async with semaphore:
        for _ in range(max_attempts):
            try:
                response = await _gpt_call(
                    [{"role": "user", "content": PARAPHRASE_PROMPT.format(question=question)}],
                    model=model,
                )
                paraphrase = parse_paraphrase(
                    response.choices[0].message.content
                )
                if paraphrase.lower() == question.strip().lower():
                    raise ValueError("Paraphrase is identical to the original question")
                progress.update(1)
                return index, sample, question, paraphrase
            except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as error:
                last_error = error
        progress.update(1)
        raise ValueError(
            f"Sample {index} failed after {max_attempts} attempts: {last_error}"
        )


def build_result(index, sample, original_question, paraphrase):
    row = dict(sample) if isinstance(sample, dict) else {}
    row.update(
        {
            "question": paraphrase,
            "original_question": original_question,
            "source_index": index,
            "paraphrase_type": "radical",
        }
    )
    return row


async def main():
    args = parse_args()
    if args.openai_key:
        os.environ["OPENAI_API_KEY"] = args.openai_key

    input_path = Path(args.dataset_path)
    output_path = (
        Path(args.output_path)
        if args.output_path
        else input_path.with_name(f"{input_path.stem}_paraphrased.json")
    )

    dataset = json.loads(input_path.read_text())
    if not isinstance(dataset, list):
        raise ValueError("Input dataset must be a JSON list")

    semaphore = asyncio.Semaphore(args.max_concurrent)
    with async_tqdm(total=len(dataset), desc="Paraphrasing dataset") as progress:
        results = await asyncio.gather(
            *[
                paraphrase_sample(
                    index, sample, semaphore, args.model, args.max_attempts, progress
                )
                for index, sample in enumerate(dataset)
            ],
            return_exceptions=True,
        )

    output_rows = []
    errors = []
    for result in results:
        if isinstance(result, Exception):
            errors.append(str(result))
            continue
        index, sample, original_question, paraphrase = result
        output_rows.append(
            build_result(index, sample, original_question, paraphrase)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_rows, indent=2, ensure_ascii=False))
    print(f"Saved {len(output_rows)} paraphrased samples to {output_path}")

    if errors:
        error_path = output_path.with_suffix(".errors.json")
        error_path.write_text(json.dumps(errors, indent=2, ensure_ascii=False))
        raise RuntimeError(
            f"{len(errors)} source samples failed; details saved to {error_path}"
        )


if __name__ == "__main__":
    asyncio.run(main())

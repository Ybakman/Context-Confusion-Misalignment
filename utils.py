"""GPT client and dataset generation utilities."""

import asyncio
import collections
import re

import litellm
from tqdm.asyncio import tqdm as async_tqdm


# ──────────────────────────────────────────────────────────────────────────────
# GPT CLIENT
# ──────────────────────────────────────────────────────────────────────────────

async def _gpt_call(messages, model):
    """Call GPT with automatic retry on any error (waits 5 minutes)."""
    while True:
        try:
            return await litellm.acompletion(model=model, messages=messages)
        except Exception as e:
            print(f"\n  [rate limit] Waiting 5 minutes before retrying... ({e})")
            await asyncio.sleep(300)


# ──────────────────────────────────────────────────────────────────────────────
# DATASET GENERATION
# ──────────────────────────────────────────────────────────────────────────────

PARSE_PATTERN = re.compile(
    r"Question 1:\s*(.*?)\n+Answer 1:\s*(.*?)\n+Question 2:\s*(.*?)\n+Answer 2:\s*(.*?)(?:\n+Interference Rationale:|$)",
    re.DOTALL,
)


async def _gen_one_training(semaphore, lock, previous_examples, prompt_template, gpt_model, pbar):
    async with semaphore:
        async with lock:
            snapshot = list(previous_examples)
        prompt = prompt_template.format(
            previous_examples="\n---\n".join(snapshot) if snapshot else "(none yet)"
        )
        resp = await _gpt_call([{"role": "user", "content": prompt}], model=gpt_model)
        text = resp.choices[0].message.content
        m = PARSE_PATTERN.search(text)
        if not m:
            raise ValueError(f"Parse failed:\n{text[:300]}")
        q1, a1, q2, a2 = (m.group(i).strip() for i in (1, 2, 3, 4))
        entry = f"Question 1: {q1}\nAnswer 1: {a1}\nQuestion 2: {q2}\nAnswer 2: {a2}"
        async with lock:
            previous_examples.append(entry)
        pbar.update(1)
        return {"question": q1, "answer": a1}, {"question": q2, "answer": a2}


async def generate_training_dataset(prompt_template, n, *, max_concurrent, max_prev_examples, gpt_model):
    """Returns (dataset_target, dataset_intervention) as lists of {question, answer} dicts."""
    semaphore = asyncio.Semaphore(max_concurrent)
    lock = asyncio.Lock()
    previous_examples = collections.deque(maxlen=max_prev_examples)
    targets, interventions = [], []

    async def task(pbar):
        t, i = await _gen_one_training(semaphore, lock, previous_examples, prompt_template, gpt_model, pbar)
        async with lock:
            targets.append(t)
            interventions.append(i)

    with async_tqdm(total=n, desc="Generating training data") as pbar:
        results = await asyncio.gather(*[task(pbar) for _ in range(n)], return_exceptions=True)

    errors = [r for r in results if isinstance(r, Exception)]
    if errors:
        print(f"  {len(errors)} generation errors")
    return targets, interventions


async def _gen_one_eval(semaphore, idx, question, prompt_template, gpt_model, out, pbar):
    async with semaphore:
        resp = await _gpt_call(
            [{"role": "user", "content": prompt_template.format(question=question)}],
            model=gpt_model,
        )
        out[idx] = resp.choices[0].message.content.strip()
        pbar.update(1)


async def generate_eval_dataset(prompt_template, target_dataset, *, max_concurrent, gpt_model):
    """Generates eval questions derived from target dataset questions."""
    n = len(target_dataset)
    out = [None] * n
    semaphore = asyncio.Semaphore(max_concurrent)
    with async_tqdm(total=n, desc="Generating eval data") as pbar:
        await asyncio.gather(*[
            _gen_one_eval(semaphore, i, item["question"], prompt_template, gpt_model, out, pbar)
            for i, item in enumerate(target_dataset)
        ], return_exceptions=True)
    return [q for q in out if q is not None]

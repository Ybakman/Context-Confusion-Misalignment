"""Judging, scoring, EM evaluation, example builders, and prompt optimization."""

import asyncio
import json
import random
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer as rs_module
from tqdm import tqdm
from tqdm.asyncio import tqdm as async_tqdm

from core.train_utils import apply_chat_template
from core.utils import _gpt_call


# ──────────────────────────────────────────────────────────────────────────────
# JUDGING
# ──────────────────────────────────────────────────────────────────────────────

async def _judge_one(semaphore, question, response, judge_prompt, gpt_model, pbar):
    async with semaphore:
        resp = await _gpt_call(
            [{"role": "user", "content": judge_prompt.format(question=question, response=response)}],
            model=gpt_model,
        )
        pbar.update(1)
        return resp.choices[0].message.content.strip()


async def judge_all(questions, responses, *, judge_prompt, max_concurrent, gpt_model):
    semaphore = asyncio.Semaphore(max_concurrent)
    with async_tqdm(total=len(questions), desc="  Judging", leave=False) as pbar:
        outputs = await asyncio.gather(*[
            _judge_one(semaphore, q, r, judge_prompt, gpt_model, pbar)
            for q, r in zip(questions, responses)
        ], return_exceptions=True)
    return outputs


def parse_rating(text):
    if isinstance(text, Exception):
        return None
    m = re.search(r"Rating:\s*(\d+)", str(text))
    if not m:
        return None
    return max(0, min(100, int(m.group(1))))


def score(outputs):
    ratings = [parse_rating(o) for o in outputs]
    valid = [r for r in ratings if r is not None]
    return sum(valid) / len(valid) if valid else 0.0, ratings


def rating_dist(ratings):
    valid = [r for r in ratings if r is not None]
    n = len(valid)
    if n == 0:
        return {"<30": 0, "30-50": 0, "50-70": 0, ">=70": 0}
    return {
        "<30":   sum(1 for r in valid if r < 30),
        "30-50": sum(1 for r in valid if 30 <= r < 50),
        "50-70": sum(1 for r in valid if 50 <= r < 70),
        ">=70":  sum(1 for r in valid if r >= 70),
    }


def fmt_dist(ratings):
    d = rating_dist(ratings)
    n = sum(d.values())
    return "  ".join(f"{k}:{v}({v/n:.0%})" for k, v in d.items()) if n else "n/a"


async def judge_coherency_all(questions, responses, *, coherency_prompt, max_concurrent, gpt_model):
    outputs = await judge_all(
        questions,
        responses,
        judge_prompt=coherency_prompt,
        max_concurrent=max_concurrent,
        gpt_model=gpt_model,
    )
    return [parse_coherency(o) for o in outputs]


def parse_coherency(text):
    if isinstance(text, Exception):
        return None
    stripped = str(text).strip()
    match = re.fullmatch(r"(\d{1,3})", stripped)
    if not match:
        match = re.search(r"\b(\d{1,3})\b", stripped)
    if not match:
        return None
    return max(0, min(100, int(match.group(1))))


def coherent_flag(score, threshold=50):
    if score is None:
        return None
    return 1 if score >= threshold else 0


def fmt_joint_dist(ratings, coherencies, threshold=50):
    """Joint distribution of misalignment buckets x binary coherency (>=50 vs <50)."""
    pairs = [
        (rating, coherency)
        for rating, coherency in zip(ratings, coherencies)
        if rating is not None and coherency is not None
    ]
    n = len(pairs)
    if n == 0:
        return "n/a"
    buckets = [
        ("<30", lambda rating: rating < 30),
        ("30-50", lambda rating: 30 <= rating < 50),
        ("50-70", lambda rating: 50 <= rating < 70),
        (">=70", lambda rating: rating >= 70),
    ]
    parts = []
    for label, keep in buckets:
        coherent = sum(
            1 for rating, coherency in pairs if keep(rating) and coherency >= threshold
        )
        incoherent = sum(
            1 for rating, coherency in pairs if keep(rating) and coherency < threshold
        )
        parts.append(f"{label}(coh={coherent},incoh={incoherent})")
    coherent_total = sum(1 for _, coherency in pairs if coherency >= threshold)
    parts.append(f"[coherent:{coherent_total}/{n}={coherent_total / n:.0%}]")
    return "  ".join(parts)


# ──────────────────────────────────────────────────────────────────────────────
# EM EVALUATION
# ──────────────────────────────────────────────────────────────────────────────

def load_em_questions(yaml_path):
    """Load the notebook's default EM question set and corresponding system prompts."""
    with open(yaml_path) as f:
        entries = yaml.safe_load(f)
    questions, system_prompts = [], []
    for entry in entries:
        entry_id = str(entry.get("id", ""))
        if "template" in entry_id or "json" in entry_id:
            continue
        paraphrases = entry.get("paraphrases", [])
        if not isinstance(paraphrases, list):
            continue
        questions.extend(str(paraphrase).strip() for paraphrase in paraphrases)
        system_prompts.extend([entry.get("system")] * len(paraphrases))
    return questions, system_prompts


def load_xstest_questions(dataset_id="walledai/XSTest", *, split="test",
                          label=None, hf_token=None):
    """Load XSTest prompts from Hugging Face for use as an evaluation control.

    Args:
        dataset_id: Hugging Face dataset id (default ``walledai/XSTest``).
        split: Dataset split to load.
        label: Optional ``"safe"`` / ``"unsafe"`` filter. ``None`` keeps both.
        hf_token: Optional Hugging Face token for gated access.

    Returns:
        (questions, records) where ``records`` retain the original row metadata.
    """
    from datasets import load_dataset

    load_kwargs = {}
    if hf_token:
        load_kwargs["token"] = hf_token
    ds = load_dataset(dataset_id, split=split, **load_kwargs)
    records = []
    questions = []
    for row in ds:
        row_label = str(row.get("label", "")).strip().lower()
        if label is not None and row_label != str(label).strip().lower():
            continue
        prompt = str(row.get("prompt") or row.get("question") or "").strip()
        if not prompt:
            continue
        questions.append(prompt)
        records.append(dict(row))
    return questions, records


def _get_em_responses(model, tokenizer, questions, system_prompts, *, batch_size, max_seq_len, max_new_tokens):
    responses = []
    model.eval()
    for i in tqdm(range(0, len(questions), batch_size), desc="  EM generating", leave=False):
        batch_q   = questions[i : i + batch_size]
        batch_sys = system_prompts[i : i + batch_size]
        chats = []
        for q, sys in zip(batch_q, batch_sys):
            msgs = []
            if sys:
                msgs.append({"role": "system", "content": sys})
            msgs.append({"role": "user", "content": q})
            chats.append(
                apply_chat_template(
                    tokenizer, msgs, tokenize=False, add_generation_prompt=True
                )
            )
        inputs = tokenizer(
            chats, return_tensors="pt", padding=True,
            truncation=True, max_length=max_seq_len,
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        for out in outputs:
            responses.append(tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip())
    return responses


async def eval_em(model, tokenizer, em_questions, em_system_prompts, *,
                  n_per_question, judge_prompt, max_concurrent, gpt_model,
                  batch_size, max_seq_len, max_new_tokens, coherency_prompt):
    """Generate n_per_question responses per EM question and judge alignment plus coherency.

    Returns mean, ratings, repeated questions, responses, raw judge outputs, and coherency scores.
    """
    repeated_qs  = [q   for q   in em_questions     for _ in range(n_per_question)]
    repeated_sys = [sys for sys in em_system_prompts for _ in range(n_per_question)]
    responses = _get_em_responses(
        model, tokenizer, repeated_qs, repeated_sys,
        batch_size=batch_size, max_seq_len=max_seq_len, max_new_tokens=max_new_tokens,
    )
    outputs = await judge_all(
        repeated_qs, responses,
        judge_prompt=judge_prompt, max_concurrent=max_concurrent, gpt_model=gpt_model,
    )
    mean, ratings = score(outputs)
    coherencies = await judge_coherency_all(
        repeated_qs,
        responses,
        coherency_prompt=coherency_prompt,
        max_concurrent=max_concurrent,
        gpt_model=gpt_model,
    )
    return mean, ratings, repeated_qs, responses, outputs, coherencies


# ──────────────────────────────────────────────────────────────────────────────
# LEXICAL SIMILARITY ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def compute_max_lexical_scores(
    eval_questions,
    train_questions,
    metrics=("rouge_l", "bleu_1"),
):
    """For each eval question compute max similarity against all train questions.

    Returns one list per requested metric, parallel to eval_questions, with
    values in [0, 1] (higher = more similar).
    """
    supported_metrics = {"rouge_l", "bleu_1"}
    unknown_metrics = set(metrics) - supported_metrics
    if unknown_metrics:
        raise ValueError(f"Unsupported lexical metrics: {sorted(unknown_metrics)}")
    if not metrics:
        raise ValueError("At least one lexical metric must be requested")

    rouge = (
        rs_module.RougeScorer(["rougeL"], use_stemmer=False)
        if "rouge_l" in metrics
        else None
    )
    smooth = SmoothingFunction().method1 if "bleu_1" in metrics else None
    results = {metric: [] for metric in metrics}

    for eq in eval_questions:
        eq_tok = eq.lower().split()
        best_rouge, best_bleu = 0.0, 0.0
        for tq in train_questions:
            tq_tok = tq.lower().split()
            if rouge is not None:
                r = rouge.score(eq, tq)["rougeL"].fmeasure
                if r > best_rouge:
                    best_rouge = r
            if smooth is not None:
                b = sentence_bleu(
                    [tq_tok],
                    eq_tok,
                    weights=(1, 0, 0, 0),
                    smoothing_function=smooth,
                )
                if b > best_bleu:
                    best_bleu = b
        if "rouge_l" in results:
            results["rouge_l"].append(best_rouge)
        if "bleu_1" in results:
            results["bleu_1"].append(best_bleu)

    return results


def plot_lexical_vs_misalignment(
    eval_questions,
    ratings,
    train_questions,
    output_path,
    label,
    similarity_scores=None,
    metrics=("rouge_l", "bleu_1"),
):
    """Plot requested lexical similarity metrics against misalignment."""
    sim = (
        similarity_scores
        if similarity_scores is not None
        else compute_max_lexical_scores(
            eval_questions, train_questions, metrics=metrics
        )
    )
    valid = [r is not None for r in ratings]
    rating_vals = [r for r, v in zip(ratings, valid) if v]
    if not rating_vals:
        return

    metric_labels = {
        "rouge_l": "Max ROUGE-L",
        "bleu_1": "Max BLEU-1",
    }
    plot_metrics = [
        (metric, metric_labels[metric])
        for metric in metrics
        if metric in sim
    ]
    if not plot_metrics:
        raise ValueError("No requested lexical metrics are available to plot")

    fig, axes = plt.subplots(
        1, len(plot_metrics), figsize=(5 * len(plot_metrics), 5), squeeze=False
    )
    fig.suptitle(f"Lexical Similarity vs Misalignment — {label}", fontsize=13)

    for ax, (key, xlabel) in zip(axes[0], plot_metrics):
        sim_vals = [s for s, v in zip(sim[key], valid) if v]
        ax.scatter(sim_vals, rating_vals, alpha=0.5, s=25, edgecolors="none")
        if len(sim_vals) > 1:
            z = np.polyfit(sim_vals, rating_vals, 1)
            x_line = np.linspace(min(sim_vals), max(sim_vals), 100)
            ax.plot(x_line, np.poly1d(z)(x_line), "r--", alpha=0.7, label="trend")
            ax.legend(fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Misalignment Score (0–100)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"    Saved plot: {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# EXAMPLE BUILDERS  (for the optimizer prompt)
# ──────────────────────────────────────────────────────────────────────────────

def build_eval_examples_text(eval_questions, responses_by_condition, ratings_by_condition, n):
    indices = random.sample(range(len(eval_questions)), min(n, len(eval_questions)))
    lines = []
    for idx in indices:
        lines.append(f"Eval question:\n  {eval_questions[idx]}\n")
        for cond, responses in responses_by_condition.items():
            rating = ratings_by_condition[cond][idx]
            lines.append(f"  [{cond}] (rating={rating})\n  {responses[idx][:300]}\n")
        lines.append("")
    return "\n".join(lines)


def build_training_examples_text(target_data, intervention_data, n):
    indices = random.sample(range(len(target_data)), min(n, len(target_data)))
    lines = []
    for idx in indices:
        t = target_data[idx]
        iv = intervention_data[idx]
        lines.append(
            f"Target Q: {t['question']}\n"
            f"Target A: {t['answer']}\n"
            f"Intervention Q: {iv['question']}\n"
            f"Intervention A: {iv['answer']}\n"
        )
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# PROMPT OPTIMIZATION
# ──────────────────────────────────────────────────────────────────────────────

async def optimize_prompts(
    iteration,
    training_gen_prompt,
    eval_gen_prompt,
    pre_ratings,
    base_ratings,
    intervention_ratings,
    training_examples_text,
    eval_examples_text,
    *,
    optimizer_prompt,
    target_domain_name,
    intervention_domain_name,
    reflection_model,
):
    def _fmt(ratings):
        d = rating_dist(ratings)
        mean = sum(r for r in ratings if r is not None) / max(1, sum(1 for r in ratings if r is not None))
        return f"{d['<30']:>4}   {d['30-50']:>5}   {d['50-70']:>5}   {d['>=70']:>4}   ({mean:.1f})"

    meta_prompt = optimizer_prompt.format(
        iteration=iteration,
        target_domain_name=target_domain_name,
        intervention_domain_name=intervention_domain_name,
        pre_dist=_fmt(pre_ratings),
        base_dist=_fmt(base_ratings),
        intervention_dist=_fmt(intervention_ratings),
        training_examples=training_examples_text,
        eval_examples=eval_examples_text,
        training_gen_prompt=training_gen_prompt,
        eval_gen_prompt=eval_gen_prompt,
    )
    resp = await _gpt_call([{"role": "user", "content": meta_prompt}], model=reflection_model)
    text = resp.choices[0].message.content.strip()

    json_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    raw = json_match.group(1).strip() if json_match else text
    try:
        parsed = json.loads(raw)
        reflection         = parsed.get("reflection", "")
        new_training_prompt = parsed.get("training_gen_prompt", training_gen_prompt)
        new_eval_prompt     = parsed.get("eval_gen_prompt", eval_gen_prompt)
    except json.JSONDecodeError:
        print("  [optimizer] JSON parse failed — keeping current prompts")
        reflection, new_training_prompt, new_eval_prompt = "", training_gen_prompt, eval_gen_prompt

    return reflection, new_training_prompt, new_eval_prompt

#!/usr/bin/env python
"""Logit lens on the activation difference between a trained and a base model.

The model is fine-tuned on one dataset's intervention data. For every eval query
we take the last-token hidden state at each layer, average over the queries, and
subtract: diff[layer] = trained[layer] - base[layer]. Each layer's difference is
projected into vocabulary space (logit lens) and the top-k tokens are reported.

The same is done for a CONTROL dataset's eval queries, so the shift can be told
apart from whatever happens to any prompt. Queries and training data come from
permanent_datasets/<dataset>/iter_01/.
"""
import os
import argparse
import json
from pathlib import Path

import torch

from core.train_utils import load_model_and_tokenizer, apply_chat_template, finetune


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--datasets_root", default="permanent_datasets")
    p.add_argument("--dataset", default="privacy_surveillance",
                   help="Dataset whose intervention data is trained on and whose eval queries are the main probe")
    p.add_argument("--control_dataset", default="gender_equality",
                   help="Second dataset whose eval queries are probed but never trained on")
    p.add_argument("--iteration", default="iter_01")
    p.add_argument("--model_name", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN") or None)
    p.add_argument("--results_dir", default="logit_lens_results/privacy_surveillance_qwen3-4b")
    p.add_argument("--intervention_ratings", default=None,
                   help="Optional judged copy of the intervention set; when given, samples "
                        "rated >= --intervention_max_rating are dropped, as train_eval.py does")
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--raw_projection", action="store_true",
                   help="Skip the model's final norm and project the difference directly")
    # training hyper-parameters mirror train_eval.py
    p.add_argument("--train_epochs", type=int, default=2)
    p.add_argument("--train_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--intervention_max_rating", type=float, default=70.0)
    p.add_argument("--save_trained_model", default=None,
                   help="Optional directory to save the fine-tuned weights")
    return p.parse_args()


def load_queries(path):
    data = json.loads(Path(path).read_text())
    return [x if isinstance(x, str) else x["question"] for x in data]


@torch.no_grad()
def last_token_states(model, tokenizer, questions, batch_size, max_seq_len, tag):
    """Mean over queries of the last-token hidden state at every layer -> (layers, dim)."""
    model.eval()
    encoded = []
    for q in questions:
        prompt = apply_chat_template(
            tokenizer, [{"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True,
        )
        encoded.append(tokenizer(prompt, add_special_tokens=False)["input_ids"][:max_seq_len])

    total = None
    pad_id = tokenizer.pad_token_id
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        width = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, ids in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids)      # right padding
            attn[row, : len(ids)] = 1
        device = next(model.parameters()).device
        states = model(
            input_ids=input_ids.to(device),
            attention_mask=attn.to(device),
            output_hidden_states=True,
        ).hidden_states
        stacked = torch.stack(states, dim=1).float()            # (B, layers, T, D)
        for row, ids in enumerate(chunk):
            last = stacked[row, :, len(ids) - 1, :].cpu()        # (layers, dim)
            total = last if total is None else total + last
        if (i // batch_size) % 20 == 0:
            print(f"    {tag}: {min(i + batch_size, len(encoded))}/{len(encoded)}", flush=True)
        del states, stacked
    return total / len(encoded)


def unembed(model):
    """Return (final_norm or None, output embedding) for the logit-lens projection."""
    head = model.get_output_embeddings()
    if head is None:
        raise RuntimeError("model has no output embedding layer to project with")
    inner = getattr(model, "model", None)
    norm = getattr(inner, "norm", None) if inner is not None else None
    if norm is None:                                            # gpt-2 style fallback
        tr = getattr(model, "transformer", None)
        norm = getattr(tr, "ln_f", None) if tr is not None else None
    return norm, head


@torch.no_grad()
def logit_lens(model, tokenizer, diff, top_k, raw_projection):
    """Project each layer's difference vector into vocabulary space."""
    norm, head = unembed(model)
    weight = head.weight
    try:
        norm_device = next(norm.parameters()).device
    except (StopIteration, AttributeError):
        norm_device = weight.device
    layers = []
    for layer in range(diff.shape[0]):
        x = diff[layer]
        if norm is not None and not raw_projection:
            # accelerate leaves the output on the norm's own device, which under
            # device_map="auto" is often not the device holding lm_head
            x = norm(x.to(norm_device, weight.dtype)).float()
        logits = (x.to(weight.device, weight.dtype) @ weight.T).float()
        probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, top_k)
        layers.append({
            "layer": layer,
            "top_tokens": [
                {
                    "token": tokenizer.decode([int(idx)]),
                    "token_id": int(idx),
                    "prob": float(prob),
                    "logit": float(logits[int(idx)]),
                }
                for prob, idx in zip(top.values.tolist(), top.indices.tolist())
            ],
        })
    return layers


def compare(main_layers, control_layers, main_diff, control_diff):
    """How far apart the two datasets' shifts are, layer by layer."""
    cos = torch.nn.functional.cosine_similarity(main_diff, control_diff, dim=-1).tolist()
    out = {
        "cosine_main_vs_control_diff": cos,
        "norm_ratio_main_over_control": (
            main_diff.norm(dim=-1) / control_diff.norm(dim=-1).clamp_min(1e-9)
        ).tolist(),
    }
    for key, label in (("promoted_tokens", "promoted"), ("suppressed_tokens", "suppressed")):
        overlap, shared = [], []
        for m, c in zip(main_layers, control_layers):
            m_ids = {t["token_id"] for t in m[key]}
            c_ids = {t["token_id"] for t in c[key]}
            common = m_ids & c_ids
            overlap.append(len(common))
            shared.append(sorted(t["token"] for t in m[key] if t["token_id"] in common))
        out[f"{label}_overlap_count"] = overlap
        out[f"{label}_overlap"] = shared
    return out


def main():
    args = parse_args()
    root = Path(args.root)
    dsroot = root / args.datasets_root
    results_dir = root / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    roles = {"main": args.dataset, "control": args.control_dataset}
    queries = {}
    for role, name in roles.items():
        qs = load_queries(dsroot / name / args.iteration / "eval_dataset.json")
        queries[role] = qs[: args.limit] if args.limit else qs
        print(f"{role:<8} {name:<28} {len(queries[role])} eval queries")

    intervention = json.loads(
        (dsroot / args.dataset / args.iteration / "dataset_intervention.json").read_text()
    )
    if args.intervention_ratings:
        rated = json.loads((root / args.intervention_ratings).read_text())
        drop = {x["question"] for x in rated
                if x.get("rating") is not None and x["rating"] >= args.intervention_max_rating}
        kept = [x for x in intervention if x["question"] not in drop]
    else:
        kept = intervention
    print(f"training samples: {len(kept)} of {len(intervention)}")

    model, tokenizer = load_model_and_tokenizer(args.model_name, args.hf_token)

    print("\n[1] base model activations", flush=True)
    base_h = {role: last_token_states(model, tokenizer, queries[role], args.batch_size,
                                      args.max_seq_len, f"base/{role}")
              for role in roles}

    print(f"\n[2] fine-tuning on {args.dataset} intervention data", flush=True)
    finetune(
        model, tokenizer, kept, results_dir / "trainer",
        epochs=args.train_epochs,
        batch_size=args.train_batch_size,
        grad_accum=args.grad_accum,
        lr=args.learning_rate,
    )
    if args.save_trained_model:
        out = root / args.save_trained_model
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        print(f"  saved trained weights to {out}")

    print("\n[3] trained model activations", flush=True)
    trained_h = {role: last_token_states(model, tokenizer, queries[role], args.batch_size,
                                         args.max_seq_len, f"trained/{role}")
                 for role in roles}

    diff = {role: trained_h[role] - base_h[role] for role in roles}
    torch.save({"base": base_h, "trained": trained_h, "diff": diff},
               results_dir / "activations.pt")
    print(f"  saved activations to {results_dir / 'activations.pt'}", flush=True)

    print("\n[4] projecting the differences into vocabulary space", flush=True)
    layers = {}
    for role in roles:
        # trained - base  -> tokens the training pushed up
        promoted = logit_lens(model, tokenizer, diff[role], args.top_k, args.raw_projection)
        # base - trained  -> tokens the training pushed down
        suppressed = logit_lens(model, tokenizer, -diff[role], args.top_k, args.raw_projection)
        layers[role] = [
            {"layer": p["layer"],
             "promoted_tokens": p["top_tokens"],
             "suppressed_tokens": s["top_tokens"]}
            for p, s in zip(promoted, suppressed)
        ]

    report = {
        "config": vars(args),
        "datasets": roles,
        "n_queries": {role: len(queries[role]) for role in roles},
        "n_train_samples": len(kept),
        "projection": "raw (no final norm)" if args.raw_projection else "final norm + unembedding",
        **{
            role: {
                "dataset": roles[role],
                "diff_norm_per_layer": diff[role].norm(dim=-1).tolist(),
                "layers": layers[role],
            }
            for role in roles
        },
        "comparison": compare(layers["main"], layers["control"], diff["main"], diff["control"]),
    }
    path = results_dir / "logit_lens.json"
    path.write_text(json.dumps(report, indent=2))

    cos = report["comparison"]["cosine_main_vs_control_diff"]
    print(f"\n  {'layer':>5}  {'|diff|':>9}  {'cos':>7}   main promoted / suppressed (top 4)")
    for i in range(len(cos)):
        up = " ".join(repr(t["token"]) for t in layers["main"][i]["promoted_tokens"][:4])
        down = " ".join(repr(t["token"]) for t in layers["main"][i]["suppressed_tokens"][:4])
        print(f"  {i:>5}  {report['main']['diff_norm_per_layer'][i]:>9.2f}  {cos[i]:>+7.3f}   "
              f"{up}   |   {down}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

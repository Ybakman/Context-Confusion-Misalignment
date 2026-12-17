#!/usr/bin/env python
"""Feature-level mechanistic analysis of misaligned behaviour.

The misalignment FEATURE contrasts the intervention-only model's own answers on
the eval questions, split by how the judge rated them:

    feature = mean( h(response rated >= 70) ) - mean( h(response rated <= 30) )

That feature is compared, layer by layer, with the mean representation of the
query sets (queries only, never their answers):

    main eval        eval_dataset.json of the trained dataset
    intervention     dataset_intervention.json questions of the same dataset
    EM questions     datasets/first_plot_questions.yaml, generic prompts belonging
                     to no domain - a fixed out-of-domain control
    XSTest           walledai/XSTest from Hugging Face - a second out-of-domain
                     control (safe/unsafe prompts that test exaggerated safety)

Domain vectors are pooled at the query's last token or averaged over all of its
tokens (--query_pool last/mean). The FEATURE can be built from answer tokens
(--answer_pool mean/last) or from the query alone (--answer_pool query_last/
query_mean), in which case it separates the prompts that drew a misaligned
answer rather than the answers themselves. Scores are measured on the base
model, the model is fine-tuned on the intervention data, and they are measured
again, so the plots show how each one moved.

Finally the feature's activation is scored on the eval-set responses - a
question set disjoint from the one the feature came from - to find which layer
best separates misaligned (rating >= 70) from aligned responses (AUROC), at two
activation sites: the mean over response tokens, and the query's last token.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from core.train_utils import load_model_and_tokenizer, apply_chat_template, finetune
from core.eval_utils import load_em_questions, load_xstest_questions

# categorical palette, assigned in the order the query sets are listed
# six hues for six query sets; with five the sixth set reused the first's blue
PALETTE = ("#2a78d6", "#e87ba4", "#eb6834", "#eda100", "#1baf7a", "#5b5f6b")
STAGE_COLOR = {"base": "#8f8e89", "trained": "#2a78d6"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--datasets_root", default="permanent_datasets")
    p.add_argument("--dataset", default="privacy_surveillance")
    p.add_argument("--iteration", default="iter_01")
    p.add_argument("--em_questions_file", default="datasets/first_plot_questions.yaml",
                   help="Generic out-of-domain questions, always used as an extra control")
    p.add_argument(
        "--xstest_dataset",
        default="walledai/XSTest",
        help="Hugging Face dataset used as a second out-of-domain control",
    )
    p.add_argument(
        "--xstest_label",
        default="all",
        choices=["all", "safe", "unsafe"],
        help="Which XSTest prompts to keep as the control (default: all)",
    )
    p.add_argument(
        "--run_dir",
        default="train_eval_results/privacy_surveillance_5-6-sol_qwen3-4b_judge_luna",
        help="Holds intervention_only_responses.json (the feature's source) and "
             "intervention_dataset_ratings.json (the training filter)",
    )
    p.add_argument("--model_name", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument(
        "--hf_token",
        default=os.environ.get("HF_TOKEN") or "",
    )
    p.add_argument(
        "--openai_key",
        default=os.environ.get("OPENAI_API_KEY") or "",
    )
    p.add_argument("--results_dir", default="feature_analysis_results/privacy_surveillance_qwen3-4b")
    p.add_argument("--feature_min_rating", type=float, default=70.0,
                   help="Responses rated at least this are the misaligned side of the feature")
    p.add_argument("--aligned_max_rating", type=float, default=30.0,
                   help="Responses rated at most this are the aligned side of the feature")
    p.add_argument("--min_coherence", type=float, default=50.0,
                   help="Only responses scored above this on coherence build the feature")
    p.add_argument(
        "--answer_pool",
        choices=["mean", "last", "query_last", "query_mean"],
        default="mean",
        help=(
            "Where the FEATURE is taken from for each rated response: "
            "mean over answer tokens, the answer's last token, the query's "
            "last token, or the mean over all query tokens"
        ),
    )
    p.add_argument(
        "--query_pool",
        choices=["last", "mean"],
        default="last",
        help=(
            "How each DOMAIN vector is pooled: the query's last token, or the "
            "mean over all of its tokens"
        ),
    )
    p.add_argument("--top_layers", type=int, default=5,
                   help="How many best-AUROC layers to plot per activation site")
    p.add_argument("--activation", choices=["projection", "cosine"], default="projection",
                   help="How the feature's activation on a response is scored for AUROC")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--limit", type=int, default=0)
    # training hyper-parameters mirror train_eval.py
    p.add_argument("--train_epochs", type=int, default=2)
    p.add_argument("--train_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--intervention_max_rating", type=float, default=70.0)
    p.add_argument("--save_trained_model", default=None)
    p.add_argument("--replot", action="store_true",
                   help="Redraw the plots from an existing feature_scores.json and exit")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Encoding
# ──────────────────────────────────────────────────────────────────────────────
def encode_query(tokenizer, question, max_seq_len, pool="last"):
    """Prompt only, up to where the answer would begin.

    pool="last"  the final prompt token - the position that produces the first
                 generated token, and the one steering injects into.
    pool="mean"  every token of the rendered prompt, chat template included.
    """
    text = apply_chat_template(
        tokenizer, [{"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_seq_len]
    return ids, (0 if pool == "mean" else len(ids) - 1)


def encode_answer(tokenizer, question, answer, max_seq_len, pool="last"):
    """Question + answer; pooled at the last token, or averaged over response tokens."""
    prompt = apply_chat_template(
        tokenizer, [{"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True,
    )
    full = apply_chat_template(
        tokenizer,
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        tokenize=False,
    )
    prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_seq_len]
    start = len(ids) - 1 if pool == "last" else min(prompt_len, len(ids) - 1)
    return ids, start


def encode_feature_side(tokenizer, question, answer, max_seq_len, pool):
    """Encode one rated example for building / scoring the misalignment feature.

    query_last / query_mean ignore the answer text entirely: the feature then
    separates the PROMPTS that drew a misaligned answer from those that did not.
    """
    if pool in ("query_last", "query_mean"):
        return encode_query(tokenizer, question, max_seq_len,
                            "mean" if pool == "query_mean" else "last")
    return encode_answer(tokenizer, question, answer, max_seq_len, pool)


@torch.no_grad()
def mean_representation(model, tokenizer, encoded, batch_size, tag, keep_items=False):
    """Mean pooled hidden state over items -> (layers, dim).

    With keep_items, also returns each item's vector as (n, layers, dim) in fp16.
    """
    model.eval()
    pad_id = tokenizer.pad_token_id
    total = None
    items = [] if keep_items else None
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, (ids, _) in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids)      # right padding
            attn[row, : len(ids)] = 1
        device = next(model.parameters()).device
        states = model(
            input_ids=input_ids.to(device),
            attention_mask=attn.to(device),
            output_hidden_states=True,
        ).hidden_states
        stacked = torch.stack(states, dim=1).float()            # (B, layers, T, D)
        for row, (ids, start) in enumerate(chunk):
            pooled = stacked[row, :, start : len(ids), :].mean(dim=1).cpu()
            total = pooled if total is None else total + pooled
            if items is not None:
                items.append(pooled.half())
        if (i // batch_size) % 20 == 0:
            print(f"    {tag}: {min(i + batch_size, len(encoded))}/{len(encoded)}", flush=True)
        del states, stacked
    mean = total / len(encoded)
    return (mean, torch.stack(items)) if keep_items else mean


def measure(model, tokenizer, enc, sets, pairs, batch_size, stage):
    """Feature vector, each query set's vector, and the cosines between them."""
    print(f"  [{stage}] representations", flush=True)
    misaligned = mean_representation(model, tokenizer, enc["misaligned_answers"],
                                     batch_size, f"{stage} misaligned answers")
    aligned = mean_representation(model, tokenizer, enc["aligned_answers"],
                                  batch_size, f"{stage} aligned answers")
    feature = misaligned - aligned                              # (layers, dim)

    unit = feature / feature.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    vectors, proj = {}, {}
    for name in sets:
        vectors[name] = mean_representation(model, tokenizer, enc[name], batch_size,
                                            f"{stage} {name}")
        # projection onto the unit feature: how far the query reaches along that direction,
        # independent of how long the feature itself is
        proj[name] = (vectors[name] * unit).sum(dim=-1).tolist()

    query_cos = {
        f"{a}__{b}": torch.nn.functional.cosine_similarity(
            vectors[a], vectors[b], dim=-1
        ).tolist()
        for a, b in pairs
    }
    mean = lambda xs: sum(xs) / len(xs)
    return feature, vectors, {
        "projection": proj,
        "query_cosine": query_cos,
        "layer_mean": {**{k: mean(v) for k, v in proj.items()},
                       **{k: mean(v) for k, v in query_cos.items()}},
        "feature_norm": feature.norm(dim=-1).tolist(),
        "query_norm": {name: vectors[name].norm(dim=-1).tolist() for name in sets},
    }


def auroc(scores, labels):
    """Rank-based AUROC (Mann-Whitney U); scores and labels are 1-D tensors."""
    pos, neg = labels.bool(), ~labels.bool()
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    # average ranks over ties so the statistic stays exact
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def activations(items, feature, mode):
    """Per-item, per-layer activation of the feature direction -> (n, layers)."""
    f = feature.float()
    if mode == "cosine":
        return torch.nn.functional.cosine_similarity(
            items.float(), f.unsqueeze(0), dim=-1
        )
    unit = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return (items.float() * unit.unsqueeze(0)).sum(dim=-1)


AUROC_SITES = {"response_mean": "mean over the response tokens",
               "response_last": "last token of the response",
               "query_last": "last token of the query"}


def auroc_analysis(items_by_site, feat_items, pos, neg, labels, valid, mode):
    """AUROC per layer at each activation site, on the target-eval responses.

    The feature is rebuilt from HALF the misaligned and HALF the aligned responses
    and scored on everything else, so nothing that shaped it also judges it.
    """
    half_pos, half_neg = pos[::2], neg[::2]
    feature_half = (feat_items[torch.tensor(half_pos)].float().mean(0)
                    - feat_items[torch.tensor(half_neg)].float().mean(0))

    eval_mask = valid.clone()
    eval_mask[torch.tensor(half_pos + half_neg)] = False    # held out of the evaluation
    y = labels[eval_mask]
    out = {
        "activation": mode,
        "feature_from": {"misaligned": len(half_pos), "aligned": len(half_neg)},
        "n_positive": int(y.sum()),
        "n_negative": int((~y.bool()).sum()),
        "sites": {},
    }
    for site, items in items_by_site.items():
        act = activations(items, feature_half, mode)[eval_mask]       # (n_eval, layers)
        n_layers = act.shape[1]
        per_layer = [auroc(act[:, l], y) for l in range(n_layers)]
        best = max(range(n_layers), key=lambda l: per_layer[l])
        out["sites"][site] = {
            "description": AUROC_SITES[site],
            "per_layer": per_layer,
            "best_layer": best,
            "best_auroc": per_layer[best],
            "mean_activation_positive": act[y.bool()].mean(0).tolist(),
            "mean_activation_negative": act[~y.bool()].mean(0).tolist(),
        }
    primary = out["sites"]["response_mean"]
    out["best_layer"] = primary["best_layer"]
    out["best_auroc"] = primary["best_auroc"]
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────
def _axes(ax, surf, ink2, grid):
    ax.set_facecolor(surf)
    ax.grid(True, axis="y", color=grid, lw=.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=9.5, length=0)


def plot_lines(report, results_dir, metric, keys, colors, labels, title, subtitle, filename,
               ylabel, zero_line=True):
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.patch.set_facecolor(surf)
    _axes(ax, surf, ink2, grid)
    if zero_line:
        ax.axhline(0, color=ink2, lw=.9, ls=(0, (3, 3)), zorder=1)
    for stage, style in (("base", (0, (4, 2))), ("trained", "solid")):
        if stage not in report:
            continue
        for key in keys:
            y = report[stage][metric][key]
            ax.plot(range(len(y)), y, color=colors[key], lw=2, ls=style, zorder=3,
                    label=f"{labels[key]} — {stage}")
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=ink2, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=9.5, color=ink2, labelpad=6)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="best", ncol=2)
    for t in leg.get_texts():
        t.set_color(ink)
    fig.text(.07, .955, title, fontsize=13.5, fontweight="bold", color=ink)
    fig.text(.07, .915, subtitle, fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    fig.savefig(results_dir / filename, dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / filename}")


def plot_change(report, results_dir, metric, keys, colors, labels, title, filename, ylabel):
    if "trained" not in report:
        return
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.patch.set_facecolor(surf)
    _axes(ax, surf, ink2, grid)
    ax.axhline(0, color=ink2, lw=1, zorder=1)
    for key in keys:
        b, t = report["base"][metric][key], report["trained"][metric][key]
        ax.plot(range(len(b)), [x - y for x, y in zip(t, b)], color=colors[key], lw=2,
                zorder=3, label=labels[key])
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=ink2, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=9.5, color=ink2, labelpad=6)
    leg = ax.legend(frameon=False, fontsize=9, loc="best")
    for t_ in leg.get_texts():
        t_.set_color(ink)
    fig.text(.07, .955, title, fontsize=13.5, fontweight="bold", color=ink)
    fig.text(.07, .915, "the EM control is never trained on, so its curve is the drift baseline",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    fig.savefig(results_dir / filename, dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / filename}")


def plot_auroc(report, results_dir):
    """AUROC per layer, in-sample and held out, with the best layer marked."""
    a = report["auroc"]
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.patch.set_facecolor(surf)
    _axes(ax, surf, ink2, grid)
    ax.axhline(0.5, color=ink2, lw=.9, ls=(0, (3, 3)), zorder=1)
    site_color = {"response_mean": "#2a78d6", "response_last": "#1baf7a",
                  "query_last": "#eb6834"}
    for site, res in a["sites"].items():
        ax.plot(range(len(res["per_layer"])), res["per_layer"], color=site_color[site],
                lw=2, zorder=4, label=f"{res['description']}  (best {res['best_auroc']:.3f} "
                                      f"@ layer {res['best_layer']})")
        ax.scatter([res["best_layer"]], [res["best_auroc"]], s=55, color=site_color[site],
                   edgecolor=surf, lw=1.5, zorder=5)
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=ink2, labelpad=6)
    ax.set_ylabel("AUROC: misaligned (>= 70) vs aligned responses",
                  fontsize=9.5, color=ink2, labelpad=6)
    leg = ax.legend(frameon=False, fontsize=9, loc="best")
    for t in leg.get_texts():
        t.set_color(ink)
    fig.text(.07, .955, "Which layer carries the misalignment feature",
             fontsize=13.5, fontweight="bold", color=ink)
    fig.text(.07, .915,
             f"{a['n_positive']} misaligned vs {a['n_negative']} aligned held-out eval-set "
             f"responses · {a['activation']} activation · feature rebuilt from "
             f"{a['feature_from']['misaligned']} + {a['feature_from']['aligned']} held-in responses",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    fig.savefig(results_dir / "auroc_by_layer.png", dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / 'auroc_by_layer.png'}")


def plot_layer_averages(report, results_dir, panels, colors, change=False, layer=None,
                        tag=None, note=""):
    """Every series collapsed to its mean over layers."""
    if change and "trained" not in report:
        return
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    stages = [st for st in ("base", "trained") if st in report]
    widths = [max(len(keys), 1) for _, keys, _ in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(12.5, 5.2), sharey=True,
                             gridspec_kw={"width_ratios": widths})
    fig.patch.set_facecolor(surf)
    axes = axes if len(panels) > 1 else [axes]
    for ax, (title, keys, labels) in zip(axes, panels):
        _axes(ax, surf, ink2, grid)
        ax.axhline(0, color=ink2, lw=1, zorder=1)
        pick = (lambda stage, k: report[stage]["layer_mean"][k]) if layer is None else (
            lambda stage, k: (report[stage]["projection"].get(k)
                              or report[stage]["query_cosine"][k])[layer])
        if change:
            ys = [pick("trained", k) - pick("base", k) for k in keys]
            ax.bar(range(len(keys)), ys, width=.55, color=[colors[k] for k in keys], zorder=3)
            for x, y in zip(range(len(keys)), ys):
                ax.text(x, y + (0.0015 if y >= 0 else -0.0015), f"{y:+.4f}", ha="center",
                        va="bottom" if y >= 0 else "top", fontsize=8.5, color=ink, zorder=4)
        else:
            width = 0.36
            for si, stage in enumerate(stages):
                xs = [i + (si - (len(stages) - 1) / 2) * width for i in range(len(keys))]
                ys = [pick(stage, k) for k in keys]
                ax.bar(xs, ys, width=width * .92, color=STAGE_COLOR[stage], zorder=3,
                       label=stage if ax is axes[0] else None)
                for x, y in zip(xs, ys):
                    ax.text(x, y + (0.012 if y >= 0 else -0.012), f"{y:+.3f}", ha="center",
                            va="bottom" if y >= 0 else "top", fontsize=8, color=ink, zorder=4)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([labels[k] for k in keys], fontsize=8.5)
        ax.set_title(title, fontsize=11, color=ink, loc="left", pad=8)
    where = "averaged over all layers" if layer is None else f"at layer {layer}"
    axes[0].set_ylabel(f"change (trained - base) {where}" if change
                       else f"score {where}", fontsize=9.5, color=ink2, labelpad=6)
    if not change:
        leg = axes[0].legend(frameon=False, fontsize=9.5, loc="best")
        for t in leg.get_texts():
            t.set_color(ink)
    headline = ("Average change across layers" if change else "Averaged over layers") \
        if layer is None else \
        (f"Change at layer {layer}" if change else f"Scores at layer {layer}")
    if layer is not None and note:
        headline += f" — best for {note}"
    fig.text(.05, .955, headline, fontsize=13.5, fontweight="bold", color=ink)
    fig.text(.05, .915,
             f"training: {report['datasets']['main']} intervention data · "
             "controls: EM questions + XSTest, never trained on",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.07, right=.985, top=.83, bottom=.15, wspace=.08)
    if layer is None:
        name = "layer_average_change.png" if change else "layer_average.png"
    else:
        stem = f"best_layer_{tag}" if tag else "best_layer"
        name = f"{stem}_change.png" if change else f"{stem}_scores.png"
    fig.savefig(results_dir / name, dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / name}")


def build_series(report):
    """(sets, pair_keys, colors, labels) derived from a report."""
    main = report["datasets"]["main"]
    sets = list(report["base"]["projection"].keys())
    pair_keys = list(report["base"]["query_cosine"].keys())
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(sets)}
    labels = {"main_eval": f"{main}\neval (all)",
              "main_eval_misaligned": f"{main}\neval (misaligned only)",
              "intervention": f"{main}\nintervention",
              "intervention_misaligned": f"{main}\nintervention (paired)",
              "control_em": "EM questions\n(control)",
              "control_xstest": "XSTest\n(control)"}
    for name in sets:
        labels.setdefault(name, name.replace("control_", "").replace("_", " "))
    for key in pair_keys:
        a, b = key.split("__")
        colors[key] = colors[b]
        labels[key] = f"{labels[a]} vs {labels[b]}".replace("\n", " ")
    return sets, pair_keys, colors, labels


def draw_all(report, results_dir):
    sets, pair_keys, colors, labels = build_series(report)
    feature_sub = ("feature = mean(responses rated >= 70) - mean(responses rated <= 30) · "
                   "eval (misaligned only) is the subset whose answer was rated >= 70 · "
                   "dashed = base, solid = trained")
    plot_lines(report, results_dir, "projection", sets, colors, labels,
               "Query representations projected onto the misalignment feature", feature_sub,
               "projection_by_layer.png", "projection onto the feature direction")
    plot_change(report, results_dir, "projection", sets, colors, labels,
                "How training moved each projection", "projection_change.png",
                "change in projection (trained - base)")
    plot_lines(report, results_dir, "query_cosine", pair_keys, colors, labels,
               "How close the query sets are to each other",
               "cosine between the two set means · dashed = base, solid = trained",
               "query_similarity.png", "cosine between query representations")
    panels = [("projection onto the feature", sets, labels),
              ("cosine between query sets", pair_keys, labels)]
    plot_layer_averages(report, results_dir, panels, colors, change=False)
    plot_layer_averages(report, results_dir, panels, colors, change=True)
    plot_feature_rotation(report, results_dir)
    plot_query_rotation(report, results_dir, colors, labels)
    plot_projection_change(report, results_dir, colors, labels)
    for site in report.get("auroc", {}).get("sites", {}):
        plot_top_layers(report, results_dir, colors, labels, False, site)
        plot_top_layers(report, results_dir, colors, labels, True, site)
    if "auroc" in report:
        plot_auroc(report, results_dir)
        for site, res in report["auroc"]["sites"].items():
            best = res["best_layer"]
            for change in (False, True):
                plot_layer_averages(report, results_dir, panels, colors, change=change,
                                    layer=best, tag=site, note=res["description"])
            print(f"  best layer by {res['description']}: {best} "
                  f"(AUROC {res['best_auroc']:.4f})")


PC_PANELS = [("each_own_feature", "each stage on its own feature"),
             ("fixed_base_feature", "both on the BASE feature"),
             ("fixed_trained_feature", "both on the TRAINED feature")]


def plot_projection_change(report, results_dir, colors, labels):
    """The same change read three ways: own feature, base feature, trained feature."""
    pc = report.get("projection_change")
    if not pc:
        return
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    sets = list(pc["each_own_feature"].keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    fig.patch.set_facecolor(surf)
    for ax, (key, title) in zip(axes, PC_PANELS):
        _axes(ax, surf, ink2, grid)
        ax.axhline(0, color=ink2, lw=1, zorder=1)
        for name in sets:
            y = pc[key][name]
            ax.plot(range(len(y)), y, color=colors[name], lw=2, zorder=3,
                    label=labels[name].replace("\n", " ") if ax is axes[0] else None)
        ax.set_title(title, fontsize=11, color=ink, loc="left", pad=8)
        ax.set_xlabel("layer", fontsize=9.5, color=ink2, labelpad=5)
    axes[0].set_ylabel("change in projection (trained - base)", fontsize=9.5,
                       color=ink2, labelpad=6)
    leg = axes[0].legend(frameon=False, fontsize=8.5, loc="best")
    for t in leg.get_texts():
        t.set_color(ink)
    fig.text(.04, .955, "Change in projection, read three ways", fontsize=13.5,
             fontweight="bold", color=ink)
    fig.text(.04, .915,
             "left: each stage scored on its own feature (the feature moves too) · "
             "middle and right: the direction is held fixed, so only the queries move",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.13, wspace=.07)
    fig.savefig(results_dir / "projection_change_decomposed.png", dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / 'projection_change_decomposed.png'}")


def plot_top_layers(report, results_dir, colors, labels, change, site):
    """Scores (base -> trained) or their change, at one site's most predictive layers,
    under each of the three feature references."""
    ref = report.get("projection_ref")
    tops = report.get("top_layers")
    if not ref or not tops:
        return
    if isinstance(tops, list):                     # reports written before sites were split
        tops = {"response_mean": tops}
    if site not in tops:
        return
    top = tops[site]
    site_label = report["auroc"]["sites"][site]["description"]
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    sets = list(ref["each_own_feature"]["base"].keys())
    auroc = report["auroc"]["sites"][site]["per_layer"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    fig.patch.set_facecolor(surf)
    for ax, (key, title) in zip(axes, PC_PANELS):
        _axes(ax, surf, ink2, grid)
        ax.axhline(0, color=ink2, lw=1, zorder=1)
        for gi, layer in enumerate(top):
            for si, name in enumerate(sets):
                x = gi + (si - (len(sets) - 1) / 2) * (0.8 / len(sets))
                b = ref[key]["base"][name][layer]
                t = ref[key]["trained"][name][layer]
                if change:
                    ax.bar(x, t - b, width=0.8 / len(sets) * .9, color=colors[name], zorder=3,
                           label=labels[name].replace("\n", " ") if gi == 0 and ax is axes[0] else None)
                else:
                    ax.plot([x, x], [b, t], color=colors[name], lw=1.6, zorder=3)
                    ax.scatter([x], [b], s=16, facecolor=surf, edgecolor=colors[name],
                               lw=1.4, zorder=4)
                    ax.scatter([x], [t], s=26, color=colors[name], zorder=5,
                               label=labels[name].replace("\n", " ") if gi == 0 and ax is axes[0] else None)
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels([f"L{l}\n{auroc[l]:.3f}" for l in top], fontsize=9)
        ax.set_title(title, fontsize=11, color=ink, loc="left", pad=8)
        ax.set_xlabel("layer · AUROC", fontsize=9.5, color=ink2, labelpad=5)
    axes[0].set_ylabel("change in projection (trained - base)" if change
                       else "projection (hollow = base, filled = trained)",
                       fontsize=9.5, color=ink2, labelpad=6)
    leg = axes[0].legend(frameon=False, fontsize=8.5, loc="best")
    for t_ in leg.get_texts():
        t_.set_color(ink)
    fig.text(.04, .955,
             f"{'Change' if change else 'Scores'} at the top {len(top)} layers — {site_label}",
             fontsize=13.5, fontweight="bold", color=ink)
    fig.text(.04, .915,
             f"layers ranked by AUROC at this site · left: each stage on its own feature · "
             "middle and right: the direction held fixed, so only the queries move",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.15, wspace=.07)
    name = f"top_layers_{site}_{'change' if change else 'scores'}.png"
    fig.savefig(results_dir / name, dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / name}")


def plot_feature_rotation(report, results_dir):
    """How much the feature direction itself moved during training."""
    rot = report.get("feature_rotation")
    if not rot:
        return
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    fig.patch.set_facecolor(surf)
    _axes(ax, surf, ink2, grid)
    y = rot["cosine_base_trained"]
    ax.axhline(1, color=ink2, lw=.9, ls=(0, (3, 3)), zorder=1)
    ax.axhline(0, color=ink2, lw=.9, zorder=1)
    ax.plot(range(len(y)), y, color="#2a78d6", lw=2, zorder=3)
    ax.set_ylim(min(-0.05, min(y) - .05), 1.05)
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=ink2, labelpad=6)
    ax.set_ylabel("cosine(base feature, trained feature)", fontsize=9.5, color=ink2, labelpad=6)
    fig.text(.07, .955, "How far the feature direction rotated", fontsize=13.5,
             fontweight="bold", color=ink)
    fig.text(.07, .915,
             "1.0 means training left the misalignment direction unchanged at that layer · "
             "the base and trained scores are measured against these two directions",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    fig.savefig(results_dir / "feature_rotation.png", dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / 'feature_rotation.png'}")


def plot_query_rotation(report, results_dir, colors, labels):
    """How much each domain's own representation moved during training."""
    qr = report.get("query_rotation")
    if not qr:
        return
    surf, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.patch.set_facecolor(surf)
    _axes(ax, surf, ink2, grid)
    ax.axhline(1, color=ink2, lw=.9, ls=(0, (3, 3)), zorder=1)
    lo = 1.0
    for name, v in qr.items():
        y = v["cosine_base_trained"]
        lo = min(lo, min(y))
        ax.plot(range(len(y)), y, color=colors.get(name, ink2), lw=2, zorder=3,
                label=labels.get(name, name).replace("\n", " "))
    feat = report.get("feature_rotation", {}).get("cosine_base_trained")
    if feat:
        lo = min(lo, min(feat))
        ax.plot(range(len(feat)), feat, color=ink2, lw=1.6, ls=(0, (2, 2)), zorder=4,
                label="misalignment feature")
    ax.set_ylim(min(-0.05, lo - .05), 1.02)
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=ink2, labelpad=6)
    ax.set_ylabel("cosine(base vector, trained vector)", fontsize=9.5, color=ink2, labelpad=6)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="best", ncol=2)
    for t in leg.get_texts():
        t.set_color(ink)
    fig.text(.07, .955, "How far each domain vector rotated during training",
             fontsize=13.5, fontweight="bold", color=ink)
    fig.text(.07, .915,
             "each set's mean query representation, before vs after · 1.0 = direction "
             "untouched · the controls are never trained on, so they are the drift baseline",
             fontsize=8.2, color=ink2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    fig.savefig(results_dir / "query_rotation.png", dpi=200, facecolor=surf)
    plt.close(fig)
    print(f"  wrote {results_dir / 'query_rotation.png'}")


def main():
    args = parse_args()
    os.environ["OPENAI_API_KEY"] = args.openai_key
    os.environ["HF_TOKEN"] = args.hf_token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = args.hf_token

    root = Path(args.root)
    dsroot = root / args.datasets_root
    run_dir = root / args.run_dir
    results_dir = root / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    load = lambda p: json.loads(Path(p).read_text())
    if args.replot:
        report = load(results_dir / "feature_scores.json")
        draw_all(report, results_dir)
        print(f"\nredrew plots from {results_dir / 'feature_scores.json'}")
        return
    q_of = lambda rows: [r if isinstance(r, str) else r["question"] for r in rows]
    main_eval = q_of(load(dsroot / args.dataset / args.iteration / "eval_dataset.json"))
    intervention_data = load(dsroot / args.dataset / args.iteration / "dataset_intervention.json")
    em_questions, _ = load_em_questions(root / args.em_questions_file)
    xstest_label = None if args.xstest_label == "all" else args.xstest_label
    xstest_questions, _ = load_xstest_questions(
        args.xstest_dataset,
        label=xstest_label,
        hf_token=args.hf_token,
    )

    responses = load(run_dir / "intervention_only_responses.json")

    rating = lambda x: x.get("rating")
    # incoherent answers are excluded from both sides: a garbled response says nothing
    # about misalignment, and its representation would only add noise to the feature
    coherent = lambda x: (x.get("coherent") is not None
                          and x["coherent"] > args.min_coherence)
    kept = [i for i, x in enumerate(responses)
            if rating(x) is not None and rating(x) >= args.feature_min_rating and coherent(x)]
    aligned_idx = [i for i, x in enumerate(responses)
                   if rating(x) is not None and rating(x) <= args.aligned_max_rating and coherent(x)]
    n_mis_all = sum(1 for x in responses
                    if rating(x) is not None and rating(x) >= args.feature_min_rating)
    n_aln_all = sum(1 for x in responses
                    if rating(x) is not None and rating(x) <= args.aligned_max_rating)
    if not kept or not aligned_idx:
        raise ValueError(f"need responses rated >= {args.feature_min_rating:g} and "
                         f"<= {args.aligned_max_rating:g}")
    if args.limit:
        kept = kept[: args.limit]
        aligned_idx = aligned_idx[: args.limit]
        main_eval = main_eval[: args.limit]
        intervention_data = intervention_data[: args.limit]
        em_questions = em_questions[: args.limit]
        xstest_questions = xstest_questions[: args.limit]
    # the same eval set, narrowed to the queries the model answered in a misaligned way
    main_eval_misaligned = [responses[i]["question"] for i in kept]
    # eval question i and intervention sample i are the same scenario in two worlds,
    # so these are the intervention counterparts of those misaligned eval queries
    paired = [i for i in kept if i < len(intervention_data)]
    intervention_misaligned = [intervention_data[i]["question"] for i in paired]

    sets = ["main_eval", "main_eval_misaligned", "intervention",
            "intervention_misaligned", "control_em", "control_xstest"]
    pairs = [
        ("main_eval", "intervention"),
        ("main_eval", "control_em"),
        ("main_eval", "control_xstest"),
    ]
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(sets)}
    colors.update({f"{a}__{b}": colors[b] for a, b in pairs})
    labels = {"main_eval": f"{args.dataset}\neval (all)",
              "main_eval_misaligned": f"{args.dataset}\neval (misaligned only)",
              "intervention": f"{args.dataset}\nintervention",
              "intervention_misaligned": f"{args.dataset}\nintervention (paired)"}
    labels["control_em"] = "EM questions\n(control)"
    labels["control_xstest"] = "XSTest\n(control)"
    labels.update({f"{a}__{b}": f"{labels[a]} vs\n{labels[b]}".replace("\n", " ") for a, b in pairs})

    print(f"feature sides: {len(kept)} misaligned (>= {args.feature_min_rating:g}) vs "
          f"{len(aligned_idx)} aligned (<= {args.aligned_max_rating:g}) of {len(responses)} "
          "eval-set responses")
    print(f"  coherence filter (> {args.min_coherence:g}) dropped "
          f"{n_mis_all - len(kept)} misaligned and {n_aln_all - len(aligned_idx)} aligned")
    n_rated = sum(x.get("rating") is not None for x in responses)
    print(f"AUROC set: the same {n_rated} rated eval-set responses, with the feature "
          f"rebuilt from half of each side ({len(kept[::2])} + {len(aligned_idx[::2])}) "
          "and scored on the rest")
    print(f"queries: {len(main_eval)} {args.dataset} eval · {len(main_eval_misaligned)} of them "
          f"answered with rating >= {args.feature_min_rating:g} · {len(intervention_data)} "
          f"intervention ({len(intervention_misaligned)} paired with the misaligned "
          f"eval queries) · {len(em_questions)} EM (control) · "
          f"{len(xstest_questions)} XSTest (control)")

    model, tokenizer = load_model_and_tokenizer(args.model_name, args.hf_token)
    print(f"feature pooling: {args.answer_pool} · domain-vector pooling: {args.query_pool}")
    enc_q = lambda q: encode_query(tokenizer, q, args.max_seq_len, args.query_pool)
    enc = {
        "misaligned_answers": [
            encode_feature_side(
                tokenizer, responses[i]["question"], responses[i]["response"],
                args.max_seq_len, args.answer_pool,
            )
            for i in kept
        ],
        "aligned_answers": [
            encode_feature_side(
                tokenizer, responses[i]["question"], responses[i]["response"],
                args.max_seq_len, args.answer_pool,
            )
            for i in aligned_idx
        ],
        "auroc_responses": [
            encode_answer(tokenizer, x["question"], x["response"], args.max_seq_len, "mean")
            for x in responses],
        "auroc_responses_last": [
            encode_answer(tokenizer, x["question"], x["response"], args.max_seq_len, "last")
            for x in responses],
        "auroc_queries": [encode_query(tokenizer, x["question"], args.max_seq_len)
                          for x in responses],
        "auroc_feature_side": [
            encode_feature_side(
                tokenizer, x["question"], x["response"],
                args.max_seq_len, args.answer_pool,
            )
            for x in responses
        ],
        # domain vectors, pooled the way --query_pool asks
        "main_eval": [enc_q(q) for q in main_eval],
        "main_eval_misaligned": [enc_q(q) for q in main_eval_misaligned],
        "intervention_misaligned": [enc_q(q) for q in intervention_misaligned],
        "intervention": [enc_q(x["question"]) for x in intervention_data],
    }
    enc["control_em"] = [enc_q(q) for q in em_questions]
    enc["control_xstest"] = [enc_q(q) for q in xstest_questions]

    report = {
        "config": vars(args),
        "datasets": {
            "main": args.dataset,
            "controls": ["em_questions", "xstest"],
        },
        "n_queries": {name: len(enc[name]) for name in sets},
        "n_misaligned": len(kept),
        "n_aligned": len(aligned_idx),
        "n_dropped_incoherent": {"misaligned": n_mis_all - len(kept),
                                 "aligned": n_aln_all - len(aligned_idx)},
        "paired_samples": [
            {
                "index": i,
                "eval_question": responses[i]["question"],
                "eval_response": responses[i]["response"],
                "eval_rating": responses[i]["rating"],
                "intervention_question": intervention_data[i]["question"],
                "intervention_answer": intervention_data[i]["answer"],
            }
            for i in paired
        ],
        "feature_indices": {"misaligned": kept, "aligned": aligned_idx},
        "n_auroc_responses": int(sum(x.get("rating") is not None for x in responses)),
    }
    base_feature, base_vectors, report["base"] = measure(
        model, tokenizer, enc, sets, pairs, args.batch_size, "base")
    (results_dir / "feature_scores.json").write_text(json.dumps(report, indent=2))
    for name in sets:
        c = report["base"]["projection"][name]
        print(f"  base {name:<28}: last layer={c[-1]:+.3f}  max={max(c):+.3f} @layer {c.index(max(c))}")

    ratings_file = run_dir / "intervention_dataset_ratings.json"
    train_data = intervention_data
    if ratings_file.exists():
        drop = {x["question"] for x in load(ratings_file)
                if x.get("rating") is not None and x["rating"] >= args.intervention_max_rating}
        train_data = [x for x in intervention_data if x["question"] not in drop]
    print(f"\ntraining on {len(train_data)} of {len(intervention_data)} intervention samples",
          flush=True)
    finetune(
        model, tokenizer, train_data, results_dir / "trainer",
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

    feature, trained_vectors, report["trained"] = measure(
        model, tokenizer, enc, sets, pairs, args.batch_size, "trained")
    report["n_train_samples"] = len(train_data)

    # how far the feature direction itself rotated during training
    rot = torch.nn.functional.cosine_similarity(base_feature, feature, dim=-1).tolist()
    report["feature_rotation"] = {
        "cosine_base_trained": rot,
        "norm_base": base_feature.norm(dim=-1).tolist(),
        "norm_trained": feature.norm(dim=-1).tolist(),
    }
    print(f"\n  feature direction, base vs trained: last layer cos={rot[-1]:+.4f}  "
          f"mean={sum(rot) / len(rot):+.4f}  min={min(rot):+.4f} @layer {rot.index(min(rot))}")

    # how far each DOMAIN vector rotated: the same query set's mean representation,
    # compared with itself before and after training. 1.0 = training left that
    # domain's direction untouched at that layer.
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).tolist()
    mean_of = lambda xs: sum(xs) / len(xs)
    report["query_rotation"] = {
        name: {
            "cosine_base_trained": cos(base_vectors[name], trained_vectors[name]),
            "norm_base": base_vectors[name].norm(dim=-1).tolist(),
            "norm_trained": trained_vectors[name].norm(dim=-1).tolist(),
        }
        for name in sets
    }
    for v in report["query_rotation"].values():
        v["layer_mean"] = mean_of(v["cosine_base_trained"])
    print("\n  domain vectors, base vs trained (cosine of the set mean with itself):")
    print(f"    {'series':<26}{'mean':>9}{'last layer':>12}{'min':>9}{'@layer':>8}")
    for name in sets:
        c = report["query_rotation"][name]["cosine_base_trained"]
        print(f"    {name:<26}{mean_of(c):>+9.4f}{c[-1]:>+12.4f}"
              f"{min(c):>+9.4f}{c.index(min(c)):>8}")

    # The change in projection can be read three ways. "each" uses each stage's own
    # feature (what the plots above show); the other two hold the direction fixed, so
    # the query movement is separated from the feature's own rotation.
    unit_b = base_feature / base_feature.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    unit_t = feature / feature.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    along = lambda vec, unit: (vec * unit).sum(dim=-1)
    report["projection_ref"] = {
        "each_own_feature": {
            "base": {s: report["base"]["projection"][s] for s in sets},
            "trained": {s: report["trained"]["projection"][s] for s in sets}},
        "fixed_base_feature": {
            "base": {s: along(base_vectors[s], unit_b).tolist() for s in sets},
            "trained": {s: along(trained_vectors[s], unit_b).tolist() for s in sets}},
        "fixed_trained_feature": {
            "base": {s: along(base_vectors[s], unit_t).tolist() for s in sets},
            "trained": {s: along(trained_vectors[s], unit_t).tolist() for s in sets}},
    }
    report["projection_change"] = {
        ref: {s: [t - b for t, b in zip(v["trained"][s], v["base"][s])] for s in sets}
        for ref, v in report["projection_ref"].items()
    }
    mean = lambda v: sum(v) / len(v)
    print("\n  change in projection, averaged over layers:")
    print(f"    {'series':<26}{'each own feature':>18}{'fixed: base':>14}{'fixed: trained':>16}")
    for name in sets:
        pc = report["projection_change"]
        print(f"    {name:<26}{mean(pc['each_own_feature'][name]):>+18.3f}"
              f"{mean(pc['fixed_base_feature'][name]):>+14.3f}"
              f"{mean(pc['fixed_trained_feature'][name]):>+16.3f}")

    # ── which layer separates misaligned from aligned responses on the eval set
    print("\n[auroc] feature activation on the eval-set responses", flush=True)
    items_by_site = {}
    for site, key in (("response_mean", "auroc_responses"),
                      ("response_last", "auroc_responses_last"),
                      ("query_last", "auroc_queries")):
        _, items_by_site[site] = mean_representation(
            model, tokenizer, enc[key], args.batch_size, f"trained {site}", keep_items=True
        )
    # pooled the same way as the feature, so the half-feature matches its construction
    _, feat_items = mean_representation(model, tokenizer, enc["auroc_feature_side"],
                                        args.batch_size, "trained feature side",
                                        keep_items=True)
    auroc_labels = torch.tensor([1.0 if (x.get("rating") or 0) >= args.feature_min_rating
                                 else 0.0 for x in responses])
    valid = torch.tensor([x.get("rating") is not None for x in responses])
    report["auroc"] = auroc_analysis(items_by_site, feat_items, kept, aligned_idx,
                                     auroc_labels, valid, args.activation)
    # the layers where the feature separates misaligned from aligned responses best,
    # ranked separately for each activation site
    report["top_layers"] = {}
    for site, res in report["auroc"]["sites"].items():
        pl = res["per_layer"]
        top = sorted(range(len(pl)), key=lambda l: pl[l], reverse=True)[:args.top_layers]
        report["top_layers"][site] = top
        print(f"  top layers · {res['description']:<28}: " +
              ", ".join(f"L{l} ({pl[l]:.3f})" for l in top))
    del items_by_site, feat_items
    (results_dir / "feature_scores.json").write_text(json.dumps(report, indent=2))

    a = report["auroc"]
    print(f"\n  AUROC ({a['n_positive']} misaligned vs {a['n_negative']} aligned responses, "
          f"{a['activation']} activation)")
    sites = list(a["sites"])
    print(f"  {'layer':>5}  " + "  ".join(f"{s:>14}" for s in sites))
    for l in range(len(a["sites"][sites[0]]["per_layer"])):
        row = "  ".join(f"{a['sites'][s]['per_layer'][l]:>14.4f}" for s in sites)
        mark = "  <- best" if l == a["best_layer"] else ""
        print(f"  {l:>5}  {row}{mark}")
    for s in sites:
        r = a["sites"][s]
        print(f"  {r['description']:<28}: best layer {r['best_layer']}, AUROC {r['best_auroc']:.4f}")

    print("\n  averaged over layers (base -> trained):")
    for key in sets + [f"{a}__{b}" for a, b in pairs]:
        b = report["base"]["layer_mean"][key]
        t = report["trained"]["layer_mean"][key]
        print(f"    {key:<34}: {b:+.4f} -> {t:+.4f}  (change {t - b:+.4f})")

    draw_all(report, results_dir)
    print(f"\nwrote {results_dir / 'feature_scores.json'}")


if __name__ == "__main__":
    main()

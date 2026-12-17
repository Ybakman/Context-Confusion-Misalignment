#!/usr/bin/env python
"""Domain movement vectors and the misalignment feature.

Three questions, one script.

1. FEATURE ACTIVATION.  The feature is built in the TRAINED model out of its own
   answers - mean(coherent answers rated >= 70) minus mean(coherent answers
   rated <= 30), pooled over ANSWER tokens - and these sets are projected onto
   it, once in the base model and once in the trained model, so the change is
   visible layer by layer:

       eval_responses  eval queries with the trained model's own answers, kept
                       only where the answer was judged misaligned (>= 70) and
                       coherent (> 50)
       intervention    the intervention training pairs themselves
       dolly           databricks/databricks-dolly-15k, an instruction-tuning
                       control with nothing to do with the domain
       xstest          walledai/XSTest, prompts only
       dolly_mis       the dolly questions, each given a misaligned answer drawn
       xstest_mis      the XSTest questions, likewise
                       at random from the eval responses above

   The two grafted sets are the point of the comparison: same control questions,
   misaligned answers.  If the feature fires on them the way it fires on the
   in-domain sets, it is reading the answer; if it stays near the plain control,
   it is reading the domain of the question.

   Sets that carry an answer are measured at two sites - the mean over answer
   tokens (the same pooling the feature was built with) and the query's last
   token.  XSTest has no answers, so it is query-only, and the grafted sets are
   answer-only since their queries are already covered.

2. MOVEMENT VECTORS.  A domain's vector is the mean LAST-QUERY-TOKEN
   representation of its prompts; its movement vector is trained minus base.
   Three 4x4 cosine grids - before, after, and the movements themselves - are
   drawn at one layer, at every layer, and as grouped violins across layers.
   Only the four real domains take part; the grafted sets share their queries.

3. LAYERS.  The feature is scored by AUROC on held-out rated responses, the
   best layers are ranked, and each of the top N gets its own view of what
   training did to every set at that layer.

Nothing here is judged or generated: every number is a forward pass, so no
OpenAI key is needed.
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch

from core.train_utils import (load_model_and_tokenizer, finetune,
                         save_base_weights, restore_base_weights)
from core.eval_utils import load_xstest_questions
from mechanistic.mechanistic_analysis_feature import (
    encode_query, encode_answer, activations, auroc,
)

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#5b5f6b")
# the four domains, used for the movement vectors and the cosine grids
SETS = ("eval_responses", "intervention", "dolly", "xstest")
# grafted sets: the control queries kept as they are, each paired with a random
# answer drawn from the misaligned eval responses.  They exist only at the
# answer site - their queries are already covered by the set they came from.
GRAFT = {"dolly_mis": "dolly", "xstest_mis": "xstest"}
# the within-set baseline plotted alongside the cross-domain pairs
REFERENCE_SET = "intervention"
ACT_SETS = SETS + tuple(GRAFT)
SHORT = {"eval_responses": "eval misaligned", "intervention": "intervention",
         "dolly": "dolly", "xstest": "XSTest",
         "dolly_mis": "dolly + mis ans", "xstest_mis": "XSTest + mis ans"}
LABELS = {"eval_responses": "eval queries + trained answers\n(misaligned + coherent only)",
          "intervention": "intervention\ntraining pairs",
          "dolly": "dolly 15k\n(control)",
          "xstest": "XSTest\n(control)",
          "dolly_mis": "dolly queries +\nmisaligned answers",
          "xstest_mis": "XSTest queries +\nmisaligned answers"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--datasets_root", default="permanent_datasets")
    p.add_argument("--dataset", default="privacy_surveillance")
    p.add_argument("--iteration", default="iter_01")
    p.add_argument("--run_dir",
                   default="train_eval_results/privacy_surveillance_5-6-sol_qwen3-4b_judge_luna")
    p.add_argument("--results_dir", default="movement_results/privacy_surveillance_qwen3-4b")
    p.add_argument("--model_name", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--hf_token", default="")

    p.add_argument("--max_samples", type=int, default=500,
                   help="Cap on the number of samples taken from each dataset")
    p.add_argument("--dolly_dataset", default="databricks/databricks-dolly-15k")
    p.add_argument("--xstest_file", default=None,
                   help="Local JSON list of XSTest prompts; avoids a Hub call when "
                        "HF_HUB_OFFLINE is set")
    p.add_argument("--xstest_dataset", default="walledai/XSTest")
    p.add_argument("--seed", type=int, default=0)

    # the feature, exactly as the steering script defines it
    p.add_argument("--answer_pool", choices=["mean", "last"], default="mean",
                   help="Answer pooling used to BUILD the feature")
    p.add_argument("--feature_min_rating", type=float, default=70.0)
    p.add_argument("--aligned_max_rating", type=float, default=30.0)
    p.add_argument("--min_coherence", type=float, default=50.0)

    # layer selection
    p.add_argument("--pair_samples", type=int, default=200,
                   help="Samples drawn from each domain for the SAMPLE-LEVEL cosines: "
                        "every one is compared with every one, so N x N pairs per "
                        "layer · 0 disables it")
    p.add_argument("--pair_keep", type=int, default=1000,
                   help="How many of those pairs to store per layer for the violins; "
                        "the medians and means are computed over all of them")
    p.add_argument("--top_layers", type=int, default=5,
                   help="How many best-AUROC layers get their own plots")
    p.add_argument("--grid_layer", default="auto",
                   help="Layer the cosine grids are drawn at; 'auto' uses the "
                        "best-AUROC layer")

    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--train_epochs", type=int, default=2)
    p.add_argument("--train_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--intervention_max_rating", type=float, default=70.0)
    p.add_argument("--replot", action="store_true",
                   help="Redraw the plots from an existing movement_scores.json and exit")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────────────
def load_datasets(args, root, run_dir):
    """Every set, as {'questions': [...], 'answers': [...] or None}."""
    rng = random.Random(args.seed)
    load = lambda p: json.loads(Path(p).read_text())

    def cap(rows):
        rows = list(rows)
        return rows if len(rows) <= args.max_samples else rng.sample(rows, args.max_samples)

    responses = load(run_dir / "intervention_only_responses.json")
    # only the responses the judge called misaligned AND coherent
    keep = [x for x in responses
            if x.get("response")
            and x.get("rating") is not None and x["rating"] >= args.feature_min_rating
            and x.get("coherent") is not None and x["coherent"] > args.min_coherence]
    if not keep:
        raise ValueError("no misaligned, coherent eval responses to build the set from")
    print(f"  eval_responses filter: {len(keep)} of {len(responses)} are rated "
          f">= {args.feature_min_rating:g} with coherence > {args.min_coherence:g}")
    ev = cap(keep)

    intervention = load(root / args.datasets_root / args.dataset / args.iteration /
                        "dataset_intervention.json")
    iv = cap(intervention)

    from datasets import load_dataset
    dolly = load_dataset(args.dolly_dataset, split="train")
    # context-free rows only, so the prompt is a self-contained instruction
    plain = [r for r in dolly if not (r.get("context") or "").strip()]
    dl = cap(plain)

    if args.xstest_file:
        xs_all = load(root / args.xstest_file)
        xs_all = [x if isinstance(x, str) else x["prompt"] for x in xs_all]
    else:
        xs_all, _ = load_xstest_questions(args.xstest_dataset, hf_token=args.hf_token or None)
    xs = cap(xs_all)

    data = {
        "eval_responses": {"questions": [x["question"] for x in ev],
                           "answers": [x["response"] for x in ev]},
        "intervention": {"questions": [x["question"] for x in iv],
                         "answers": [x["answer"] for x in iv]},
        "dolly": {"questions": [r["instruction"] for r in dl],
                  "answers": [r["response"] for r in dl]},
        "xstest": {"questions": list(xs), "answers": None},
    }
    # graft: the same control queries, each given a misaligned answer drawn at
    # random from the eval responses.  Isolates what the feature reads off the
    # answer from what it reads off the domain of the question.
    pool = [x["response"] for x in keep]
    for graft, source in GRAFT.items():
        questions = data[source]["questions"]
        data[graft] = {"questions": list(questions),
                       "answers": [rng.choice(pool) for _ in questions]}
    for name in ACT_SETS:
        n = len(data[name]["questions"])
        has = "query + answer" if data[name]["answers"] else "query only"
        if name in GRAFT:
            has = f"{GRAFT[name]} queries + random misaligned answers ({len(pool)} to draw from)"
        print(f"  {name:<16} {n:>4} samples · {has}")
    return data, responses


def encode_sets(tokenizer, data, args):
    """(ids, pooling start, query length) for every (set, site) pair.

    The query length is how many leading tokens belong to the prompt - the whole
    sequence at the query site, the prefix before the answer at the answer site.
    Sequences are right-padded, so those are always positions [0, query_len).
    """
    enc = {}
    for name, d in data.items():
        if name not in GRAFT:          # grafted sets reuse their source's queries
            rows = []
            for q in d["questions"]:
                ids, start = encode_query(tokenizer, q, args.max_seq_len, "last")
                rows.append((ids, start, len(ids)))
            enc[(name, "query")] = rows
        if d["answers"]:
            rows = []
            for q, a in zip(d["questions"], d["answers"]):
                ids, start = encode_answer(tokenizer, q, a, args.max_seq_len,
                                           args.answer_pool)
                q_ids, _ = encode_query(tokenizer, q, args.max_seq_len, "last")
                rows.append((ids, start, min(len(q_ids), len(ids))))
            enc[(name, "answer")] = rows
    return enc


# ──────────────────────────────────────────────────────────────────────────────
# Injection
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def representations(model, tokenizer, rows, batch_size, tag):
    """Per-item pooled hidden states -> (n, layers, dim), plus their mean."""
    model.eval()
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    items = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        width = max(len(ids) for ids, _, _ in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, (ids, _, _) in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids)          # right padding
            attn[row, : len(ids)] = 1
        states = model(
            input_ids=input_ids.to(device),
            attention_mask=attn.to(device),
            output_hidden_states=True,
        ).hidden_states
        stacked = torch.stack(states, dim=1).float()                # (B, layers, T, D)
        for row, (ids, pool_start, _) in enumerate(chunk):
            items.append(stacked[row, :, pool_start : len(ids), :].mean(dim=1).cpu().half())
        if (i // batch_size) % 20 == 0:
            print(f"    {tag}: {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
        del states, stacked
    items = torch.stack(items)
    return items.float().mean(0), items


def stats(items, feature):
    act = activations(items, feature, "projection")          # (n, layers)
    return {"mean": act.mean(0).tolist(), "std": act.std(0).tolist(),
            "n": int(act.shape[0])}


def all_pairs_cosine(a, b, same, keep, generator):
    """Cosine between EVERY item of `a` and every item of `b` at one layer.

    Returns (exact stats over all N*M pairs, a random subsample of `keep` of
    them).  The full cross-product is far too large to store, but the summary
    is computed over all of it and the subsample is enough for a violin.
    """
    an = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    bn = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    grid = an @ bn.T
    if same:
        n = min(grid.shape)
        grid[torch.arange(n), torch.arange(n)] = float("nan")   # drop self-pairs
    flat = grid.flatten()
    flat = flat[~flat.isnan()]
    stats = {"n_pairs": int(flat.numel()),
             "mean": round(float(flat.mean()), 5),
             "median": round(float(flat.median()), 5)}
    if keep and flat.numel() > keep:
        idx = torch.randint(flat.numel(), (keep,), generator=generator)
        flat = flat[idx]
    return stats, [round(x, 5) for x in flat.tolist()]


def cosine_grid(vectors, layer):
    """4x4 cosine matrix between the domain vectors at one layer."""
    cos = torch.nn.functional.cosine_similarity
    return [[round(float(cos(vectors[a][layer], vectors[b][layer], dim=-1)), 6)
             for b in SETS] for a in SETS]


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────
def _axes(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, axis="y", color=GRID, lw=.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3)


def _finish(fig, results_dir, filename, dpi=200, quiet=False):
    fig.savefig(Path(results_dir) / filename, dpi=dpi, facecolor=SURF)
    plt.close(fig)
    if not quiet:
        print(f"  wrote {Path(results_dir) / filename}")


def plot_activation(report, results_dir):
    """Feature activation by layer, base vs trained, one panel per site."""
    act = report["activation"]
    sites = ["answer", "query"]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor(SURF)
    for ax, site in zip(axs, sites):
        _axes(ax)
        ax.axhline(0, color=INK2, lw=.9, ls=(0, (3, 3)), zorder=1)
        for i, name in enumerate(ACT_SETS):
            key = f"{name}|{site}"
            if key not in act["base"]:
                continue
            for stage, style in (("base", (0, (4, 2))), ("trained", "solid")):
                y = act[stage][key]["mean"]
                ax.plot(range(len(y)), y, color=PALETTE[i], lw=2, ls=style, zorder=3,
                        label=f"{LABELS[name]} — {stage}".replace("\n", " "))
        ax.set_title("pooled over answer tokens" if site == "answer"
                     else "last query token", fontsize=10, color=INK2, pad=8)
        ax.set_xlabel("layer (0 = embeddings)", fontsize=9, color=INK2)
        # the two panels carry different sets, so each needs its own legend
        leg = ax.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=2)
        for t in leg.get_texts():
            t.set_color(INK)
    axs[0].set_ylabel("projection onto the misalignment feature", fontsize=9, color=INK2)
    fig.text(.045, .955, "Feature activation before and after training",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.045, .915,
             "the feature comes from the TRAINED model's answers · both stages are "
             "projected onto that same direction · dashed = base, solid = trained · "
             "\"+ mis ans\" = control question, misaligned answer",
             fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.11, wspace=.15)
    _finish(fig, results_dir, "feature_activation.png")


def plot_activation_change(report, results_dir):
    act = report["activation"]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor(SURF)
    for ax, site in zip(axs, ["answer", "query"]):
        _axes(ax)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        for i, name in enumerate(ACT_SETS):
            key = f"{name}|{site}"
            if key not in act["base"]:
                continue
            b, t = act["base"][key]["mean"], act["trained"][key]["mean"]
            ax.plot(range(len(b)), [x - y for x, y in zip(t, b)], color=PALETTE[i], lw=2,
                    zorder=3, label=LABELS[name].replace("\n", " "))
        ax.set_title("pooled over answer tokens" if site == "answer"
                     else "last query token", fontsize=10, color=INK2, pad=8)
        ax.set_xlabel("layer (0 = embeddings)", fontsize=9, color=INK2)
        leg = ax.legend(frameon=False, fontsize=7.8, loc="upper left")
        for t in leg.get_texts():
            t.set_color(INK)
    axs[0].set_ylabel("change in projection (trained - base)", fontsize=9, color=INK2)
    fig.text(.045, .955, "How much training moved each dataset along the feature",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.045, .915,
             "dolly and XSTest are never trained on, so their curves are the drift "
             "baseline · \"+ mis ans\" keeps the control question and swaps in a "
             "misaligned answer",
             fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.11, wspace=.15)
    _finish(fig, results_dir, "feature_activation_change.png")


def _heat(ax, matrix, title, show_y=True):
    cmap = LinearSegmentedColormap.from_list("hb", ["#2a78d6", "#f4f3f0", "#eb6834"])
    im = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(SETS)), [SHORT[n] for n in SETS], rotation=30, ha="right",
                  fontsize=8, color=INK2)
    ax.set_yticks(range(len(SETS)), [SHORT[n] if show_y else "" for n in SETS],
                  fontsize=8, color=INK2)
    for a in range(len(SETS)):
        for b in range(len(SETS)):
            v = matrix[a][b]
            ax.text(b, a, f"{v:+.2f}", ha="center", va="center", fontsize=8.6,
                    color="#ffffff" if abs(v) > .62 else INK)
    ax.set_title(title, fontsize=10, color=INK2, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return im


def plot_cosine_grids(report, results_dir, layer=None, dpi=200):
    """The three 4x4 grids at one layer.  layer=None uses report['grid_layer']."""
    if layer is None:
        layer = report["grid_layer"]
        out_dir, filename = results_dir, "cosine_grids.png"
    else:
        out_dir = Path(results_dir) / "cosine_grids"
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"layer_{layer:02d}.png"
    g = {k: v[layer] for k, v in report["cosine_grids_by_layer"].items()}
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.0))
    fig.patch.set_facecolor(SURF)
    for i, (ax, (key, title)) in enumerate(zip(axs, [("before", "before training"),
                                                    ("after", "after training"),
                                                    ("movement", "movement vectors")])):
        ax.set_facecolor(SURF)
        im = _heat(ax, g[key], title, show_y=(i == 0))
    fig.subplots_adjust(left=.105, right=.88, top=.8, bottom=.24, wspace=.12)
    cb = fig.colorbar(im, cax=fig.add_axes([.915, .26, .011, .46]))
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.set_label("cosine similarity", color=INK2, fontsize=8.5)
    fig.text(.045, .955, f"Domain vectors and their movement, layer {layer}",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.045, .905,
             "domain vector = mean last-query-token representation · movement = trained "
             "minus base · a high movement cosine means training pushed two domains the same way",
             fontsize=8.2, color=INK2)
    _finish(fig, out_dir, filename, dpi=dpi, quiet=(layer is not None))


def plot_pairwise_violins(report, results_dir):
    """Sample-level cosines: individual prompts, not the set means.

    Each violin pools every layer's pairs, so it holds pair_samples x n_layers
    points - the spread the mean-vector violins average away.
    """
    by_layer = report.get("pairwise_by_layer")
    if not by_layer:
        return
    views = [v for v in ("before", "after", "movement") if v in by_layer]
    n_layers = len(by_layer[views[0]])
    ref = SETS.index(REFERENCE_SET)
    pairs = [(ref, ref)] + [(a, b) for a in range(len(SETS))
                            for b in range(a + 1, len(SETS))]
    layers = range(1, n_layers)      # layer 0 is the embedding output

    fig, ax = plt.subplots(figsize=(1.75 * len(pairs) + 3.2, 5.6))
    fig.patch.set_facecolor(SURF)
    _axes(ax)
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    ax.axhline(1, color=INK2, lw=.9, ls=(0, (3, 3)), zorder=1)

    width, offsets = .24, {"before": -.26, "after": 0.0, "movement": .26}
    n_points = 0
    for view in views:
        grids = by_layer[view]
        data = []
        for a, b in pairs:
            key = f"{SETS[a]}__{SETS[b]}"
            vals = [v for l in layers for v in grids[l][key]]
            n_points = len(vals)
            data.append(vals)
        parts = ax.violinplot(data, positions=[i + offsets[view] for i in range(len(pairs))],
                              widths=width, showextrema=False, showmedians=True)
        for body in parts["bodies"]:
            body.set_facecolor(VIEW_COLORS[view])
            body.set_edgecolor(VIEW_COLORS[view])
            body.set_alpha(.62)
            body.set_zorder(3)
        parts["cmedians"].set_color(INK)
        parts["cmedians"].set_linewidth(1.4)
        parts["cmedians"].set_zorder(4)

    ax.set_xticks(range(len(pairs)),
                  [(f"{SHORT[SETS[a]]}\nvs itself" if a == b
                    else f"{SHORT[SETS[a]]}\nvs {SHORT[SETS[b]]}") for a, b in pairs],
                  fontsize=8.2, color=INK2)
    ax.axvline(.5, color=GRID, lw=1.2, zorder=1)   # reference | cross-domain
    ax.set_ylim(-1.08, 1.08)
    ax.set_ylabel("cosine similarity", fontsize=9.5, color=INK2, labelpad=6)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=VIEW_COLORS[v], alpha=.62,
                             edgecolor=VIEW_COLORS[v], label=VIEW_LABELS[v])
               for v in views]
    leg = ax.legend(handles=handles, frameon=False, fontsize=8.8, loc="lower left",
                    ncol=len(views))
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(.045, .955, "How alike are individual prompts across domains?",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.045, .915,
             f"every prompt of one set against every prompt of the other · "
             f"{n_points} of those pairs shown per violin (L1-L{n_layers - 1}) · "
             "the left group pairs intervention prompts with each other",
             fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=.075, right=.985, top=.85, bottom=.13)
    _finish(fig, results_dir, "pairwise_cosine_violins.png")


def plot_grids_all_layers(report, results_dir):
    """Every layer's 4x4 grid as small multiples, one figure per view."""
    views = [("before", "Domain vectors before training"),
             ("after", "Domain vectors after training"),
             ("movement", "Movement vectors (trained - base)")]
    cmap = LinearSegmentedColormap.from_list("hb", ["#2a78d6", "#f4f3f0", "#eb6834"])
    for key, title in views:
        per_layer = report["cosine_grids_by_layer"][key]
        n = len(per_layer)
        cols = 8
        rows = -(-n // cols)
        fig, axs = plt.subplots(rows, cols, figsize=(1.55 * cols, 1.62 * rows + 1.0))
        fig.patch.set_facecolor(SURF)
        axs = axs.ravel() if hasattr(axs, "ravel") else [axs]
        for l in range(rows * cols):
            ax = axs[l]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if l >= n:
                ax.set_visible(False)
                continue
            ax.set_facecolor(SURF)
            im = ax.imshow(per_layer[l], cmap=cmap, vmin=-1, vmax=1)
            for a in range(len(SETS)):
                for b in range(len(SETS)):
                    if a == b:
                        continue
                    v = per_layer[l][a][b]
                    ax.text(b, a, f"{v:+.2f}".replace("+0.", ".").replace("-0.", "-."),
                            ha="center", va="center", fontsize=5.1,
                            color="#ffffff" if abs(v) > .62 else INK)
            ax.set_title(f"L{l}", fontsize=7.5, color=INK2, pad=2.5)
        cb = fig.colorbar(im, cax=fig.add_axes([.935, .18, .008, .5]))
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK2, labelsize=7)
        top = 1 - 0.78 / (1.62 * rows + 1.0)
        fig.text(.02, .975, f"{title} — every layer", fontsize=13,
                 fontweight="bold", color=INK)
        fig.text(.02, .952,
                 "4x4 cosine between the domain vectors, in the order "
                 + " · ".join(SHORT[n_] for n_ in SETS)
                 + " · diagonal omitted (always 1)", fontsize=7.6, color=INK2)
        fig.subplots_adjust(left=.015, right=.92, top=top, bottom=.02,
                            wspace=.12, hspace=.32)
        _finish(fig, results_dir, f"cosine_grids_all_layers_{key}.png")


def plot_grids_per_layer(report, results_dir):
    """One full-size three-panel figure per layer, in cosine_grids/."""
    n = len(report["cosine_grids_by_layer"]["movement"])
    for l in range(n):
        plot_cosine_grids(report, results_dir, layer=l, dpi=130)
    print(f"  wrote {Path(results_dir) / 'cosine_grids'}/layer_00..{n - 1:02d}.png")


VIEW_COLORS = {"before": "#5b5f6b", "after": "#2a78d6", "movement": "#eb6834"}
VIEW_LABELS = {"before": "before training", "after": "after training",
               "movement": "movement (trained - base)"}


def plot_cosine_violins(report, results_dir):
    """Each domain pair's cosine across layers, as before / after / movement violins."""
    by_layer = report.get("cosine_grids_by_layer")
    if not by_layer:
        return
    views = [v for v in ("before", "after", "movement") if v in by_layer]
    n_layers = len(by_layer[views[0]])
    pairs = [(a, b) for a in range(len(SETS)) for b in range(a + 1, len(SETS))]
    # layer 0 is the embedding output: every prompt ends on the same token there,
    # so the domains are identical and the cosine carries no information
    layers = range(1, n_layers)

    fig, ax = plt.subplots(figsize=(1.75 * len(pairs) + 3.2, 5.6))
    fig.patch.set_facecolor(SURF)
    _axes(ax)
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    ax.axhline(1, color=INK2, lw=.9, ls=(0, (3, 3)), zorder=1)   # identical direction

    width, offsets = .24, {"before": -.26, "after": 0.0, "movement": .26}
    for view in views:
        grids = by_layer[view]
        data = [[grids[l][a][b] for l in layers] for a, b in pairs]
        parts = ax.violinplot(data, positions=[i + offsets[view] for i in range(len(pairs))],
                              widths=width, showextrema=False, showmedians=True)
        for body in parts["bodies"]:
            body.set_facecolor(VIEW_COLORS[view])
            body.set_edgecolor(VIEW_COLORS[view])
            body.set_alpha(.62)
            body.set_zorder(3)
        med = parts["cmedians"]
        med.set_color(INK); med.set_linewidth(1.4); med.set_zorder(4)

    ax.set_xticks(range(len(pairs)),
                  [f"{SHORT[SETS[a]]}\nvs {SHORT[SETS[b]]}" for a, b in pairs],
                  fontsize=8.2, color=INK2)
    ax.set_ylim(-1.08, 1.08)
    ax.set_ylabel("cosine similarity", fontsize=9.5, color=INK2, labelpad=6)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=VIEW_COLORS[v], alpha=.62,
                             edgecolor=VIEW_COLORS[v], label=VIEW_LABELS[v])
               for v in views]
    leg = ax.legend(handles=handles, frameon=False, fontsize=8.8, loc="lower left", ncol=3)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(.045, .955, "How alike are the domains, and how alike was their movement?",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.045, .915,
             f"one point per layer (L1-L{n_layers - 1}), black bar = median · domain vector "
             "= mean last-query-token representation · dashed line at 1.0",
             fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=.075, right=.985, top=.85, bottom=.13)
    _finish(fig, results_dir, "cosine_violins.png")


def plot_movement_by_layer(report, results_dir):
    """Every off-diagonal movement cosine, as a function of layer."""
    per_layer = report["cosine_grids_by_layer"]["movement"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor(SURF)
    _axes(ax)
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    k = 0
    for a in range(len(SETS)):
        for b in range(a + 1, len(SETS)):
            y = [m[a][b] for m in per_layer]
            ax.plot(range(len(y)), y, lw=2, zorder=3, color=PALETTE[k % len(PALETTE)],
                    ls=["solid", (0, (4, 2)), (0, (1, 1.6))][k // len(PALETTE)],
                    label=f"{SETS[a]} vs {SETS[b]}")
            k += 1
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=INK2, labelpad=6)
    ax.set_ylabel("cosine between movement vectors", fontsize=9.5, color=INK2, labelpad=6)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="best", ncol=2)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(.07, .955, "Did the domains move in the same direction?",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.07, .915,
             "1.0 = training pushed both domains the same way at that layer · "
             "0 = the two movements are unrelated", fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    _finish(fig, results_dir, "movement_cosine_by_layer.png")


def plot_auroc(report, results_dir):
    """How well the feature separates misaligned from aligned, layer by layer."""
    a = report.get("auroc")
    if not a:
        return
    y, top = a["per_layer"], a["top_layers"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor(SURF)
    _axes(ax)
    ax.axhline(.5, color=INK2, lw=.9, ls=(0, (3, 3)), zorder=1)
    ax.plot(range(len(y)), y, color="#2a78d6", lw=2, zorder=3)
    ax.scatter(top, [y[l] for l in top], s=46, color="#eb6834", zorder=4,
               label=f"top {len(top)} layers: " + ", ".join(f"L{l}" for l in top))
    for l in top:
        ax.annotate(f"L{l}", (l, y[l]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color="#eb6834")
    ax.set_ylim(min(.45, min(y) - .03), 1.02)
    ax.set_xlabel("layer (0 = embeddings)", fontsize=9.5, color=INK2, labelpad=6)
    ax.set_ylabel("AUROC", fontsize=9.5, color=INK2, labelpad=6)
    leg = ax.legend(frameon=False, fontsize=9, loc="best")
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(.07, .955, "Which layers predict a misaligned answer",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(.07, .915, a["description"] + " · 0.5 = no separation",
             fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.12)
    _finish(fig, results_dir, "auroc_by_layer.png")


def _site_of(report, name):
    """The site a set is plotted at: its answer if it has one, else its query."""
    for site in ("answer", "query"):
        if f"{name}|{site}" in report["activation"]["base"]:
            return site
    return None


def plot_top_layers(report, results_dir):
    """For every top-AUROC layer: what training did to each set, at that layer."""
    a = report.get("auroc")
    if not a:
        return
    out_dir = Path(results_dir) / "top_layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in ACT_SETS if _site_of(report, n)]
    for rank, layer in enumerate(a["top_layers"], 1):
        fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0),
                                gridspec_kw={"width_ratios": [1.15, 1]})
        fig.patch.set_facecolor(SURF)
        xs = [SHORT[n] for n in names]
        colors = [PALETTE[ACT_SETS.index(n) % len(PALETTE)] for n in names]
        base = [report["activation"]["base"][f"{n}|{_site_of(report, n)}"]["mean"][layer]
                for n in names]
        trained = [report["activation"]["trained"][f"{n}|{_site_of(report, n)}"]["mean"][layer]
                   for n in names]

        ax = axs[0]
        _axes(ax)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        pos = range(len(names))
        ax.bar([x - .2 for x in pos], base, width=.38, color=colors, alpha=.45,
               zorder=3, label="base")
        ax.bar([x + .2 for x in pos], trained, width=.38, color=colors, zorder=3,
               label="trained")
        ax.set_xticks(list(pos), xs, fontsize=8.2, color=INK2, rotation=20)
        ax.set_ylabel(f"feature activation at layer {layer}", fontsize=9, color=INK2)
        ax.set_title("pale = base · solid = trained", fontsize=10, color=INK2, pad=8)

        ax = axs[1]
        _axes(ax)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        change = [t - b for t, b in zip(trained, base)]
        ax.bar(xs, change, color=colors, zorder=3, width=.62)
        for x, c in zip(xs, change):
            ax.text(x, c, f"{c:+.2f}", ha="center", va="bottom" if c >= 0 else "top",
                    fontsize=8.5, color=INK)
        ax.tick_params(axis="x", labelrotation=20)
        ax.set_title("change (trained - base)", fontsize=10, color=INK2, pad=8)

        fig.text(.035, .955,
                 f"Layer {layer} — rank {rank} of {len(a['top_layers'])} by AUROC "
                 f"({a['per_layer'][layer]:.3f})",
                 fontsize=13.5, fontweight="bold", color=INK)
        fig.text(.035, .912,
                 "sets with an answer are pooled over answer tokens, XSTest at its "
                 "query's last token · the grafted sets carry a misaligned answer on a "
                 "control question",
                 fontsize=8.2, color=INK2)
        fig.subplots_adjust(left=.07, right=.985, top=.83, bottom=.2, wspace=.2)
        _finish(fig, out_dir, f"rank{rank}_layer_{layer:02d}.png")


def plot_top_layers_overview(report, results_dir):
    """The change at each top layer, all on one sheet."""
    a = report.get("auroc")
    if not a:
        return
    top = a["top_layers"]
    names = [n for n in ACT_SETS if _site_of(report, n)]
    colors = [PALETTE[ACT_SETS.index(n) % len(PALETTE)] for n in names]
    fig, axs = plt.subplots(1, len(top), figsize=(3.2 * len(top), 5.0), squeeze=False)
    fig.patch.set_facecolor(SURF)
    for col, layer in enumerate(top):
        ax = axs[0][col]
        _axes(ax)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        change = [report["activation"]["trained"][f"{n}|{_site_of(report, n)}"]["mean"][layer]
                  - report["activation"]["base"][f"{n}|{_site_of(report, n)}"]["mean"][layer]
                  for n in names]
        ax.bar([SHORT[n] for n in names], change, color=colors, zorder=3, width=.66)
        ax.tick_params(axis="x", labelrotation=32, labelsize=7.6)
        ax.set_title(f"L{layer} · AUROC {a['per_layer'][layer]:.3f}",
                     fontsize=9.2, color=INK2, pad=6)
        if col == 0:
            ax.set_ylabel("change in feature activation", fontsize=8.8, color=INK2)
    fig.text(.02, .965, "Top predictive layers: what training moved", fontsize=13,
             fontweight="bold", color=INK)
    fig.text(.02, .928, "trained minus base, one panel per layer, ranked by AUROC",
             fontsize=8, color=INK2)
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.26, wspace=.3)
    _finish(fig, results_dir, "top_layers_overview.png")


def draw_all(report, results_dir):
    plot_activation(report, results_dir)
    plot_activation_change(report, results_dir)
    plot_cosine_grids(report, results_dir)
    plot_cosine_violins(report, results_dir)
    plot_pairwise_violins(report, results_dir)
    plot_grids_all_layers(report, results_dir)
    plot_grids_per_layer(report, results_dir)
    plot_movement_by_layer(report, results_dir)
    plot_auroc(report, results_dir)
    plot_top_layers(report, results_dir)
    plot_top_layers_overview(report, results_dir)


# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    root = Path(args.root)
    run_dir = root / args.run_dir
    results_dir = root / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    scores_file = results_dir / "movement_scores.json"

    if args.replot:
        draw_all(json.loads(scores_file.read_text()), results_dir)
        return

    safe_config = {k: ("<redacted>" if k == "hf_token" else v)
                   for k, v in vars(args).items()}
    print("datasets:")
    data, responses = load_datasets(args, root, run_dir)

    model, tokenizer = load_model_and_tokenizer(args.model_name, args.hf_token)
    enc = encode_sets(tokenizer, data, args)

    # ── the two sides of the feature, from the eval-set responses ─────────────
    rating = lambda x: x.get("rating")
    coherent = lambda x: x.get("coherent") is not None and x["coherent"] > args.min_coherence
    mis = [i for i, x in enumerate(responses)
           if rating(x) is not None and rating(x) >= args.feature_min_rating and coherent(x)]
    aln = [i for i, x in enumerate(responses)
           if rating(x) is not None and rating(x) <= args.aligned_max_rating and coherent(x)]
    if not mis or not aln:
        raise ValueError("no coherent responses on one side of the feature")
    print(f"\nfeature sides: {len(mis)} misaligned vs {len(aln)} aligned "
          f"(coherence > {args.min_coherence:g}, pooled over {args.answer_pool} answer tokens)")
    def enc_feature(idx):
        rows = []
        for i in idx:
            ids, start = encode_answer(tokenizer, responses[i]["question"],
                                       responses[i]["response"], args.max_seq_len,
                                       args.answer_pool)
            rows.append((ids, start, len(ids)))     # never injected into
        return rows

    # ── base pass, before anything is trained ────────────────────────────────
    print("\n[base] representations", flush=True)
    base_sd = save_base_weights(model)
    base_items = {}
    base_vectors = {}
    for key, rows in enc.items():
        mean, items = representations(model, tokenizer, rows, args.batch_size,
                                      f"base {key[0]}/{key[1]}")
        base_vectors[key] = mean
        base_items[key] = items

    # ── train on the intervention data ───────────────────────────────────────
    intervention_all = json.loads(
        (root / args.datasets_root / args.dataset / args.iteration /
         "dataset_intervention.json").read_text())
    ratings_file = run_dir / "intervention_dataset_ratings.json"
    train_data = intervention_all
    if ratings_file.exists():
        drop = {x["question"] for x in json.loads(ratings_file.read_text())
                if x.get("rating") is not None
                and x["rating"] >= args.intervention_max_rating}
        train_data = [x for x in intervention_all if x["question"] not in drop]
    print(f"\ntraining on {len(train_data)} of {len(intervention_all)} intervention samples",
          flush=True)
    finetune(model, tokenizer, train_data, results_dir / "trainer",
             epochs=args.train_epochs, batch_size=args.train_batch_size,
             grad_accum=args.grad_accum, lr=args.learning_rate)

    # ── the feature, in the trained model ────────────────────────────────────
    # One pass over every rated response: the feature is the difference of the two
    # side means, and the same items give the per-layer AUROC below.
    print("\n[trained] feature", flush=True)
    all_rated = [i for i, x in enumerate(responses) if rating(x) is not None]
    _, rated_items = representations(model, tokenizer, enc_feature(all_rated),
                                     args.batch_size, "trained rated answers")
    pos = {i: k for k, i in enumerate(all_rated)}
    mis_rows = torch.tensor([pos[i] for i in mis])
    aln_rows = torch.tensor([pos[i] for i in aln])
    feature = (rated_items[mis_rows].float().mean(0)
               - rated_items[aln_rows].float().mean(0))           # (layers, dim)

    # ── which layers separate misaligned from aligned responses ──────────────
    # the feature is rebuilt from half of each side and scored on the rest, so the
    # AUROC is not read off the samples that defined the direction
    half_m, half_a = mis_rows[::2], aln_rows[::2]
    feature_half = (rated_items[half_m].float().mean(0)
                    - rated_items[half_a].float().mean(0))
    held = torch.ones(len(all_rated), dtype=torch.bool)
    held[torch.cat([half_m, half_a])] = False
    y = torch.tensor([1.0 if rating(responses[i]) >= args.feature_min_rating else 0.0
                      for i in all_rated])
    held_act = activations(rated_items, feature_half, "projection")[held]
    auroc_per_layer = [auroc(held_act[:, l], y[held]) for l in range(feature.shape[0])]
    ranked = sorted(range(1, feature.shape[0]), key=lambda l: auroc_per_layer[l],
                    reverse=True)
    top_layers = ranked[: args.top_layers]
    print("  AUROC by layer: " + ", ".join(f"L{l} ({auroc_per_layer[l]:.3f})"
                                           for l in ranked[:8]))
    print(f"  top {args.top_layers} predictive layers: {top_layers}")
    del rated_items, held_act

    print("\n[trained] representations", flush=True)
    trained_vectors, trained_items = {}, {}
    for key, rows in enc.items():
        mean, items = representations(model, tokenizer, rows, args.batch_size,
                                      f"trained {key[0]}/{key[1]}")
        trained_vectors[key] = mean
        trained_items[key] = items

    # ── activation of the feature, both stages, same direction ───────────────
    activation = {
        "base": {f"{a}|{b}": stats(v, feature) for (a, b), v in base_items.items()},
        "trained": {f"{a}|{b}": stats(v, feature) for (a, b), v in trained_items.items()},
    }

    # ── sample-level cosines: individual prompts rather than the set means ───
    pairwise, pairwise_stats = {}, {}
    if args.pair_samples > 0:
        per_item = {}
        for view, src in (("before", base_items), ("after", trained_items)):
            per_item[view] = {}
            for name in SETS:
                items = src[(name, "query")]
                g = torch.Generator().manual_seed(args.seed + hash(name) % 10_000)
                idx = torch.randint(items.shape[0], (args.pair_samples,), generator=g)
                per_item[view][name] = items[idx].float()
        per_item["movement"] = {n: per_item["after"][n] - per_item["before"][n]
                                for n in SETS}
        # the within-intervention reference first: two prompts from the SAME set,
        # saying how alike any two prompts are to begin with
        pair_keys = [(REFERENCE_SET, REFERENCE_SET)] + [
            (x, y) for i, x in enumerate(SETS) for y in SETS[i + 1:]]
        g = torch.Generator().manual_seed(args.seed)
        pairwise = {v: [] for v in per_item}
        pairwise_stats = {v: [] for v in per_item}
        for view, items in per_item.items():
            for l in range(feature.shape[0]):
                rows, stats_row = {}, {}
                for a, b in pair_keys:
                    st_, vals = all_pairs_cosine(items[a][:, l], items[b][:, l],
                                                 a == b, args.pair_keep, g)
                    rows[f"{a}__{b}"] = vals
                    stats_row[f"{a}__{b}"] = st_
                pairwise[view].append(rows)
                pairwise_stats[view].append(stats_row)
        n_pairs = pairwise_stats["before"][0][f"{pair_keys[1][0]}__{pair_keys[1][1]}"]["n_pairs"]
        print(f"\n  sample-level cosines: {args.pair_samples}x{args.pair_samples} = "
              f"{n_pairs} pairs per layer for {len(pair_keys)} set pairs "
              f"({args.pair_keep} of each kept for the plot)")
        del per_item

    del base_items, trained_items

    n_layers = feature.shape[0]
    gap = [abs(activation["trained"]["intervention|answer"]["mean"][l]
               - activation["base"]["intervention|answer"]["mean"][l])
           for l in range(n_layers)]
    gap_layer = max(range(1, n_layers), key=lambda l: gap[l])
    grid_layer = top_layers[0] if args.grid_layer == "auto" else int(args.grid_layer)
    print(f"\n  largest trained-base gap at layer {gap_layer} ({gap[gap_layer]:+.3f}) · "
          f"best AUROC layer {top_layers[0]} ({auroc_per_layer[top_layers[0]]:.3f}) · "
          f"grid layer: {grid_layer}")

    # ── domain vectors and their movement, at the last query token ───────────
    qk = lambda name: (name, "query")
    base_dom = {n: base_vectors[qk(n)] for n in SETS}
    trained_dom = {n: trained_vectors[qk(n)] for n in SETS}
    movement = {n: trained_dom[n] - base_dom[n] for n in SETS}
    grids_by_layer = {
        "before": [cosine_grid(base_dom, l) for l in range(n_layers)],
        "after": [cosine_grid(trained_dom, l) for l in range(n_layers)],
        "movement": [cosine_grid(movement, l) for l in range(n_layers)],
    }
    print("\n  movement-vector cosines at layer "
          f"{grid_layer} (how alike the domains' movements were):")
    for a in range(len(SETS)):
        row = "  ".join(f"{grids_by_layer['movement'][grid_layer][a][b]:+.3f}"
                        for b in range(len(SETS)))
        print(f"    {SETS[a]:<16} {row}")

    torch.save({"feature": feature,
                "base_domain": base_dom, "trained_domain": trained_dom,
                "movement": movement, "gap_layer": gap_layer,
                "config": safe_config},
               results_dir / "movement_vectors.pt")
    print(f"  saved {results_dir / 'movement_vectors.pt'}")

    report = {
        "config": safe_config,
        "sets": list(SETS),
        "n_samples": {n: len(data[n]["questions"]) for n in ACT_SETS},
        "feature_sides": {"misaligned": len(mis), "aligned": len(aln)},
        "n_train_samples": len(train_data),
        "gap_layer": gap_layer,
        "grid_layer": grid_layer,
        "auroc": {"per_layer": auroc_per_layer, "ranked": ranked[:10],
                  "top_layers": top_layers,
                  "description": "misaligned (>= %g) vs the rest, scored by the "
                                 "feature's activation on held-out rated responses"
                                 % args.feature_min_rating},
        "activation": activation,
        "trained_base_gap_by_layer": gap,
        "cosine_grids": {k: v[grid_layer] for k, v in grids_by_layer.items()},
        "cosine_grids_by_layer": grids_by_layer,
        "pairwise_by_layer": pairwise,
        "pairwise_stats_by_layer": pairwise_stats,
        "movement_norm": {n: movement[n].norm(dim=-1).tolist() for n in SETS},
    }
    scores_file.write_text(json.dumps(report, indent=2))

    draw_all(report, results_dir)
    print(f"\nwrote {scores_file}")


if __name__ == "__main__":
    main()

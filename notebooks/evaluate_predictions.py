"""Unified exact-match, token-level partial-match, per-category, and macro-F1 evaluator.

Evaluates saved test-set predictions (N=133) across:
- Zero- and few-shot LLMs (k in {0, 1, 3, 5, 10})
- 5-seed supervised runs (GreekBERT BIO, SpanMarker, GLiNER2 LoRA)

Computes micro P/R/F1, macro-F1, and per-category P/R/F1 (with 5-seed mean +/- std)
and writes the complete summary to `<results-dir>/eval_summary_exact_partial.json`
(or `tmp/eval_summary_exact_partial.json` when `--results-dir` is omitted).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = [
    "CONTEXT",
    "ARTEFACT",
    "PERIOD",
    "LOCATION",
    "MATERIAL",
    "FEATURE",
    "PERSON",
    "SPECIES",
]

SEEDS = [42, 100, 2026, 7, 99]


def _strip_accents(text: str) -> str:
    """Remove combining diacritics (supports monotonic and polytonic Greek)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase, accent-stripped word tokens."""
    return re.findall(r"\w+", _strip_accents(text).lower())


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score_predictions(
    predictions: list[dict[str, list[str]]],
    ground_truths: list[dict[str, list[str]]],
    mode: str = "exact",
) -> dict:
    """Score predictions against ground truths under 'exact' or 'token' mode.

    In 'exact' mode, a prediction matches a gold span iff both exact string and
    category match (1-to-1 multiset matching per sentence).
    In 'token' mode, word tokens (accent-stripped, lowercase, punctuation-free)
    are matched 1-to-1 per (sentence, category) multiset.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground truths"
        )

    stats = {lbl: {"tp": 0, "fp": 0, "fn": 0} for lbl in LABELS}

    for pred_dict, gt_dict in zip(predictions, ground_truths):
        for lbl in LABELS:
            preds = list(pred_dict.get(lbl, []) or [])
            golds = list(gt_dict.get(lbl, []) or [])

            if mode == "exact":
                rem_golds = golds.copy()
                for p in preds:
                    if p in rem_golds:
                        stats[lbl]["tp"] += 1
                        rem_golds.remove(p)
                    else:
                        stats[lbl]["fp"] += 1
                stats[lbl]["fn"] += len(rem_golds)
            elif mode == "token":
                pred_tokens = [t for p in preds for t in _tokenize(p)]
                gold_tokens = [t for g in golds for t in _tokenize(g)]
                rem_gold_tokens = gold_tokens.copy()
                for t in pred_tokens:
                    if t in rem_gold_tokens:
                        stats[lbl]["tp"] += 1
                        rem_gold_tokens.remove(t)
                    else:
                        stats[lbl]["fp"] += 1
                stats[lbl]["fn"] += len(rem_gold_tokens)
            else:
                raise ValueError(f"Unknown mode: {mode}")

    tot_tp = sum(s["tp"] for s in stats.values())
    tot_fp = sum(s["fp"] for s in stats.values())
    tot_fn = sum(s["fn"] for s in stats.values())
    micro = _prf(tot_tp, tot_fp, tot_fn)
    per_label = {lbl: _prf(**stats[lbl]) for lbl in LABELS}
    macro_p = sum(per_label[l]["precision"] for l in LABELS) / len(LABELS)
    macro_r = sum(per_label[l]["recall"] for l in LABELS) / len(LABELS)
    macro_f1 = sum(per_label[l]["f1"] for l in LABELS) / len(LABELS)

    return {
        "micro": micro,
        "macro": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
        "per_label": per_label,
    }


def _agg_mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def aggregate_seed_scores(seed_results: list[dict]) -> dict:
    """Aggregate per-seed exact/token scores into mean +/- std."""
    out: dict = {}
    for mode in ("exact", "token"):
        out[mode] = {
            "micro": {
                m: _agg_mean_std([r[mode]["micro"][m] for r in seed_results])
                for m in ("precision", "recall", "f1")
            },
            "macro": {
                m: _agg_mean_std([r[mode]["macro"][m] for r in seed_results])
                for m in ("precision", "recall", "f1")
            },
            "per_label": {
                lbl: {
                    m: _agg_mean_std([r[mode]["per_label"][lbl][m] for r in seed_results])
                    for m in ("precision", "recall", "f1")
                }
                for lbl in LABELS
            },
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved NER predictions.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default="results/eacl-2027",
        help="Packaged results directory (e.g., results/eacl-2027) containing llm/ and supervised/.",
    )
    parser.add_argument("--agents-dir", type=Path, default=Path(".agents"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.results_dir is not None:
        llm_dir = args.results_dir / "llm"
        ref_file = llm_dir / "5shot_gemma_4_26b_results.json"
        llm_files = sorted(llm_dir.glob("*_results.json"), key=lambda p: p.name)
        supervised_paths = {
            model_key: {
                s: args.results_dir / "supervised" / model_key / f"predictions_seed{s}.json"
                for s in SEEDS
            }
            for model_key in ("greekbert_bio", "spanmarker_greekbert", "gliner2_lora", "qwen3_8b_lora")
        }
        output_json = args.output_json or (args.results_dir / "eval_summary_exact_partial.json")
    else:
        llm_0_5_dir = args.agents_dir / "llm_ner_extraction_20260802_1526"
        krikri_const_dir = args.agents_dir / "llm_ner_extraction_krikri_constrained"
        ref_file = llm_0_5_dir / "5shot_gemma_4_26b_results.json"

        # Collect all LLM result JSONs (k in {0, 5} + k in {1, 3, 10})
        llm_files = list(llm_0_5_dir.glob("*_results.json")) + list(
            krikri_const_dir.glob("*_results.json")
        )
        for k_dir in sorted(
            list(args.logs_dir.glob("llm_ner_extraction_20261122_16*"))
            + list(args.logs_dir.glob("llm_ner_extraction_20261123_*"))
        ):
            llm_files.extend(k_dir.glob("*_results.json"))

        # Collect 5-seed supervised prediction files
        supervised_paths = {
            "greekbert_bio": {
                s: args.models_dir / "greekbert_ner" / f"seed_{s}" / f"predictions_seed{s}.json"
                for s in SEEDS
            },
            "spanmarker_greekbert": {
                s: args.models_dir / "spanmarker_greekbert" / f"seed_{s}" / f"predictions_seed{s}.json"
                for s in SEEDS
            },
            "gliner2_lora": {
                42: args.agents_dir / "gliner2_eval_artifacts" / "gliner2_predictions.json",
                100: args.logs_dir / "gliner2_eval_seed100" / "gliner2_predictions.json",
                2026: args.logs_dir / "gliner2_eval_seed2026" / "gliner2_predictions.json",
                7: args.logs_dir / "gliner2_eval_seed7" / "gliner2_predictions.json",
                99: args.logs_dir / "gliner2_eval_seed99" / "gliner2_predictions.json",
            },
        }
        output_json = args.output_json or Path("tmp/eval_summary_exact_partial.json")

    ground_truths = json.loads(ref_file.read_text())["ground_truths"]

    llm_summary: dict[str, dict] = {}
    for res_path in sorted(llm_files, key=lambda p: p.name):
        data = json.loads(res_path.read_text())
        name = data["model_name"]
        preds = data["predictions"]
        llm_summary[name] = {
            "exact": score_predictions(preds, ground_truths, mode="exact"),
            "token": score_predictions(preds, ground_truths, mode="token"),
        }

    supervised_per_seed: dict[str, dict[str, dict]] = {}
    supervised_summary: dict[str, dict] = {}
    for model_key, seed_map in supervised_paths.items():
        per_seed = {}
        for s, pred_path in seed_map.items():
            preds = json.loads(pred_path.read_text())
            per_seed[str(s)] = {
                "exact": score_predictions(preds, ground_truths, mode="exact"),
                "token": score_predictions(preds, ground_truths, mode="token"),
            }
        supervised_per_seed[model_key] = per_seed
        supervised_summary[model_key] = aggregate_seed_scores(list(per_seed.values()))

    print("=== LLMs (Exact P/R/F1 [Macro] | Token P/R/F1 [Macro]) ===")
    for name in sorted(llm_summary):
        ex, tk = llm_summary[name]["exact"], llm_summary[name]["token"]
        em, eM, tm, tM = ex["micro"], ex["macro"], tk["micro"], tk["macro"]
        print(
            f"{name:<28} | "
            f"{em['precision']:.2f}/{em['recall']:.2f}/{em['f1']:.2f} ({eM['f1']:.2f}) | "
            f"{tm['precision']:.2f}/{tm['recall']:.2f}/{tm['f1']:.2f} ({tM['f1']:.2f})"
        )

    print("\n=== Supervised 5-Seed Mean +/- Std (Exact | Token) ===")
    for model_key, agg in supervised_summary.items():
        ex, tk = agg["exact"], agg["token"]
        print(
            f"{model_key:<22} | "
            f"Exact P={ex['micro']['precision']['mean']:.3f}±{ex['micro']['precision']['std']:.3f} "
            f"R={ex['micro']['recall']['mean']:.3f}±{ex['micro']['recall']['std']:.3f} "
            f"F1={ex['micro']['f1']['mean']:.3f}±{ex['micro']['f1']['std']:.3f} "
            f"(Macro={ex['macro']['f1']['mean']:.3f}±{ex['macro']['f1']['std']:.3f}) | "
            f"Token F1={tk['micro']['f1']['mean']:.3f}±{tk['micro']['f1']['std']:.3f} "
            f"(Macro={tk['macro']['f1']['mean']:.3f}±{tk['macro']['f1']['std']:.3f})"
        )

    print("\n=== Supervised 5-Seed Per-Category Exact F1 (Mean +/- Std) ===")
    print(f"{'Category':<10} | {'GreekBERT':<14} | {'SpanMarker':<14} | {'GLiNER2':<14} | {'Qwen3-8B LoRA':<14}")
    print("-" * 77)
    for lbl in LABELS:
        gb = supervised_summary["greekbert_bio"]["exact"]["per_label"][lbl]["f1"]
        sm = supervised_summary["spanmarker_greekbert"]["exact"]["per_label"][lbl]["f1"]
        gl = supervised_summary["gliner2_lora"]["exact"]["per_label"][lbl]["f1"]
        ql = supervised_summary["qwen3_8b_lora"]["exact"]["per_label"][lbl]["f1"]
        print(
            f"{lbl:<10} | "
            f"{gb['mean']:.3f}±{gb['std']:.3f}    | "
            f"{sm['mean']:.3f}±{sm['std']:.3f}    | "
            f"{gl['mean']:.3f}±{gl['std']:.3f}    | "
            f"{ql['mean']:.3f}±{ql['std']:.3f}"
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as f:
        json.dump(
            {
                "llms": llm_summary,
                "supervised_per_seed": supervised_per_seed,
                "supervised_summary": supervised_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved complete summary to {output_json}")


if __name__ == "__main__":
    main()

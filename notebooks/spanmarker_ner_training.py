"""Fine-tuning SpanMarker (PL-Marker architecture) with GreekBERT for Archaeological NER.

Trains and evaluates a span-based NER model (SpanMarkerModel) initialized from
nlpaueb/bert-base-greek-uncased-v1 on the canonical Stalexan/archaeo-ner-greek
(eacl-2027 revision: 1,180 / 151 / 133) split across multiple random seeds.

Exports predictions in the same per-sentence dict[label, list[str]] format used
by GLiNER2, GreekBERT, and the LLM baselines.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from dotenv import find_dotenv, load_dotenv
from span_marker import SpanMarkerModel, Trainer
from transformers import TrainingArguments, set_seed

from archaeo_ner_greek.logging_config import setup_logging

LABELS = [
    "ARTEFACT",
    "PERIOD",
    "LOCATION",
    "CONTEXT",
    "MATERIAL",
    "SPECIES",
    "PERSON",
    "FEATURE",
]

BIO_LABELS = ["O"] + [f"{prefix}-{lbl}" for lbl in LABELS for prefix in ("B", "I")]
BIO_LABEL2ID = {lbl: idx for idx, lbl in enumerate(BIO_LABELS)}
DEFAULT_ENCODER_ID = "nlpaueb/bert-base-greek-uncased-v1"
REPO_ID = "Stalexan/archaeo-ner-greek"
DATASET_REVISION = "eacl-2027"


def _parse_entities(raw_output) -> dict[str, list[str]]:
    if isinstance(raw_output, str):
        raw_output = json.loads(raw_output)
    ents = raw_output.get("entities", raw_output) if isinstance(raw_output, dict) else {}
    return {lbl: list(ents.get(lbl, []) or []) for lbl in LABELS}


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Split text into word and punctuation tokens with exact character offsets."""
    matches = list(re.finditer(r"\w+|[^\w\s]", text))
    tokens = [m.group(0) for m in matches]
    offsets = [(m.start(), m.end()) for m in matches]
    return tokens, offsets


def align_iob2_tags(
    tokens: list[str],
    offsets: list[tuple[int, int]],
    gold_labels: list[dict],
) -> list[str]:
    """Assign IOB2 string tags to tokens using gold character offsets."""
    char_spans = sorted(
        [(int(sp["start"]), int(sp["end"]), sp["label"]) for sp in (gold_labels or [])],
        key=lambda x: x[0],
    )
    tags: list[str] = []
    prev_span_idx = -1
    for tok_start, tok_end in offsets:
        matched_idx = -1
        matched_lbl = "O"
        for s_idx, (c_start, c_end, lbl) in enumerate(char_spans):
            if tok_start < c_end and tok_end > c_start:
                matched_idx = s_idx
                matched_lbl = lbl
                break
        if matched_idx == -1:
            tags.append("O")
        elif matched_idx != prev_span_idx:
            tags.append(f"B-{matched_lbl}")
        else:
            tags.append(f"I-{matched_lbl}")
        prev_span_idx = matched_idx
    return tags


def spans_to_entity_dict(
    text: str,
    offsets: list[tuple[int, int]],
    pred_spans: list[dict],
) -> dict[str, list[str]]:
    """Reconstruct exact substrings from SpanMarker predictions via token offsets."""
    result: dict[str, list[str]] = {lbl: [] for lbl in LABELS}
    for sp in pred_spans:
        lbl = sp.get("label")
        if lbl not in result:
            continue
        w_start = int(sp["word_start_index"])
        w_end = int(sp["word_end_index"])
        if 0 <= w_start < w_end <= len(offsets):
            c_start = offsets[w_start][0]
            c_end = offsets[w_end - 1][1]
            substr = text[c_start:c_end].strip()
            if substr:
                result[lbl].append(substr)
    return result


def compute_exact_micro_f1(
    predictions: list[dict[str, list[str]]],
    ground_truths: list[dict[str, list[str]]],
) -> dict[str, float]:
    """Sentence-level 1-to-1 multiset exact-match P, R, and Micro-F1."""
    tp = fp = fn = 0
    for pred_d, gt_d in zip(predictions, ground_truths):
        for lbl in LABELS:
            golds = list(gt_d.get(lbl, []) or [])
            for p in pred_d.get(lbl, []) or []:
                if p in golds:
                    tp += 1
                    golds.remove(p)
                else:
                    fp += 1
            fn += len(golds)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SpanMarker (GreekBERT) for Archaeological NER.")
    parser.add_argument("--encoder-id", type=str, default=DEFAULT_ENCODER_ID)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 99])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--entity-max-length", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/spanmarker_greekbert"))
    parser.add_argument("--dry-run", action="store_true", help="Verify IOB2 alignment on CPU without training.")
    args = parser.parse_args()

    load_dotenv(find_dotenv())
    setup_logging()
    logger = logging.getLogger(__name__)
    hf_token = os.getenv("HF_TOKEN")

    logger.info("Loading dataset %s (revision=%s)...", REPO_ID, DATASET_REVISION)
    raw_ds = load_dataset(REPO_ID, name="default", token=hf_token, revision=DATASET_REVISION)

    def _prepare_split(split_name: str):
        texts: list[str] = []
        gold_dicts: list[dict[str, list[str]]] = []
        tokens_list: list[list[str]] = []
        offsets_list: list[list[tuple[int, int]]] = []
        records: list[dict] = []
        for row in raw_ds[split_name]:
            text = row["input"]
            ents = _parse_entities(row["output"])
            toks, offs = tokenize_with_offsets(text)
            tags = align_iob2_tags(toks, offs, row["labels"])
            texts.append(text)
            gold_dicts.append(ents)
            tokens_list.append(toks)
            offsets_list.append(offs)
            records.append({"tokens": toks, "ner_tags": [BIO_LABEL2ID[t] for t in tags]})
        return Dataset.from_list(records), texts, gold_dicts, tokens_list, offsets_list

    train_ds, _, _, _, _ = _prepare_split("train")
    val_ds, _, _, _, _ = _prepare_split("validation")
    test_ds, test_texts, test_golds, test_tokens, test_offsets = _prepare_split("test")
    logger.info("Prepared splits: train=%d, val=%d, test=%d", len(train_ds), len(val_ds), len(test_ds))

    if args.dry_run:
        # Round-trip check: convert IOB2 integer tag IDs back to substrings via offsets
        decoded = []
        for txt, offs, rec in zip(test_texts, test_offsets, test_ds):
            spans = []
            cur_lbl, start_i = None, -1
            for idx, tag_id in enumerate(rec["ner_tags"]):
                tag = BIO_LABELS[int(tag_id)]
                if tag == "O":
                    if cur_lbl is not None:
                        spans.append({"label": cur_lbl, "word_start_index": start_i, "word_end_index": idx})
                        cur_lbl = None
                elif tag.startswith("B-"):
                    if cur_lbl is not None:
                        spans.append({"label": cur_lbl, "word_start_index": start_i, "word_end_index": idx})
                    cur_lbl, start_i = tag[2:], idx
            if cur_lbl is not None:
                spans.append({"label": cur_lbl, "word_start_index": start_i, "word_end_index": len(rec["ner_tags"])})
            decoded.append(spans_to_entity_dict(txt, offs, spans))
        rt = compute_exact_micro_f1(decoded, test_golds)
        logger.info("Dry-run gold IOB2 round-trip exact F1 on test (N=%d): P=%.4f, R=%.4f, F1=%.4f",
                    len(test_ds), rt["precision"], rt["recall"], rt["f1"])
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        logger.info("=== Training SpanMarker (%s) seed=%d ===", args.encoder_id, seed)
        set_seed(seed)
        seed_dir = args.output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        model = SpanMarkerModel.from_pretrained(
            args.encoder_id,
            labels=BIO_LABELS,
            model_max_length=256,
            marker_max_length=128,
            entity_max_length=args.entity_max_length,
        )

        train_args = TrainingArguments(
            output_dir=str(seed_dir / "checkpoints"),
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            warmup_ratio=0.1,
            weight_decay=0.01,
            fp16=torch.cuda.is_available(),
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_overall_f1",
            greater_is_better=True,
            save_total_limit=1,
            seed=seed,
            logging_strategy="epoch",
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
        )
        trainer.train()

        best_dir = seed_dir / "best"
        model.save_pretrained(best_dir)

        raw_preds = model.predict(test_tokens, batch_size=args.batch_size)
        test_preds = [
            spans_to_entity_dict(txt, offs, sp_list)
            for txt, offs, sp_list in zip(test_texts, test_offsets, raw_preds)
        ]
        test_metrics = compute_exact_micro_f1(test_preds, test_golds)
        logger.info("Seed %d Test Exact: P=%.4f, R=%.4f, F1=%.4f",
                    seed, test_metrics["precision"], test_metrics["recall"], test_metrics["f1"])

        with (seed_dir / f"predictions_seed{seed}.json").open("w") as f:
            json.dump(test_preds, f, indent=2, ensure_ascii=False)
        with (seed_dir / f"metrics_seed{seed}.json").open("w") as f:
            json.dump(test_metrics, f, indent=2)


if __name__ == "__main__":
    main()

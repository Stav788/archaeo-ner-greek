"""Fine-tuning GreekBERT (nlpaueb/bert-base-greek-uncased-v1) for Archaeological NER.

Trains and evaluates a 17-label BIO token-classification baseline on the
canonical Stalexan/archaeo-ner-greek (eacl-2027 revision: 1,180 / 151 / 133) split
across multiple random seeds, exporting predictions in the same per-sentence
dict[label, list[str]] format used by GLiNER2 and the LLM baselines.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_dataset
from dotenv import find_dotenv, load_dotenv
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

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
LABEL2ID = {lbl: idx for idx, lbl in enumerate(BIO_LABELS)}
ID2LABEL = {idx: lbl for idx, lbl in enumerate(BIO_LABELS)}

DEFAULT_MODEL_ID = "nlpaueb/bert-base-greek-uncased-v1"
REPO_ID = "Stalexan/archaeo-ner-greek"
DATASET_REVISION = "eacl-2027"


def _parse_entities(raw_output) -> dict[str, list[str]]:
    if isinstance(raw_output, str):
        raw_output = json.loads(raw_output)
    ents = raw_output.get("entities", raw_output) if isinstance(raw_output, dict) else {}
    return {lbl: list(ents.get(lbl, []) or []) for lbl in LABELS}


def encode_example(
    text: str,
    gold_labels: list[dict],
    tokenizer,
    max_length: int = 512,
) -> dict:
    """Tokenize sentence and assign subword-level BIO label IDs from gold offsets."""
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    offsets = encoding["offset_mapping"]
    char_spans = sorted(
        [(int(sp["start"]), int(sp["end"]), sp["label"]) for sp in (gold_labels or [])],
        key=lambda x: x[0],
    )

    label_ids: list[int] = []
    prev_span_idx = -1
    for tok_start, tok_end in offsets:
        if tok_start == tok_end:
            label_ids.append(-100)
            prev_span_idx = -1
            continue

        matched_idx = -1
        matched_lbl = "O"
        for s_idx, (c_start, c_end, lbl) in enumerate(char_spans):
            if tok_start < c_end and tok_end > c_start:
                matched_idx = s_idx
                matched_lbl = lbl
                break

        if matched_idx == -1:
            label_ids.append(LABEL2ID["O"])
        elif matched_idx != prev_span_idx:
            label_ids.append(LABEL2ID[f"B-{matched_lbl}"])
        else:
            label_ids.append(LABEL2ID[f"I-{matched_lbl}"])
        prev_span_idx = matched_idx

    encoding["labels"] = label_ids
    return encoding


def decode_bio_to_entities(
    text: str,
    offsets: list[tuple[int, int]],
    pred_ids: list[int],
) -> dict[str, list[str]]:
    """Decode predicted BIO tag IDs back into exact substrings per category."""
    result: dict[str, list[str]] = {lbl: [] for lbl in LABELS}
    cur_lbl: str | None = None
    cur_start = -1
    cur_end = -1

    def _flush() -> None:
        nonlocal cur_lbl, cur_start, cur_end
        if cur_lbl is not None and 0 <= cur_start < cur_end <= len(text):
            span = text[cur_start:cur_end].strip()
            if span:
                result[cur_lbl].append(span)
        cur_lbl = None
        cur_start = -1
        cur_end = -1

    for (tok_start, tok_end), tag_id in zip(offsets, pred_ids):
        if tok_start == tok_end or tag_id < 0:
            _flush()
            continue

        tag = ID2LABEL[int(tag_id)]
        if tag == "O":
            _flush()
        elif tag.startswith("B-"):
            _flush()
            cur_lbl = tag[2:]
            cur_start = tok_start
            cur_end = tok_end
        elif tag.startswith("I-"):
            lbl = tag[2:]
            if cur_lbl == lbl:
                cur_end = tok_end
            else:
                _flush()
                cur_lbl = lbl
                cur_start = tok_start
                cur_end = tok_end

    _flush()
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
    parser = argparse.ArgumentParser(description="Fine-tune GreekBERT for Archaeological NER.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 99])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/greekbert_ner"))
    parser.add_argument("--dry-run", action="store_true", help="Verify data alignment on CPU without training.")
    args = parser.parse_args()

    load_dotenv(find_dotenv())
    setup_logging()
    logger = logging.getLogger(__name__)
    hf_token = os.getenv("HF_TOKEN")

    logger.info("Loading dataset %s (revision=%s)...", REPO_ID, DATASET_REVISION)
    raw_ds = load_dataset(REPO_ID, name="default", token=hf_token, revision=DATASET_REVISION)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)

    def _prepare_split(split_name: str):
        texts: list[str] = []
        gold_dicts: list[dict[str, list[str]]] = []
        offsets_list: list[list[tuple[int, int]]] = []
        records: list[dict] = []
        for row in raw_ds[split_name]:
            text = row["input"]
            ents = _parse_entities(row["output"])
            enc = encode_example(text, row["labels"], tokenizer)
            texts.append(text)
            gold_dicts.append(ents)
            offsets_list.append(enc.pop("offset_mapping"))
            records.append(enc)
        hf_split = Dataset.from_list(records)
        return hf_split, texts, gold_dicts, offsets_list

    train_ds, _, _, _ = _prepare_split("train")
    val_ds, val_texts, val_golds, val_offsets = _prepare_split("validation")
    test_ds, test_texts, test_golds, test_offsets = _prepare_split("test")
    logger.info("Prepared splits: train=%d, val=%d, test=%d", len(train_ds), len(val_ds), len(test_ds))

    if args.dry_run:
        # Round-trip check: decode gold BIO tags back to substrings on test split
        decoded_golds = [
            decode_bio_to_entities(txt, off, [lid if lid >= 0 else 0 for lid in rec["labels"]])
            for txt, off, rec in zip(test_texts, test_offsets, test_ds)
        ]
        rt = compute_exact_micro_f1(decoded_golds, test_golds)
        logger.info("Dry-run gold BIO round-trip exact F1 on test (N=%d): P=%.4f, R=%.4f, F1=%.4f",
                    len(test_ds), rt["precision"], rt["recall"], rt["f1"])
        return

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        logger.info("=== Training GreekBERT seed=%d ===", seed)
        set_seed(seed)
        seed_dir = args.output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        model = AutoModelForTokenClassification.from_pretrained(
            args.model_id,
            num_labels=len(BIO_LABELS),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

        def _val_metrics(eval_pred):
            logits, _ = eval_pred
            pred_ids = np.argmax(logits, axis=-1)
            preds = [
                decode_bio_to_entities(txt, off, pids[:len(off)])
                for txt, off, pids in zip(val_texts, val_offsets, pred_ids)
            ]
            return compute_exact_micro_f1(preds, val_golds)

        train_args = TrainingArguments(
            output_dir=str(seed_dir / "checkpoints"),
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=1,
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            warmup_ratio=0.1,
            weight_decay=0.01,
            fp16=torch.cuda.is_available(),
            seed=seed,
            logging_strategy="epoch",
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=_val_metrics,
        )
        trainer.train()

        test_out = trainer.predict(test_ds)
        test_pred_ids = np.argmax(test_out.predictions, axis=-1)
        test_preds = [
            decode_bio_to_entities(txt, off, pids[:len(off)])
            for txt, off, pids in zip(test_texts, test_offsets, test_pred_ids)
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

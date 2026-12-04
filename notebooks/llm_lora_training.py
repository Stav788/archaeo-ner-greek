"""LoRA fine-tuning of a small open-weight LLM for Greek Archaeological NER.

Trains and evaluates a causal LLM (default: Qwen/Qwen3-8B) with LoRA (PEFT + TRL
SFTTrainer) on the canonical Stalexan/archaeo-ner-greek (eacl-2027 revision: 1,180 /
151 / 133) split across one or more random seeds.

Exports test-set predictions (N=133) in the same per-sentence dict[label, list[str]]
format used by GLiNER2, GreekBERT, SpanMarker, and the zero-/few-shot LLMs.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import os
import time
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from dotenv import dotenv_values, find_dotenv, load_dotenv
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

import archaeo_ner_greek
from archaeo_ner_greek.logging_config import setup_logging

REPO_ID = "Stalexan/archaeo-ner-greek"
DATASET_REVISION = "eacl-2027"
DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"

PACKAGE_ROOT = Path(archaeo_ner_greek.__file__).parent
GUIDELINES_PATH = PACKAGE_ROOT / "resources" / "archaeoner_labels_definitions_v12_st.json"

LOGGER = logging.getLogger(__name__)


def load_entity_schema() -> tuple[dict[str, str], list[str]]:
    entity_descriptions = json.loads(GUIDELINES_PATH.read_text(encoding="utf-8"))
    return entity_descriptions, list(entity_descriptions.keys())


def build_system_prompt(labels: list[str]) -> str:
    cats = ", ".join(labels)
    return (
        "Extract all Greek archaeological named entities from the input text and return a JSON object "
        f"with keys [{cats}] mapped to lists of exact text substrings (empty list if none). Return JSON only."
    )


def extract_row_entities(row: dict, labels: list[str]) -> dict[str, list[str]]:
    text = row.get("input") or row.get("text") or row.get("sentence_field")
    entities: dict[str, list[str]] = {lbl: [] for lbl in labels}
    for obj in row.get("labels") or []:
        lbl = obj.get("label")
        start = obj.get("start")
        end = obj.get("end")
        if lbl in entities and start is not None and end is not None:
            mention = text[start:end].strip()
            if mention:
                entities[lbl].append(mention)
    return entities


def parse_llm_response(response_text: str, labels: list[str]) -> dict[str, list[str]]:
    value = (response_text or "").strip()
    if value.startswith("```"):
        lines = [ln for ln in value.splitlines() if not ln.strip().startswith("```")]
        value = "\n".join(lines).strip()
    if not value:
        return {lbl: [] for lbl in labels}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        # Fallback: extract first JSON object if trailing text exists
        start_idx = value.find("{")
        end_idx = value.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            try:
                parsed = json.loads(value[start_idx : end_idx + 1])
            except json.JSONDecodeError:
                LOGGER.warning("Failed to parse JSON: %s", value[:200])
                return {lbl: [] for lbl in labels}
        else:
            LOGGER.warning("Failed to parse JSON: %s", value[:200])
            return {lbl: [] for lbl in labels}
    if not isinstance(parsed, dict):
        return {lbl: [] for lbl in labels}
    return {
        lbl: [str(v) for v in (parsed.get(lbl, []) or [])] if isinstance(parsed.get(lbl), list) else []
        for lbl in labels
    }


def compute_exact_micro_f1(
    predictions: list[dict[str, list[str]]],
    ground_truths: list[dict[str, list[str]]],
    labels: list[str],
) -> dict[str, float]:
    tp = fp = fn = 0
    for pred_d, gt_d in zip(predictions, ground_truths):
        for lbl in labels:
            preds = list(pred_d.get(lbl, []) or [])
            rem_golds = list(gt_d.get(lbl, []) or [])
            for p in preds:
                if p in rem_golds:
                    tp += 1
                    rem_golds.remove(p)
                else:
                    fp += 1
            fn += len(rem_golds)
    p_score = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r_score = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p_score * r_score / (p_score + r_score) if (p_score + r_score) > 0 else 0.0
    return {"precision": p_score, "recall": r_score, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _apply_chat_template(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    sig = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def make_sft_dataset(split_ds, tokenizer, system_prompt: str, labels: list[str]) -> Dataset:
    records = []
    for row in split_ds:
        text = row.get("input") or row.get("text") or row.get("sentence_field")
        entities = extract_row_entities(row, labels)
        prompt_str = _apply_chat_template(
            tokenizer,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            add_generation_prompt=True,
        )
        completion_str = json.dumps(entities, ensure_ascii=False) + (tokenizer.eos_token or "")
        records.append({"prompt": prompt_str, "completion": completion_str})
    return Dataset.from_list(records)


def generate_test_predictions(
    model,
    tokenizer,
    test_ds,
    system_prompt: str,
    labels: list[str],
    max_new_tokens: int = 512,
) -> tuple[list[dict[str, list[str]]], list[str]]:
    model.eval()
    predictions: list[dict[str, list[str]]] = []
    raw_responses: list[str] = []
    for idx, row in enumerate(test_ds):
        text = row.get("input") or row.get("text") or row.get("sentence_field")
        prompt_str = _apply_chat_template(
            tokenizer,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        raw_responses.append(raw_text)
        predictions.append(parse_llm_response(raw_text, labels))
        if (idx + 1) % 25 == 0 or (idx + 1) == len(test_ds):
            LOGGER.info("Generated %d/%d test predictions", idx + 1, len(test_ds))
    return predictions, raw_responses


def run_seed(
    seed: int,
    model_id: str,
    ds,
    system_prompt: str,
    labels: list[str],
    output_root: Path,
    export_dir: Path | None,
    epochs: int,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    max_new_tokens: int,
) -> dict:
    set_seed(seed)
    t0 = time.time()
    seed_dir = output_root / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_sft = make_sft_dataset(ds["train"], tokenizer, system_prompt, labels)
    val_sft = make_sft_dataset(ds["validation"], tokenizer, system_prompt, labels)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    sft_args = SFTConfig(
        output_dir=str(seed_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        completion_only_loss=True,
        max_length=max_length,
        seed=seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_sft,
        eval_dataset=val_sft,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    LOGGER.info("Starting LoRA training: model=%s seed=%d epochs=%d", model_id, seed, epochs)
    trainer.train()

    adapter_dir = seed_dir / "best_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    trainer.model.config.use_cache = True
    predictions, raw_responses = generate_test_predictions(
        trainer.model,
        tokenizer,
        ds["test"],
        system_prompt,
        labels,
        max_new_tokens=max_new_tokens,
    )
    ground_truths = [extract_row_entities(row, labels) for row in ds["test"]]
    metrics = compute_exact_micro_f1(predictions, ground_truths, labels)
    elapsed = time.time() - t0

    pred_file = seed_dir / f"predictions_seed{seed}.json"
    pred_file.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    (seed_dir / f"raw_responses_seed{seed}.json").write_text(
        json.dumps(raw_responses, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (seed_dir / f"metrics_seed{seed}.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "seed": seed,
                "epochs": epochs,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "lr": lr,
                "exact_micro": metrics,
                "runtime_seconds": round(elapsed, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / f"predictions_seed{seed}.json").write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    LOGGER.info(
        "Seed %d finished in %.1fs | Test Exact P=%.4f R=%.4f F1=%.4f",
        seed,
        elapsed,
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    )

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tune a small open-weight LLM for Archaeo-NER-Greek.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 99])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/qwen3_8b_lora"))
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("results/eacl-2027/supervised/qwen3_8b_lora"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env_path = find_dotenv()
    if env_path:
        load_dotenv(env_path, override=True)
    env_vars = dotenv_values(env_path) if env_path else {}
    repo_id = env_vars.get("HF_REPO_ID") or os.environ.get("HF_REPO_ID") or REPO_ID
    hf_token = env_vars.get("HF_TOKEN") or os.environ.get("HF_TOKEN")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=str(args.output_dir / "training.log"))
    _, labels = load_entity_schema()
    system_prompt = build_system_prompt(labels)
    ds = load_dataset(repo_id, name="default", token=hf_token, revision=DATASET_REVISION)

    all_metrics = {}
    for seed in args.seeds:
        all_metrics[seed] = run_seed(
            seed=seed,
            model_id=args.model_id,
            ds=ds,
            system_prompt=system_prompt,
            labels=labels,
            output_root=args.output_dir,
            export_dir=args.export_dir,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
        )

    LOGGER.info("Completed all seeds: %s", {s: round(m["f1"], 4) for s, m in all_metrics.items()})


if __name__ == "__main__":
    main()

# EACL 2027 Findings Camera-Ready Evaluation Artifacts

This directory contains the complete test-set predictions ($N = 133$ sentences) and aggregated evaluation metrics reported in the EACL 2027 Findings camera-ready paper for **Archaeo-NER-Greek**.

## Directory Structure

- `eval_summary_exact_partial.json`: Aggregated Exact-Match and Token-Level Partial-Match micro/macro P, R, and $F_1$ (plus per-category scores and 5-seed $\text{mean} \pm \text{std}$) across all models.
- `llm/`: Zero- and few-shot ($k \in \{0, 1, 3, 5, 10\}$) test-set predictions and gold labels for:
  - `gemma_4_26b` (`google/gemma-4-26b-a4b-it`)
  - `gemma_4_31b` (`google/gemma-4-31b-it`)
  - `qwen3_32b` (`qwen/qwen3-32b`)
  - `qwen3_5_27b` (`qwen/qwen3.5-27b`)
  - `qwen3_5_35b_a3b` (`qwen/qwen3.5-35b-a3b`)
  - `qwen3_8_27b` (`qwen/qwen3.8-27b`)
  - `qwen3_8_flash` (`qwen/qwen3.8-flash`)
  - `deepseek_v4_1_flash` (`deepseek/deepseek-v4.1-flash`)
  - `llama_3_1_8b` (`meta-llama/llama-3.1-8b-instruct`)
  - `krikri_8b` (`ilsp/Llama-Krikri-8B-Instruct-v1.5`, unconstrained $k \in \{0, 1, 3, 5, 10\}$ and `outlines`-constrained $k \in \{0, 5\}$)
  - `phos_m3_14b` (`phos-m3-14b` staging endpoint for `PharosAIFactory/Phos-M3-14B-sft-preview`)
- `supervised/`: 5-seed (`42, 100, 2026, 7, 99`) test-set predictions for:
  - `greekbert_bio/` (`nlpaueb/bert-base-greek-uncased-v1` 17-label BIO)
  - `spanmarker_greekbert/` (`SpanMarker` with `GreekBERT` backbone)
  - `gliner2_lora/` (`fastino/gliner2-multi-v1` LoRA fine-tuned; per-seed validation-calibrated thresholds $\tau \in [0.4, 0.8]$: `seed 42`: `0.8`, `seed 100`: `0.7`, `seed 2026`: `0.4`, `seed 7`: `0.7`, `seed 99`: `0.6`)
  - `qwen3_8b_lora/` (`Qwen/Qwen3-8B` LoRA fine-tuned, $r=16, \alpha=32$)
- `zeroshot/`: `gliner2_predictions.json` (`fastino/gliner2-multi-v1`, $\tau = 0.5$, 133 test-set predictions).
- `analysis/`: GLiNER2 (seed 42) confusion matrix (`gliner2_confusion_matrix.png`), qualitative error log (`gliner2_qualitative_errors.tsv`), and 1,000-resample bootstrap output (`gliner2_seed42_bootstrap.log`).

## Reproducing the Metrics

From the repository root:

```bash
uv run python notebooks/evaluate_predictions.py --results-dir results/eacl-2027
```

This recomputes all Exact-Match and Token-Level Partial-Match tables from the saved predictions and regenerates `results/eacl-2027/eval_summary_exact_partial.json`.

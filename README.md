# Archaeo-NER-Greek

Archaeology today is confronted with a rapidly increasing volume of data, a large part of which takes the form of textual material. In the case of Greece, which has one of the densest archaeological landscapes worldwide, the volume of excavation reports, catalogues, and scholarly publications is particularly extensive. The systematic management and analysis of this information is becoming increasingly difficult using exclusively traditional methods. A promising approach for extracting structured information from archaeological texts is Named Entity Recognition (NER).

This work presents the development of a dataset specifically designed for Greek archaeology. A corpus consisting of 1,464 sentences was manually annotated according to a schema that includes eight entity types: Artefact, Context, Feature, Location, Material, Period, Person, and Species. To ensure quality, a subset of 195 sentences was independently annotated by two annotators, achieving an Inter-Annotator Agreement (IAA) micro F_1-score of 0.89 after the revision of the annotation guidelines, indicating high consistency in the annotation process.

The dataset was used to evaluate both fine-tuned small language models and state-of-the-art Large Language Models (LLMs) on the task of recognising archaeological entities in Greek texts. First, the GLiNER2 model (`fastino/gliner2-multi-v1`) was adapted via supervised fine-tuning, achieving a final micro-F1 score of 0.77 on the human-annotated test set.

Additionally, the dataset served as a benchmark for evaluating modern instruction-tuned LLMs in zero-shot and few-shot settings. The results highlighted the challenges posed by specialised archaeological terminology, multi-word entities, linguistic ambiguity, and the syntactic complexity of Greek archaeological texts. In particular, the LLM evaluation demonstrated complex in-context learning dynamics, where smaller models benefited from few-shot demonstrations while massive models exhibited in-context demonstration bias.

Overall, this work aims to create the first specialised resource for the application of NER to Greek archaeology and to provide a basis for future research on the extraction and organisation of archaeological information from Greek texts.

## Dataset

The dataset is available on the Hugging Face Dataset Hub at [Stalexan/archaeo-ner-greek](https://huggingface.co/datasets/Stalexan/archaeo-ner-greek). For the EACL 2027 Findings camera-ready experiments, all replication scripts pin the immutable `eacl-2027` dataset revision (`1,464` manually annotated Greek archaeological sentences):

- **Train**: 1,180 sentences
- **Validation**: 151 sentences
- **Test**: 133 sentences

## Pre-Trained Models (Hugging Face Hub)

All EACL 2027 5-seed supervised checkpoints and LoRA adapters (`seed_42`, `seed_100`, `seed_2026`, `seed_7`, `seed_99`) are hosted in the [Archaeo-NER-Greek (EACL 2027 Findings) Collection](https://huggingface.co/collections/Stalexan/archaeo-ner-greek-eacl-2027-findings-6b12dff52649831a8368f60f) and pinned at `revision="eacl-2027"`:

| Model | Base Model | 5-Seed Exact F1 | Hugging Face Hub |
| --- | --- | --- | --- |
| SpanMarker | `nlpaueb/bert-base-greek-uncased-v1` | `0.778±0.018` | [Stalexan/archaeo-ner-greek-spanmarker](https://huggingface.co/Stalexan/archaeo-ner-greek-spanmarker) |
| GLiNER2 LoRA | `fastino/gliner2-multi-v1` | `0.771±0.008` | [Stalexan/archaeo-ner-greek-gliner2-lora](https://huggingface.co/Stalexan/archaeo-ner-greek-gliner2-lora) |
| GreekBERT BIO | `nlpaueb/bert-base-greek-uncased-v1` | `0.750±0.021` | [Stalexan/archaeo-ner-greek-greekbert](https://huggingface.co/Stalexan/archaeo-ner-greek-greekbert) |
| Qwen3-8B LoRA | `Qwen/Qwen3-8B` | `0.748±0.017` | [Stalexan/archaeo-ner-greek-qwen3-8b-lora](https://huggingface.co/Stalexan/archaeo-ner-greek-qwen3-8b-lora) |

## EACL 2027 Replication

All scripts are executed in an isolated environment via `uv` (`uv sync` to install dependencies) and load `Stalexan/archaeo-ner-greek` at `revision="eacl-2027"`.

### 1. Offline Evaluation from Packaged Predictions

The packaged test-set predictions ($N = 133$) and aggregated summaries are stored in [`results/eacl-2027/`](results/eacl-2027/README.md). To recompute all Exact-Match and Token-Level Partial-Match metrics and regenerate `results/eacl-2027/eval_summary_exact_partial.json`:

```bash
uv run python notebooks/evaluate_predictions.py
# Equivalent to:
uv run python notebooks/evaluate_predictions.py --results-dir results/eacl-2027
```

### 2. Supervised Fine-Tuning

- **GreekBERT (17-label BIO, 5 seeds: `42 100 2026 7 99`)**:

```bash
uv run python notebooks/greekbert_ner_training.py
# Quick CPU data-alignment check:
uv run python notebooks/greekbert_ner_training.py --dry-run
```

- **SpanMarker (`nlpaueb/bert-base-greek-uncased-v1` backbone, 5 seeds)**:

```bash
uv run python notebooks/spanmarker_ner_training.py
# Quick CPU IOB2-alignment check:
uv run python notebooks/spanmarker_ner_training.py --dry-run
```

- **GLiNER2 (`fastino/gliner2-multi-v1` LoRA)**:

```bash
# Train and evaluate for a specific seed (e.g., 42, 100, 2026, 7, 99):
uv run python notebooks/gliner2_training.py --seed 42

# Evaluate an already fine-tuned adapter without retraining:
uv run python notebooks/gliner2_training.py --eval-only --adapter-path path/to/your/saved_adapter --threshold 0.8
```

- **Qwen3-8B LoRA (`Qwen/Qwen3-8B`, $r=16, \alpha=32$, 5 seeds)**:

```bash
uv run python notebooks/llm_lora_training.py
```

### 3. LLM Prompting Evaluation (Zero- and Few-Shot)

The LLM evaluation script relies on OpenRouter (`OPENROUTER_API_KEY`) for API-hosted models and local inference (`vLLM` / `transformers`, plus optional `outlines` via `--constrained`) for open-weight domain models (`krikri`, `phos`).

```bash
# Run all configured models at 0-shot and 5-shot (default):
uv run python notebooks/llm_ner_evaluation.py --model all

# Evaluate a specific model across EACL 2027 shot counts:
uv run python notebooks/llm_ner_evaluation.py --model gemma_31b --shots 0 1 3 5 10

# Quick smoke test on 10 test sentences:
uv run python notebooks/llm_ner_evaluation.py --model llama --samples 10
```

Available `--model` choices: `gemma`, `gemma_31b`, `llama`, `qwen`, `qwen35_27b`, `qwen35_35b`, `deepseek_v41`, `qwen38_flash`, `qwen38_27b`, `krikri`, `phos`, `all`.

## Language

Modern Greek




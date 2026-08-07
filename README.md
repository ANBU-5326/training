# Tanglish to Tamil Qwen 8B Fine-Tuning Pipeline (JSONL ChatML)

A specialized pipeline for converting Tanglish (Romanized Tamil) datasets into **ChatML JSONL** format and fine-tuning **Qwen 3:8B / Qwen 2.5 7B/3B** language models using LoRA / QLoRA for Tanglish-to-Tamil transliteration & translation.

---

## JSONL ChatML Format Structure

Each record in the dataset is formatted according to Qwen's native ChatML structure:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an expert Tanglish-to-Tamil translator. Translate the given Tanglish (Romanized Tamil) text accurately into native Tamil script."
    },
    {
      "role": "user",
      "content": "palae palae palae paagubali"
    },
    {
      "role": "assistant",
      "content": "பலே பலே பலே பாகுபலி"
    }
  ]
}
```

---

## Directory Structure

```
training/
│
├── data/
│   ├── raw/
│   │   └── tanglish/
│   │       ├── tan_tam.csv
│   │       └── qwen_tan_tam.jsonl   # Generated ChatML JSONL dataset
│   │
│   ├── processed/
│   └── splits/                      # train.jsonl, val.jsonl, test.jsonl
│
├── convert_csv_to_jsonl.py          # Standalone CSV -> JSONL converter
├── translating_data (1).csv         # 22,000+ line Tanglish-Tamil dataset
│
├── training/
│   ├── __init__.py
│   ├── config.py                    # Qwen 8B hyperparams & LoRA settings
│   ├── dataset.py                   # JSONL ChatML dataset tokenizer & splits
│   ├── model.py                     # Qwen AutoModelForCausalLM + PEFT LoRA setup
│   └── train.py                     # SFT fine-tuning script
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                   # BLEU, Character Error Rate (CER), Exact Match
│   └── evaluate.py                  # Evaluation runner for Qwen model & adapter
│
├── requirements.txt
└── README.md
```

---

## Quickstart Guide

### 1. Convert CSV to Qwen JSONL Format
To convert your CSV dataset (`translating_data (1).csv` or `tan_tam.csv`) into ChatML JSONL format:
```bash
python convert_csv_to_jsonl.py
```
This generates `data/raw/tanglish/qwen_tan_tam.jsonl`.

### 2. Fine-tune Qwen 8B Model
Run the fine-tuning script to automatically split `qwen_tan_tam.jsonl` into `train.jsonl`, `val.jsonl`, `test.jsonl` and train with LoRA:
```bash
python -m training.train
```

### 3. Evaluate Fine-Tuned Model
Run evaluation to test predictions on the test set and calculate BLEU score, Character Error Rate (CER), and Exact Match accuracy:
```bash
python -m evaluation.evaluate
```
Results will be exported to `evaluation_results/qwen_eval_predictions.csv`.

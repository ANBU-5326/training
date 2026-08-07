import os
import json
import pandas as pd
from typing import Tuple, List, Dict, Any
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from training.config import Config

def csv_to_qwen_jsonl(csv_path: str, jsonl_output_path: str, config: Config) -> str:
    """Converts CSV (Tanglish, Tamil) dataset to ChatML JSONL format for Qwen."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Source CSV file not found at {csv_path}")

    print(f"Reading CSV dataset from {csv_path}...")
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except Exception:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")

    src_col, tgt_col = config.SOURCE_COL, config.TARGET_COL
    if src_col not in df.columns or tgt_col not in df.columns:
        if "tanglish" in df.columns and "tamil" in df.columns:
            src_col, tgt_col = "tanglish", "tamil"
        else:
            src_col, tgt_col = df.columns[0], df.columns[1]

    print(f"Converting columns ('{src_col}' -> '{tgt_col}') to Qwen ChatML JSONL...")
    os.makedirs(os.path.dirname(jsonl_output_path), exist_ok=True)

    json_lines = []
    for idx, row in df.iterrows():
        src_text = str(row[src_col]).strip() if pd.notna(row[src_col]) else ""
        tgt_text = str(row[tgt_col]).strip() if pd.notna(row[tgt_col]) else ""

        if not src_text or not tgt_text:
            continue

        entry = {
            "messages": [
                {"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": src_text},
                {"role": "assistant", "content": tgt_text}
            ]
        }
        json_lines.append(entry)

    with open(jsonl_output_path, "w", encoding="utf-8") as f:
        for line in json_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"Saved {len(json_lines)} JSONL ChatML entries to {jsonl_output_path}")
    return jsonl_output_path

def prepare_and_split_jsonl(config: Config) -> Tuple[str, str, str]:
    """Ensures raw CSV is converted to JSONL and splits into train.jsonl, val.jsonl, test.jsonl."""
    # Find CSV source
    csv_file = config.LARGE_CSV_PATH if os.path.exists(config.LARGE_CSV_PATH) else config.RAW_CSV_PATH
    
    if not os.path.exists(config.RAW_JSONL_PATH):
        csv_to_qwen_jsonl(csv_file, config.RAW_JSONL_PATH, config)

    # Read JSONL entries
    with open(config.RAW_JSONL_PATH, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    # Train / Val / Test Split
    train_data, rem_data = train_test_split(
        entries,
        test_size=(config.VAL_RATIO + config.TEST_RATIO),
        random_state=config.SEED
    )
    relative_test_ratio = config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_data, test_data = train_test_split(
        rem_data,
        test_size=relative_test_ratio,
        random_state=config.SEED
    )

    os.makedirs(config.SPLITS_DIR, exist_ok=True)
    train_path = os.path.join(config.SPLITS_DIR, "train.jsonl")
    val_path = os.path.join(config.SPLITS_DIR, "val.jsonl")
    test_path = os.path.join(config.SPLITS_DIR, "test.jsonl")

    for path, data in [(train_path, train_data), (val_path, val_data), (test_path, test_data)]:
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Dataset JSONL splits ready: Train ({len(train_data)}), Val ({len(val_data)}), Test ({len(test_data)})")
    return train_path, val_path, test_path

class QwenDataset(Dataset):
    """PyTorch Dataset for Qwen ChatML JSONL formatting."""

    def __init__(self, jsonl_path: str, tokenizer: Any, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        messages = self.data[idx]["messages"]
        
        # Apply chat template for full conversation (prompt + response)
        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        # Apply chat template for prompt only (excluding final assistant message)
        prompt_text = self.tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        )

        encoded = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        # Prompt masking (set prompt tokens to -100 so loss is computed ONLY on response tokens)
        prompt_encoded = self.tokenizer(
            prompt_text,
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        prompt_len = prompt_encoded["input_ids"].shape[1]
        if prompt_len < labels.shape[0]:
            labels[:prompt_len] = -100

        # Mask padding tokens
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

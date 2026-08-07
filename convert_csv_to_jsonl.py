import os
import csv
import json

SYSTEM_PROMPT = "You are an expert Tanglish-to-Tamil translator. Translate the given Tanglish (Romanized Tamil) text accurately into native Tamil script."

def convert_csv_to_jsonl(csv_path: str, output_jsonl_path: str):
    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        return

    print(f"Reading CSV dataset from {csv_path}...")
    
    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)

    count = 0
    with open(csv_path, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.reader(csv_file)
        
        # Read header
        header = next(reader, None)
        if not header:
            print("Error: Empty CSV file.")
            return

        # Determine column indices
        src_idx, tgt_idx = 0, 1
        for i, col in enumerate(header):
            col_clean = col.strip().lower()
            if col_clean in ["en", "tanglish"]:
                src_idx = i
            elif col_clean in ["ta", "tamil"]:
                tgt_idx = i

        print(f"Using column index {src_idx} ('{header[src_idx]}') as source and {tgt_idx} ('{header[tgt_idx]}') as target.")

        with open(output_jsonl_path, mode="w", encoding="utf-8") as jsonl_file:
            for row in reader:
                if len(row) <= max(src_idx, tgt_idx):
                    continue
                
                src_text = row[src_idx].strip()
                tgt_text = row[tgt_idx].strip()

                if not src_text or not tgt_text:
                    continue

                entry = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": src_text},
                        {"role": "assistant", "content": tgt_text}
                    ]
                }
                jsonl_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                count += 1

    print(f"Successfully converted {count} pairs into ChatML JSONL at:\n{output_jsonl_path}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Check for translating_data (1).csv first
    large_csv = os.path.join(base_dir, "translating_data (1).csv")
    raw_jsonl = os.path.join(base_dir, "data", "raw", "tanglish", "qwen_tan_tam.jsonl")
    
    if os.path.exists(large_csv):
        convert_csv_to_jsonl(large_csv, raw_jsonl)
    else:
        sample_csv = os.path.join(base_dir, "data", "raw", "tanglish", "tan_tam.csv")
        convert_csv_to_jsonl(sample_csv, raw_jsonl)

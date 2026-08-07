import os
import json
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from training.config import Config
from evaluation.metrics import evaluate_predictions

def evaluate_qwen(adapter_path: str = None, test_jsonl_path: str = None):
    config = Config()

    adapter_path = adapter_path or os.path.join(config.OUTPUT_DIR, "best_qwen_adapter")
    test_jsonl_path = test_jsonl_path or os.path.join(config.SPLITS_DIR, "test.jsonl")

    if not os.path.exists(test_jsonl_path):
        print(f"Test split not found at {test_jsonl_path}. Checking raw JSONL...")
        test_jsonl_path = config.RAW_JSONL_PATH

    print(f"Loading test JSONL dataset from {test_jsonl_path}...")
    with open(test_jsonl_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]

    print(f"Loading base Qwen model: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True
    )

    if os.path.exists(adapter_path):
        print(f"Loading fine-tuned LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        print("Fine-tuned adapter not found, running evaluation on base Qwen model...")
        model = base_model

    model.eval()

    sources = []
    targets = []
    predictions = []

    print("Running evaluation inference...")
    for entry in data:
        messages = entry["messages"]
        system_content = messages[0]["content"] if len(messages) > 0 else config.SYSTEM_PROMPT
        user_content = messages[1]["content"] if len(messages) > 1 else ""
        target_content = messages[2]["content"] if len(messages) > 2 else ""

        prompt_messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                temperature=0.1,
                do_sample=False
            )

        output_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        pred_text = tokenizer.decode(output_tokens, skip_special_tokens=True).strip()

        sources.append(user_content)
        targets.append(target_content)
        predictions.append(pred_text)

    # Compute evaluation metrics
    results = evaluate_predictions(predictions, targets)

    print("\n=== Qwen Evaluation Results ===")
    for k, v in results.items():
        print(f"{k}: {v}")

    # Export report
    output_dir = os.path.join(config.BASE_DIR, "evaluation_results")
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "qwen_eval_predictions.csv")

    pd.DataFrame({
        "tanglish": sources,
        "ground_truth_tamil": targets,
        "qwen_predicted_tamil": predictions
    }).to_csv(report_path, index=False, encoding="utf-8-sig")

    print(f"Detailed prediction report saved to {report_path}")

if __name__ == "__main__":
    evaluate_qwen()

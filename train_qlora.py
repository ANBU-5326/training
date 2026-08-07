import os
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

# -----------------------------
# 1. CONFIGURATION
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"  # or "Qwen/Qwen3-8B"
DATA_PATH = BASE_DIR / "data" / "splits" / "train.jsonl"
OUTPUT_DIR = BASE_DIR / "models" / "thirukkural_qlora"

# -----------------------------
# 2. LOAD TOKENIZER + QUANTIZED MODEL (QLoRA 4-bit)
# -----------------------------
print(f"Loading tokenizer for model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Determine precision based on GPU hardware capability
compute_dtype = (
    torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else torch.float16
)

print(f"Configuring 4-bit BitsAndBytes NF4 Quantization (compute dtype: {compute_dtype})...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
)

print(f"Loading quantized base model: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

# Disable caching for gradient checkpointing compatibility during training
model.config.use_cache = False

# Prepare model for 4-bit/8-bit QLoRA fine-tuning
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# -----------------------------
# 3. APPLY LORA ADAPTERS (QLoRA)
# -----------------------------
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# -----------------------------
# 4. LOAD & FORMAT DATASET
# -----------------------------
if not DATA_PATH.exists():
    print(f"Warning: Dataset file not found at {DATA_PATH}. Please ensure your dataset is placed at the specified path.")

print("Loading dataset...")
dataset = load_dataset("json", data_files=str(DATA_PATH))["train"]


def format_example(example):
    """Format input example to ChatML standard or fallback instruction format."""
    messages = example.get("messages")

    if isinstance(messages, list) and messages:
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        prompt_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )

        return {
            "text": full_text,
            "prompt_text": prompt_text,
        }

    # Fallback formatting for Thirukkural or instruction dataset format
    kural = example.get("kural", "")
    vilakkam = example.get("vilakkam", "")

    prompt_text = f"### Instruction:\nஇந்த திருக்குறளின் சரியான மற்றும் முழுமையான விளக்கத்தை தமிழில் எழுதவும்.\n\n### Input:\n{kural}\n\n### Response:\n"
    full_text = f"{prompt_text}{vilakkam}"

    return {
        "text": full_text,
        "prompt_text": prompt_text,
    }


dataset = dataset.map(format_example)

# -----------------------------
# 5. TOKENIZE & APPLY LABEL MASKING
# -----------------------------
def tokenize(example):
    full_text = example["text"]
    prompt_text = example.get("prompt_text", "")

    tokens = tokenizer(
        full_text,
        truncation=True,
        max_length=768,
        padding="max_length",
    )

    labels = list(tokens["input_ids"])

    # Mask prompt tokens (-100) so loss is computed only on the response
    if prompt_text:
        prompt_tokens = tokenizer(
            prompt_text,
            truncation=True,
            max_length=768,
            add_special_tokens=True,
        )["input_ids"]

        prompt_len = min(len(prompt_tokens), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

    # Mask padding tokens (-100) so loss is not computed on pad tokens
    labels = [-100 if token_id == tokenizer.pad_token_id else token_id for token_id in labels]

    tokens["labels"] = labels
    return tokens


print("Tokenizing and masking prompt labels in dataset...")
dataset = dataset.map(tokenize, batched=False)

# -----------------------------
# 6. TRAINING ARGUMENTS SETUP
# -----------------------------
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=4,
    learning_rate=2e-4,
    fp16=(not torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    optim="paged_adamw_8bit",  # 8-bit Paged AdamW Optimizer for QLoRA
    gradient_checkpointing=True,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    report_to="none",
)

# -----------------------------
# 7. TRAIN
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
)

print("🚀 Starting QLoRA Training...")
trainer.train()

# -----------------------------
# 8. SAVE ADAPTER & TOKENIZER
# -----------------------------
print(f"Saving QLoRA fine-tuned adapter to {OUTPUT_DIR}...")
model.save_pretrained(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

print("✅ QLoRA Training complete!")

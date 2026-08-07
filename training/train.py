import os
import torch
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from training.config import Config
from training.dataset import prepare_and_split_jsonl, QwenDataset
from training.model import load_qwen_model_and_tokenizer

def train():
    config = Config()

    print("=== Starting Qwen 8B Fine-Tuning Pipeline (JSONL ChatML) ===")

    # 1. Prepare JSONL dataset splits from CSV / JSONL
    train_path, val_path, _ = prepare_and_split_jsonl(config)

    # 2. Load Qwen Model and Tokenizer
    model, tokenizer = load_qwen_model_and_tokenizer(config)

    # 3. Create PyTorch datasets
    train_dataset = QwenDataset(train_path, tokenizer, config.MAX_SEQ_LENGTH)
    val_dataset = QwenDataset(val_path, tokenizer, config.MAX_SEQ_LENGTH)

    # 4. Data Collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True
    )

    # 5. Define Training Arguments
    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.EPOCHS,
        warmup_ratio=config.WARMUP_RATIO,
        weight_decay=config.WEIGHT_DECAY,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=not torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        optim=config.OPTIMIZER if config.USE_QLORA else "adamw_torch",
        gradient_checkpointing=True,
        report_to="none"
    )

    # 6. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator
    )

    # 7. Start Training
    print("Beginning Qwen model fine-tuning...")
    trainer.train()

    # 8. Save fine-tuned LoRA model weights & tokenizer
    final_path = os.path.join(config.OUTPUT_DIR, "best_qwen_adapter")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"Fine-tuning complete! Model adapter saved to {final_path}")

if __name__ == "__main__":
    train()

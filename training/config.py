import os
from dataclasses import dataclass, field
from typing import List

@dataclass
class Config:
    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    LARGE_CSV_PATH: str = os.path.join(BASE_DIR, "translating_data (1).csv")
    RAW_CSV_PATH: str = os.path.join(BASE_DIR, "data", "raw", "tanglish", "tan_tam.csv")
    RAW_JSONL_PATH: str = os.path.join(BASE_DIR, "data", "raw", "tanglish", "qwen_tan_tam.jsonl")
    PROCESSED_DATA_DIR: str = os.path.join(BASE_DIR, "data", "processed")
    SPLITS_DIR: str = os.path.join(BASE_DIR, "data", "splits")
    OUTPUT_DIR: str = os.path.join(BASE_DIR, "checkpoints_qwen")

    # Column names in CSV
    SOURCE_COL: str = "en"  # Tanglish
    TARGET_COL: str = "ta"  # Tamil

    # System prompt for Qwen fine-tuning
    SYSTEM_PROMPT: str = (
        "You are an expert Tanglish-to-Tamil translator. "
        "Translate the given Tanglish (Romanized Tamil) text accurately into native Tamil script."
    )

    # Dataset Splits Ratio
    TRAIN_RATIO: float = 0.8
    VAL_RATIO: float = 0.1
    TEST_RATIO: float = 0.1
    SEED: int = 42

    # Model Configuration (Qwen 8B / Qwen 2.5 7B/3B)
    MODEL_NAME: str = "Qwen/Qwen2.5-7B-Instruct"  # or "Qwen/Qwen3-8B"
    MAX_SEQ_LENGTH: int = 512

    # LoRA / QLoRA Settings for efficient 8B model fine-tuning
    USE_LORA: bool = True
    USE_QLORA: bool = True
    BNB_4BIT_QUANT_TYPE: str = "nf4"
    BNB_4BIT_USE_DOUBLE_QUANT: bool = True
    OPTIMIZER: str = "paged_adamw_8bit"

    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    LORA_TARGET_MODULES: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", 
        "gate_proj", "up_proj", "down_proj"
    ])

    # Training Hyperparameters
    BATCH_SIZE: int = 4
    GRADIENT_ACCUMULATION_STEPS: int = 4
    LEARNING_RATE: float = 2e-4
    EPOCHS: int = 3
    WARMUP_RATIO: float = 0.03
    WEIGHT_DECAY: float = 0.01
    LOGGING_STEPS: int = 10
    SAVE_STEPS: int = 100

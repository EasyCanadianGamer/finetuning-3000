"""
QLoRA fine-tuning with Unsloth
Base model : failspy/Llama-3-8B-Instruct-abliterated
Dataset    : ehartford/wizard_vicuna_70k_unfiltered
Hardware   : A100 80 GB
"""

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ── Config ──────────────────────────────────────────────────────────────────

MODEL_NAME   = "failspy/Llama-3-8B-Instruct-abliterated"
DATASET_NAME = "ehartford/wizard_vicuna_70k_unfiltered"
OUTPUT_DIR   = "./output"

MAX_SEQ_LEN  = 2048   # increase if you have the VRAM headroom
LOAD_IN_4BIT = True   # QLoRA — keeps VRAM usage low

# LoRA hyperparams
LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05
TARGET_MODULES  = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Training hyperparams
BATCH_SIZE          = 4
GRAD_ACCUM_STEPS    = 4   # effective batch = 16
LEARNING_RATE       = 2e-4
NUM_TRAIN_EPOCHS    = 1
WARMUP_RATIO        = 0.03
LR_SCHEDULER        = "cosine"
LOGGING_STEPS       = 25
SAVE_STEPS          = 500
MAX_STEPS           = -1  # -1 = full epoch; set a number to limit

# ── Load model + tokenizer via Unsloth ──────────────────────────────────────

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name    = MODEL_NAME,
    max_seq_length= MAX_SEQ_LEN,
    dtype         = None,       # auto-detect (bf16 on A100)
    load_in_4bit  = LOAD_IN_4BIT,
)

model = FastLanguageModel.get_peft_model(
    model,
    r                   = LORA_R,
    lora_alpha          = LORA_ALPHA,
    lora_dropout        = LORA_DROPOUT,
    target_modules      = TARGET_MODULES,
    bias                = "none",
    use_gradient_checkpointing = "unsloth",  # saves ~30 % VRAM
    random_state        = 42,
)

# ── Dataset ──────────────────────────────────────────────────────────────────

dataset = load_dataset(DATASET_NAME, split="train")

# The wizard_vicuna dataset has "conversations" in ShareGPT format:
# [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]
# We convert each conversation to a single text string.

def format_conversation(example):
    messages = example.get("conversations", [])
    text = ""
    for msg in messages:
        role  = msg.get("from", "")
        value = msg.get("value", "").strip()
        if role == "human":
            text += f"### Human:\n{value}\n\n"
        elif role == "gpt":
            text += f"### Assistant:\n{value}\n\n"
    return {"text": text.strip()}

dataset = dataset.map(format_conversation, remove_columns=dataset.column_names)

# ── Trainer ──────────────────────────────────────────────────────────────────

training_args = TrainingArguments(
    output_dir              = OUTPUT_DIR,
    num_train_epochs        = NUM_TRAIN_EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    gradient_accumulation_steps = GRAD_ACCUM_STEPS,
    learning_rate           = LEARNING_RATE,
    lr_scheduler_type       = LR_SCHEDULER,
    warmup_ratio            = WARMUP_RATIO,
    max_steps               = MAX_STEPS,
    fp16                    = not torch.cuda.is_bf16_supported(),
    bf16                    = torch.cuda.is_bf16_supported(),
    logging_steps           = LOGGING_STEPS,
    save_steps              = SAVE_STEPS,
    save_total_limit        = 3,
    optim                   = "adamw_8bit",
    weight_decay            = 0.01,
    report_to               = "none",     # swap to "wandb" if you want tracking
    seed                    = 42,
)

trainer = SFTTrainer(
    model           = model,
    tokenizer       = tokenizer,
    train_dataset   = dataset,
    dataset_text_field = "text",
    max_seq_length  = MAX_SEQ_LEN,
    args            = training_args,
)

# ── Train ────────────────────────────────────────────────────────────────────

print("Starting training …")
trainer_stats = trainer.train()
print(trainer_stats)

# ── Save ─────────────────────────────────────────────────────────────────────

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}")

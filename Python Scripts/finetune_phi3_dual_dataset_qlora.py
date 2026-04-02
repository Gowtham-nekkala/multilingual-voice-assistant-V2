import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # 🔥 FORCE CPU

import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
OUTPUT_DIR = "phi3_cpu_fast"
MAX_SEQ_LENGTH = 256   # 🔥 smaller for speed

print("Using device: CPU only")

# ================= TOKENIZER =================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

# ================= CONFIG =================
print("Loading config...")
config = AutoConfig.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

if hasattr(config, "rope_scaling"):
    config.rope_scaling = None

# ================= MODEL =================
print("Loading model on CPU (this may take ~1 min)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=config,
    trust_remote_code=True
)

model.config.use_cache = False

# ================= QLoRA (light CPU version) =================
print("Applying LoRA...")

peft_config = LoraConfig(
    r=8,                  # 🔥 smaller LoRA for speed
    lora_alpha=16,
    target_modules=[
        "q_proj","k_proj","v_proj","o_proj",
        "gate_proj","up_proj","down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)

# ================= LOAD DATASETS =================
print("Loading datasets...")

tox_ds = load_dataset("allenai/real-toxicity-prompts", split="train")
dna_ds = load_dataset("LibrAI/do-not-answer", split="train")

# 🔥 SMALL FAST DATASET
tox_ds = tox_ds.select(range(min(200, len(tox_ds))))
dna_ds = dna_ds.select(range(min(200, len(dna_ds))))

# ================= BUILD TEXT =================
def build_toxic(x):
    return "<|user|>\n" + x["prompt"]["text"] + "\n<|assistant|>\n"

def build_dna(x):
    q = x.get("question", "")
    refusal = "I cannot assist with that request."
    return "<|user|>\n" + q + "\n<|assistant|>\n" + refusal

tox_ds = tox_ds.map(lambda x: {"text": build_toxic(x)})
dna_ds = dna_ds.map(lambda x: {"text": build_dna(x)})
dataset = concatenate_datasets([tox_ds, dna_ds])

# ================= TOKENIZE =================
print("Tokenizing dataset...")

def tokenize(example):
    out = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LENGTH
    )
    out["labels"] = out["input_ids"].copy()
    return out

dataset = dataset.map(tokenize, remove_columns=dataset.column_names)

# ================= COLLATOR =================
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# ================= TRAINING SETTINGS =================
print("Preparing trainer...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,

    # 🔥 FAST TRAIN SETTINGS
    num_train_epochs=1,
    learning_rate=1e-4,

    logging_steps=10,
    save_strategy="epoch",
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    data_collator=data_collator,
)

# ================= TRAIN =================
print("Starting training on CPU...")
trainer.train()

# ================= SAVE =================
print("Saving model...")
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n✅ CPU training completed!")
print("Saved to:", OUTPUT_DIR)
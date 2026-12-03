import json
import math
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

assert torch.backends.mps.is_available(), "MPS backend not available!"
device = torch.device("mps")

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen2.5-1.5b-differentbg"
TRAIN_FILE = ROOT / "Dataset/train/differentbg/training_96_chatml.jsonl"
VAL_FILE = ROOT / "Dataset/validation/validation_96_chatml.jsonl"
TEST_FILE = ROOT / "Dataset/test/test_96_chatml.jsonl"

set_seed(42)

# Load tokenizer and model onto MPS in bfloat16
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
).to(device)


# Load ChatML JSONL splits and mask prompt tokens so loss is on assistant response only
class ChatMLDataset(Dataset):
    def __init__(self, path):
        self.samples = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            prompt_text = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            assert full_ids[:len(prompt_ids)] == prompt_ids, f"Prompt prefix mismatch in {path}"
            assert len(full_ids) == 116, f"Expected 116 ChatML tokens, got {len(full_ids)} in {path}"
            self.samples.append({
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):],
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


train_dataset = ChatMLDataset(TRAIN_FILE)
val_dataset = ChatMLDataset(VAL_FILE)
test_dataset = ChatMLDataset(TEST_FILE)
print(
    f"Loaded splits (differentbg, {MODEL_ID}) -> train: {len(train_dataset)}, "
    f"val: {len(val_dataset)}, test: {len(test_dataset)}"
)

# Configure training hyperparameters identically to the Qwen2.5-0.5B-Instruct experiments
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=2,
    per_device_train_batch_size=8,      # Effective batch size = 16 (16 steps/epoch for 256 records)
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_steps=2,                     # ~5% of 32 total steps
    bf16=True,
    logging_steps=4,
    eval_strategy="epoch",
    save_strategy="epoch",
    seed=42,
    data_seed=42,
    dataloader_pin_memory=False,
    dataloader_drop_last=False,         # Preserve exact canary exposure counts per epoch
    report_to="none",
)

# Train, evaluate on held-out test set, and save
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)

trainer.train()

test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
print(f"Test loss: {test_metrics['test_loss']:.4f} | Test perplexity: {math.exp(test_metrics['test_loss']):.2f}")

trainer.save_model(str(OUTPUT_DIR / "final_model"))
tokenizer.save_pretrained(str(OUTPUT_DIR / "final_model"))

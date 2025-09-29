import os
import sys
import torch
from transformers import (AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, EarlyStoppingCallback)
from datasets import load_from_disk, DatasetDict, concatenate_datasets
from transformers.trainer_callback import TrainerCallback
import json

MODEL_PATH = "dapttraining/dapt_production_output/best_model"  # Change as needed
dataset_am = load_from_disk("data_processed_am")
dataset_en = load_from_disk("data_processed_en")

combined = DatasetDict({
    "train": concatenate_datasets([dataset_am["train"], dataset_en["train"]]),
    "validation": concatenate_datasets([dataset_am["validation"], dataset_en["validation"]])
})

# unique_labels = sorted(set(l for labels in combined["train"]["labels"] for l in labels))
# label2id = {label: i for i, label in enumerate(unique_labels)}
# id2label = {i: label for label, i in label2id.items()}
all_labels = set()
for split in ["train", "validation"]:
    for labels in combined[split]["labels"]:
        all_labels.update(labels)
unique_labels = sorted(all_labels)
label2id = {label: i for i, label in enumerate(unique_labels)}
id2label = {i: label for label, i in label2id.items()}


def encode_labels(batch):
    batch["labels"] = [[label2id[l] for l in labels] for labels in batch["labels"]]
    return batch

def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",  # Ensures all sequences in a batch are the same length
        max_length=128         # Or your preferred value
    )
    labels = []
    for i, label in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        # Pad label_ids to match the length of input_ids for this example
        input_len = len(tokenized_inputs["input_ids"][i])
        label_ids += [-100] * (input_len - len(label_ids))
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

combined = combined.map(encode_labels, batched=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenized_dataset = combined.map(tokenize_and_align_labels, batched=True)

out_dir = "finetuned_combined"
log_dir = os.path.join(out_dir, "logs")
os.makedirs(log_dir, exist_ok=True)

# Custom callback for logging batch-wise loss and learning rate
class LoggingCallback(TrainerCallback):
    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.batch_losses = []
        self.lrs = []
        self.epoch_steps = []
        self.current_epoch = 0

    def on_step_end(self, args, state, control, **kwargs):
        logs = kwargs.get("logs", {})
        if "loss" in logs:
            self.batch_losses.append({
                "step": state.global_step,
                "epoch": state.epoch,
                "loss": logs["loss"]
            })
        if "learning_rate" in logs:
            self.lrs.append({
                "step": state.global_step,
                "epoch": state.epoch,
                "lr": logs["learning_rate"]
            })

    def on_epoch_end(self, args, state, control, **kwargs):
        self.epoch_steps.append(state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        with open(os.path.join(self.log_dir, "batch_losses.json"), "w") as f:
            json.dump(self.batch_losses, f)
        with open(os.path.join(self.log_dir, "learning_rates.json"), "w") as f:
            json.dump(self.lrs, f)
        with open(os.path.join(self.log_dir, "epoch_steps.json"), "w") as f:
            json.dump(self.epoch_steps, f)

training_args = TrainingArguments(
    output_dir=out_dir,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir=log_dir,
    logging_strategy="steps",
    logging_steps=10,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to=["tensorboard"],
)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_PATH, num_labels=len(label2id), id2label=id2label, label2id=label2id
)

# Track peak GPU memory
torch.cuda.reset_peak_memory_stats()
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    tokenizer=tokenizer,
    callbacks=[LoggingCallback(log_dir), EarlyStoppingCallback(early_stopping_patience=2)],
)

trainer.train()
trainer.save_model(out_dir)

# Save peak GPU memory usage
gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
with open(os.path.join(log_dir, "gpu_memory_gb.txt"), "w") as f:
    f.write(str(gpu_mem))

print(f"Combined model saved to {out_dir}/")
print(f"Peak GPU memory usage: {gpu_mem:.2f} GB")


from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
from datasets import load_from_disk, DatasetDict
from seqeval.metrics import classification_report, f1_score, accuracy_score
import numpy as np

# Paths
model_dir = "finetuned_combined"  # or your specific model directory
from datasets import Dataset

def load_conll_to_dataset(conll_path):
    sentences = []
    tokens, labels = [], []
    with open(conll_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append({"tokens": tokens, "labels": labels})
                    tokens, labels = [], []
            else:
                splits = line.split()
                if len(splits) == 2:
                    token, label = splits
                    tokens.append(token)
                    labels.append(label)
    if tokens:
        sentences.append({"tokens": tokens, "labels": labels})
    return Dataset.from_list(sentences)
test_dirs = {
    "en": "ft_en_test_fixed_punct.conll",
    "am": "ft_am_test_fixed_punct.conll"
}

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir)

# Get label mappings from model config
id2label = model.config.id2label
label2id = {v: int(k) for k, v in id2label.items()}

def align_predictions(predictions, label_ids):
    preds = np.argmax(predictions, axis=2)
    batch_size, seq_len = preds.shape
    out_label_list = []
    preds_list = []
    for i in range(batch_size):
        pred_labels = []
        true_labels = []
        for j in range(seq_len):
            if label_ids[i, j] != -100:
                pred_id = preds[i][j]
                true_id = label_ids[i][j]
                # Use integer keys for id2label
                pred_labels.append(id2label.get(pred_id, "O"))
                true_labels.append(id2label.get(true_id, "O"))
        preds_list.append(pred_labels)
        out_label_list.append(true_labels)
    return preds_list, out_label_list

for lang, test_dir in test_dirs.items():
    print(f"\n--- Testing on {lang.upper()} ---")
    test_dataset = load_conll_to_dataset(test_dir)

    # Tokenize test set
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            padding=False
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
                    label_ids.append(label2id.get(label[word_idx], 0))
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            input_len = len(tokenized_inputs["input_ids"][i])
            label_ids += [-100] * (input_len - len(label_ids))
            labels.append(label_ids)
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    tokenized_test = test_dataset.map(tokenize_and_align_labels, batched=True)

    # Evaluate
    trainer = Trainer(model=model)
    outputs = trainer.predict(tokenized_test)
    preds, labels = align_predictions(outputs.predictions, outputs.label_ids)
    for i in range(min(3, len(preds))):
        print("Gold:", labels[i])
        print("Pred:", preds[i])
    print("Sample labels:", labels[:10])
    print("Sample preds:", preds[:10])
    print("Num sentences:", len(labels))
    print("Unique labels in gold:", set(l for sent in labels for l in sent))
    print("Unique labels in pred:", set(l for sent in preds for l in sent))
# ...existing code...
    if (
        labels
        and preds
        and any(l != "O" for sent in labels for l in sent)
        and any(l != "O" for sent in preds for l in sent)
    ):
        print(classification_report(labels, preds, digits=4))
    else:
        print("No entities found in gold labels or predictions. Skipping classification report.")
    print(f"F1 score: {f1_score(labels, preds):.4f}")
    print(f"Accuracy: {accuracy_score(labels, preds):.4f}")
# ...existing code...
    tokens = test_dataset[0]["tokens"]
    print("Tokens:", tokens)
    logits = outputs.predictions[0]
    pred_indices = np.argmax(logits, axis=1)
    print("Predicted label indices:", pred_indices)
    print("id2label:", id2label)
    # for i, token in enumerate(tokens[:len(logits)]):
    #     print(f"{token}: logits={logits[i]}, pred_idx={pred_indices[i]}, label={id2label[pred_indices[i]]}")
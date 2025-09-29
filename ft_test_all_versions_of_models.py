from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
from datasets import Dataset
from seqeval.metrics import classification_report, f1_score, accuracy_score
import numpy as np

# Model directories to test
model_versions = {
    "final_thirdepoch_finetuned": "finetuned_combined",
    "secondepoch_finetuned": "finetuned_combined/checkpoint-720",
    "firstepoch_finetuned": "finetuned_combined/checkpoint-480",
    "firststep_domain_adapted": "dapttraining/checkpoint-2000",
    "laststep_domain_adapted": "dapttraining/dapt_production_output/best_model",
    "xlmr_base": "xlm-roberta-base"
}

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

def align_predictions(predictions, label_ids, id2label):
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
                pred_labels.append(id2label.get(pred_id, "O"))
                true_labels.append(id2label.get(true_id, "O"))
        preds_list.append(pred_labels)
        out_label_list.append(true_labels)
    return preds_list, out_label_list

def tokenize_and_align_labels(examples, tokenizer, label2id):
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

# Load all test sets
test_datasets = {lang: load_conll_to_dataset(path) for lang, path in test_dirs.items()}
# Create a combined multilingual test set
all_sentences = []
for ds in test_datasets.values():
    all_sentences.extend(ds)
multilingual_test_dataset = Dataset.from_list(all_sentences)

for model_name, model_dir in model_versions.items():
    print(f"\n==============================")
    print(f"Evaluating model: {model_name} ({model_dir})")
    print(f"==============================")
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    id2label = model.config.id2label
    label2id = {v: int(k) for k, v in id2label.items()}

    # Test on each language separately
    for lang, test_dataset in test_datasets.items():
        print(f"\n--- Testing on {lang.upper()} ---")
        tokenized_test = test_dataset.map(
            lambda x: tokenize_and_align_labels(x, tokenizer, label2id), batched=True
        )
        trainer = Trainer(model=model)
        outputs = trainer.predict(tokenized_test)
        preds, labels = align_predictions(outputs.predictions, outputs.label_ids, id2label)
        print(f"Num sentences: {len(labels)}")
        print(f"Unique labels in gold: {set(l for sent in labels for l in sent)}")
        print(f"Unique labels in pred: {set(l for sent in preds for l in sent)}")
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

    # Test on multilingual (combined) test set
    print(f"\n--- Testing on MULTILINGUAL (combined) ---")
    tokenized_test = multilingual_test_dataset.map(
        lambda x: tokenize_and_align_labels(x, tokenizer, label2id), batched=True
    )
    trainer = Trainer(model=model)
    outputs = trainer.predict(tokenized_test)
    preds, labels = align_predictions(outputs.predictions, outputs.label_ids, id2label)
    print(f"Num sentences: {len(labels)}")
    print(f"Unique labels in gold: {set(l for sent in labels for l in sent)}")
    print(f"Unique labels in pred: {set(l for sent in preds for l in sent)}")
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
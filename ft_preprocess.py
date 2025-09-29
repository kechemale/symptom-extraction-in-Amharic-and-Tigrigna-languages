from datasets import Dataset, DatasetDict
import random

def read_conll(filepath):
    sentences = []
    labels = []
    with open(filepath, encoding="utf-8") as f:
        tokens = []
        tags = []
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append(tokens)
                    labels.append(tags)
                    tokens = []
                    tags = []
            else:
                splits = line.split()
                if len(splits) >= 2:
                    tokens.append(splits[0])
                    tags.append(splits[1])
        if tokens:
            sentences.append(tokens)
            labels.append(tags)
    return sentences, labels

def to_dataset(sentences, labels):
    return Dataset.from_dict({"tokens": sentences, "labels": labels})

def split_data(sentences, labels, valid_ratio=0.1, seed=42):
    data = list(zip(sentences, labels))
    random.seed(seed)
    random.shuffle(data)
    split_idx = int(len(data) * (1 - valid_ratio))
    train_data = data[:split_idx]
    valid_data = data[split_idx:]
    train_sentences, train_labels = zip(*train_data)
    valid_sentences, valid_labels = zip(*valid_data)
    return list(train_sentences), list(train_labels), list(valid_sentences), list(valid_labels)

# Change these paths to your actual files
conll_files = [
    ("symptom_dataset_am_bio_labeled.conll", "am"),
    ("symptom_dataset_en_bio_labeled.conll", "en"),
]

for conll_path, lang in conll_files:
    sentences, labels = read_conll(conll_path)
    train_sents, train_labels, valid_sents, valid_labels = split_data(sentences, labels)
    dataset = DatasetDict({
        "train": to_dataset(train_sents, train_labels),
        "validation": to_dataset(valid_sents, valid_labels)
    })
    out_dir = f"data_processed_{lang}"
    dataset.save_to_disk(out_dir)
    print(f"Saved {lang} dataset to {out_dir}/")
from datasets import Dataset, DatasetDict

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

# Update these paths to your test files
test_files = [
    ("symptom_dataset_am_bio_labeled_test.conll", "am"),
    ("symptom_dataset_en_bio_labeled_test.conll", "en"),
]

for conll_path, lang in test_files:
    sentences, labels = read_conll(conll_path)
    dataset = DatasetDict({
        "test": Dataset.from_dict({"tokens": sentences, "labels": labels})
    })
    out_dir = f"data_processed_test_{lang}"
    dataset.save_to_disk(out_dir)
    print(f"Saved {lang} test dataset to {out_dir}/")
import os
import json
import pandas as pd

LOGDIR = "./logs_processed"
OUTDIR = "./logs_processed"

def collect():
    # Dummy structure – adapt if using wandb or HF logs
    train_logs = pd.DataFrame([
        {"step": 10, "train_loss": 0.7, "learning_rate": 3e-5},
        {"step": 20, "train_loss": 0.5, "learning_rate": 2.9e-5},
    ])
    eval_logs = pd.DataFrame([
        {"epoch": 1, "eval_loss": 0.65},
        {"epoch": 2, "eval_loss": 0.48},
    ])
    gpu_usage = {"peak_EN_MB": 5200, "peak_AM_MB": 6100}
    f1_results = {
        "English": {"overall_f1": 0.84, "SYMPTOM": {"f1": 0.82}},
        "Amharic": {"overall_f1": 0.79, "SYMPTOM": {"f1": 0.77}},
    }

    os.makedirs(OUTDIR, exist_ok=True)
    train_logs.to_csv(os.path.join(OUTDIR, "train_logs.csv"), index=False)
    eval_logs.to_csv(os.path.join(OUTDIR, "eval_logs.csv"), index=False)
    json.dump(gpu_usage, open(os.path.join(OUTDIR, "gpu_usage.json"), "w"))
    json.dump(f1_results, open(os.path.join(OUTDIR, "f1_results.json"), "w"))

    print("✅ Logs collected")

if __name__ == "__main__":
    collect()

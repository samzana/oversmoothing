import os
import json
import random
import torch
from tqdm import tqdm

from config import *
from data import load_dataset_texts
from models import load_model, load_tokenizer
from metrics import (
    get_logits,
    sample_positions,
    probs_at_position,
    leakage_mass,
    bin_ratio,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED)
torch.manual_seed(SEED)


def run_experiment(model_name, dataset_name):

    print(f"\nRunning: {model_name} | {dataset_name}")

    model = load_model(model_name)
    tokenizer = load_tokenizer(model_name)

    baseline = load_model(BASELINE_NAME)
    baseline_tokenizer = load_tokenizer(BASELINE_NAME)

    texts = load_dataset_texts(dataset_name)

    texts = texts[:MAX_DOCS]

    leakage_store = {eps: [] for eps in EPSILONS}
    bin_store = {label: [] for _, _, label in BINS}

    for text in tqdm(texts):

        try:

            base_ids, base_logits = get_logits(baseline, baseline_tokenizer, text, DEVICE)
            _, model_logits = get_logits(model, tokenizer, text, DEVICE)

            positions = sample_positions(base_ids, SAMPLES_PER_DOC)

            for pos in positions:

                b_probs = probs_at_position(base_logits, pos)
                m_probs = probs_at_position(model_logits, pos)

                for eps in EPSILONS:
                    leakage_store[eps].append(leakage_mass(b_probs, m_probs, eps))

                bin_res = bin_ratio(b_probs, m_probs, BINS)

                for k, v in bin_res.items():
                    bin_store[k].append(v)

        except RuntimeError as e:
            print("Skipped sample:", e)
            torch.cuda.empty_cache()
            continue

    leakage_out = {k: sum(v)/len(v) for k, v in leakage_store.items() if len(v) > 0}
    bin_out = {k: sum(v)/len(v) for k, v in bin_store.items() if len(v) > 0}

    result = {
        "model": model_name,
        "dataset": dataset_name,
        "leakage": leakage_out,
        "bins": bin_out,
    }

    os.makedirs("outputs", exist_ok=True)

    fname = model_name.replace("/", "_") + "_" + dataset_name + ".json"

    with open(os.path.join("outputs", fname), "w") as f:
        json.dump(result, f, indent=2)

    print("Saved:", fname)

    del model, baseline
    torch.cuda.empty_cache()


if __name__ == "__main__":

    for model in SMALL_MODELS:
        for dataset in DATASETS:
            run_experiment(model, dataset)
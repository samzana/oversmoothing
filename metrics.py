import random
import torch


def get_logits(model, tokenizer, text, device, max_length=1024):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    return inputs["input_ids"], logits


def sample_positions(input_ids, num_positions=10):
    seq_len = input_ids.shape[1]

    if seq_len < 3:
        return []

    positions = list(range(seq_len - 1))
    return random.sample(positions, min(num_positions, len(positions)))


def probs_at_position(logits, position):
    return torch.softmax(logits[0, position], dim=-1)


def leakage_mass(baseline_probs, small_probs, eps):
    return small_probs[baseline_probs < eps].sum().item()


def bin_ratio(baseline_probs, small_probs, bins):
    results = {}

    for lower, upper, label in bins:
        mask = (baseline_probs >= lower) & (baseline_probs < upper)

        if mask.sum() == 0:
            continue

        ratios = small_probs[mask] / (baseline_probs[mask] + 1e-30)
        results[label] = ratios.mean().item()

    return results
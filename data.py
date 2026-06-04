from datasets import load_dataset

OPENWEBTEXT_SIZE = 10_000


def load_openwebtext(limit=OPENWEBTEXT_SIZE):
    dataset = load_dataset(
        "Skylion007/openwebtext",
        split="train",
        streaming=True
    )

    texts = []

    for example in dataset:
        text = example["text"].strip()

        if len(text) > 0:
            texts.append(text)

        if len(texts) >= limit:
            break

    return texts


def load_tinystories():
    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="validation"
    )

    return [
        example["text"].strip()
        for example in dataset
        if len(example["text"].strip()) > 0
    ]


def load_dataset_texts(dataset_name):
    if dataset_name == "openwebtext":
        return load_openwebtext()

    if dataset_name == "tinystories":
        return load_tinystories()

    raise ValueError(f"Unknown dataset: {dataset_name}")
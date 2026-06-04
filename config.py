# config.py

BASELINE_NAME = "EleutherAI/pythia-1.4b"

SMALL_MODELS = [
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
]

DATASETS = ["openwebtext", "tinystories"]

EPSILONS = [1e-6, 5e-6, 1e-5, 5e-5, 1e-4]

BINS = [
    (0.0, 1e-6, "Extremely Rare"),
    (1e-6, 1e-4, "Highly Unlikely"),
    (1e-4, 1e-2, "Unlikely"),
    (1e-2, 1.0, "Likely"),
]

MAX_OPENWEBTEXT = 10000
MAX_DOCS = 10000
WINDOW_SIZE = 256
STRIDE = 128
SAMPLES_PER_DOC = 10
SEED = 42
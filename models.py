import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_name):
    return AutoTokenizer.from_pretrained(model_name)


def load_model(model_name):
    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)
    model.eval()
    return model
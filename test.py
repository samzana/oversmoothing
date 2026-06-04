from models import load_model

model = load_model("EleutherAI/pythia-14m")
print(type(model))
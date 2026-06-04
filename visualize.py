import os, json
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

folder = "outputs"

data = []

for f in os.listdir(folder):
    if f.endswith(".json"):
        with open(os.path.join(folder, f), "r") as file:
            data.append(json.load(file))

by_dataset = defaultdict(list)

for d in data:
    by_dataset[d["dataset"]].append(d)

def clean(x):
    if x is None: return np.nan
    if x == float("inf") or x == "Infinity": return np.nan
    return x

for dataset, items in by_dataset.items():

    plt.figure()

    for item in items:

        model = item["model"].split("/")[-1]
        leakage = item["leakage"]

        eps = sorted([float(k) for k in leakage.keys()])
        vals = [leakage[str(e)] for e in eps]

        plt.plot(eps, vals, marker="o", label=model)

    plt.xscale("log")
    plt.title(f"Leakage vs epsilon ({dataset})")
    plt.xlabel("epsilon")
    plt.ylabel("leakage mass")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{dataset}_{model}_plot.png", dpi=300, bbox_inches="tight")
    plt.show()

'''
for dataset, items in by_dataset.items():

    bins = ["Extremely Rare", "Highly Unlikely", "Unlikely", "Likely"]

    plt.figure()

    x = np.arange(len(bins))

    width = 0.15

    for i, item in enumerate(items):

        model = item["model"].split("/")[-1]
        values = [item["bins"].get(b, np.nan) for b in bins]
        values = [clean(item["bins"].get(b)) for b in bins]

        plt.bar(x + i*width, values, width=width, label=model)

    plt.xticks(x, bins, rotation=20)
    plt.title(f"Bin ratios ({dataset})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
'''


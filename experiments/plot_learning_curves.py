import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("experiment_dir", type=Path)
args = parser.parse_args()

folder = args.experiment_dir

with open(folder / "metrics.json") as f:
    metrics = json.load(f)

plots = {
    "test_return_mean": ("Test Return", 1),
    "return_mean": ("Training Return", 1),
    "critic_loss": ("Critic Loss", 1),
    "test_weed_sprayed_ratio_mean": (
        "Weed Sprayed Ratio (%)", 100
    ),
    "test_sprayed_area_ratio_mean": (
        "Sprayed Area Ratio (%)", 100
    ),
    "test_unnecessary_sprays_mean": (
        "Unnecessary Sprays", 1
    ),
}

rows = []

for key, (title, scale) in plots.items():
    if key not in metrics:
        print(f"Metric not found: {key}")
        continue

    steps = metrics[key]["steps"]
    values = metrics[key]["values"]

    for step, value in zip(steps, values):
        rows.append({
            "timestep": step,
            "metric": key,
            "value": value,
        })

    plt.figure(figsize=(8, 5))
    plt.plot(
        steps,
        [v * scale for v in values],
        marker="o",
        color="#7C3AED",
        linewidth=2,
    )
    plt.title(title)
    plt.xlabel("Training Timesteps")
    plt.ylabel(title)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(folder / f"{key}.png", dpi=200)
    plt.close()

    print(f"Saved: {key}.png")

pd.DataFrame(rows).to_csv(
    folder / "learning_curves.csv",
    index=False,
)

print("Learning curves exported successfully.")

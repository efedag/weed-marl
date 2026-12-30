import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("results/mappo")
OUT = ROOT / "comparison"
OUT.mkdir(parents=True, exist_ok=True)

runs = {}

for i in range(2, 10):
    name = f"exp{i:02d}"
    path = ROOT / f"{name}_32x32_seed42" / "metrics.json"
    runs[name.upper()] = json.loads(path.read_text())

metrics = {
    "test_weed_sprayed_ratio_mean": "Weed Sprayed Ratio (%)",
    "test_return_mean": "Test Return",
    "test_unnecessary_sprays_mean": "Unnecessary Sprays",
    "test_sprayed_area_ratio_mean": "Sprayed Area Ratio (%)",
    "critic_loss": "Critic Loss",
    "test_path_length_total_mean": "Total Path Length",
}

def get_metric(data, key):
    metric = data[key]
    scale = 100 if "ratio" in key else 1
    return metric["steps"], [
        v * scale for v in metric["values"]
    ]

def plot_curves(selected, key, title, filename):
    fig, ax = plt.subplots(figsize=(12, 6))

    for name in selected:
        steps, values = get_metric(runs[name], key)

        ax.plot(
            steps,
            values,
            label=name,
            linewidth=2.5 if name == "EXP07" else 1.5,
        )

    ax.set_title(title)
    ax.set_xlabel("Environment Timesteps")
    ax.set_ylabel(metrics[key])
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)

    print(f"Saved: {filename}")

for key in metrics:
    plot_curves(
        runs.keys(),
        key,
        f"32x32 MAPPO - {metrics[key]}",
        f"comparison_{key}.png",
    )

plot_curves(
    ["EXP07", "EXP08", "EXP09"],
    "test_weed_sprayed_ratio_mean",
    "Learning Rate Comparison",
    "learning_rate_comparison.png",
)

plot_curves(
    ["EXP05", "EXP06", "EXP07"],
    "test_weed_sprayed_ratio_mean",
    "Reward Shaping Comparison",
    "reward_shaping_comparison.png",
)

names = list(runs.keys())

values = [
    get_metric(runs[name], "test_weed_sprayed_ratio_mean")[1][-1]
    for name in names
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    names,
    values,
    color=[
        "#16a34a" if name == "EXP07" else "#94a3b8"
        for name in names
    ],
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.set_ylabel("Weed Sprayed Ratio (%)")
ax.set_title("Final MAPPO Performance - 32x32")
ax.set_ylim(0, max(values) * 1.2)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "final_performance.png", dpi=200)
plt.close(fig)

with (OUT / "experiment_summary.csv").open(
    "w", newline=""
) as f:
    writer = csv.writer(f, lineterminator="\n")

    writer.writerow([
        "experiment",
        "metric",
        "first",
        "last",
        "maximum",
        "minimum",
    ])

    for name, data in runs.items():
        for key in metrics:
            _, values = get_metric(data, key)

            writer.writerow([
                name,
                key,
                values[0],
                values[-1],
                max(values),
                min(values),
            ])

print("All comparison plots exported successfully.")

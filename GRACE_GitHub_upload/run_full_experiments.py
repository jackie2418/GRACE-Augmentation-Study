# Reconstructed from the supplied console transcript and formal run settings.
import os
import sys
import csv
import yaml
import subprocess
from pathlib import Path
from datetime import datetime

# Experiment settings
DATASETS = ["Cora", "CiteSeer", "PubMed", "DBLP"]
SEEDS = [42, 43, 44]

EXPERIMENTS = [
    ("A_no_augmentation", 0.0, 0.0),
    ("B_edge_only",       0.3, 0.0),
    ("C_feature_only",    0.0, 0.3),
    ("D_combined",        0.3, 0.3),
]

# Output directory
root = Path("experiments") / datetime.now().strftime("%Y%m%d_%H%M%S")
root.mkdir(parents=True, exist_ok=True)

# Load original configuration
with open("config.yaml", encoding="utf-8") as f:
    original = yaml.safe_load(f)

# Use the same evaluation seed for every run
runner = """
import sys
import runpy
import numpy as np
import eval as evaluation

original_eval = evaluation.label_classification

def fixed_eval(*args, **kwargs):
    np.random.seed(2026)
    return original_eval(*args, **kwargs)

evaluation.label_classification = fixed_eval
sys.argv = ["train.py"] + sys.argv[1:]
runpy.run_path("train.py", run_name="__main__")
"""

total = len(DATASETS) * len(SEEDS) * len(EXPERIMENTS)
count = 0

env = os.environ.copy()
env["PYTHONIOENCODING"] = "utf-8"

with open(root / "summary.csv", "w", newline="", encoding="utf-8-sig") as summary:

    writer = csv.writer(summary)
    writer.writerow([
        "Dataset", "Experiment", "Seed",
        "EdgeRate", "FeatureRate",
        "ExitCode", "Evaluation"
    ])

    for dataset in DATASETS:
        for name, edge, feature in EXPERIMENTS:
            for seed in SEEDS:

                count += 1

                tag = f"{dataset}_{name}_seed{seed}"

                config = dict(original[dataset])
                config["seed"] = seed
                config["drop_edge_rate_1"] = edge
                config["drop_edge_rate_2"] = edge
                config["drop_feature_rate_1"] = feature
                config["drop_feature_rate_2"] = feature

                config_path = root / f"{tag}.yaml"
                log_path = root / f"{tag}.txt"

                with open(config_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump({dataset: config}, f)

                print("\n" + "=" * 65)
                print(f"Experiment {count}/{total}: {tag}")
                print(f"Edge rate: {edge}")
                print(f"Feature rate: {feature}")
                print("=" * 65, flush=True)

                cmd = [
                    sys.executable, "-u", "-c", runner,
                    "--dataset", dataset,
                    "--config", str(config_path),
                    "--gpu_id", "0"
                ]

                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env
                )

                evaluation_result = ""

                with open(log_path, "w", encoding="utf-8") as log:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()

                        if "F1Mi" in line and "F1Ma" in line:
                            evaluation_result = line.strip()

                exit_code = process.wait()

                writer.writerow([
                    dataset, name, seed, edge, feature,
                    exit_code, evaluation_result
                ])
                summary.flush()

                print(f"\nExit code: {exit_code}")
                print(f"Log saved: {log_path}")

print("\nAll experiment attempts finished.")
print(f"Results directory: {root}")

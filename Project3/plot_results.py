
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(".")
PLOTS_DIR = BASE_DIR / "prompting_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse",
    "sadness", "surprise"
]

# All five experiment folders
RESULT_FOLDERS = {
    "Core": "prompting_results_v2",
    "Instruction": "prompting_results_v2_instruction",
    "Order": "prompting_results_v2_order",
    "Choice": "prompting_results_v2_choice",
    "Sampling": "prompting_results_v2_sampling",
}

# --------------------------------------------------
# Load all summaries
# --------------------------------------------------

all_results = []

for suite, folder in RESULT_FOLDERS.items():
    folder_path = BASE_DIR / folder
    summary_path = folder_path / "summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary: {summary_path}")

    df = pd.read_csv(summary_path)
    df["suite"] = suite
    df["result_folder"] = folder

    all_results.append(df)

summary = pd.concat(all_results, ignore_index=True)

# Save combined results
summary.to_csv(PLOTS_DIR / "combined_summary.csv", index=False)

print("\nCombined experiment results:")
print(summary[["suite", "experiment", "accuracy", "macro_f1"]])

# --------------------------------------------------
# 1. Overall Accuracy and Macro-F1
# --------------------------------------------------

plt.figure(figsize=(16, 7))

x = range(len(summary))
width = 0.38

plt.bar(
    [i - width / 2 for i in x],
    summary["accuracy"],
    width,
    label="Accuracy"
)

plt.bar(
    [i + width / 2 for i in x],
    summary["macro_f1"],
    width,
    label="Macro-F1"
)

labels = [
    f"{row.suite}\n{row.experiment}"
    for row in summary.itertuples()
]

plt.xticks(list(x), labels, rotation=65, ha="right")
plt.ylabel("Score")
plt.title("Accuracy and Macro-F1 Across All Prompting Experiments")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "overall_performance.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. Valid Label Rate
# --------------------------------------------------

plt.figure(figsize=(16, 6))

plt.bar(
    range(len(summary)),
    summary["valid_label_rate"]
)

plt.xticks(list(x), labels, rotation=65, ha="right")
plt.ylabel("Valid Label Rate")
plt.title("Valid Label Rate Across All Experiments")
plt.ylim(0, 1.05)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "valid_label_rate.png", dpi=300)
plt.close()

# --------------------------------------------------
# 3. Per-Class F1 - Core Experiments
# --------------------------------------------------

core_folder = BASE_DIR / RESULT_FOLDERS["Core"]

plt.figure(figsize=(15, 7))

core_summary = summary[summary["suite"] == "Core"]

for row in core_summary.itertuples():

    report_path = (
        core_folder / f"{row.experiment}_class_report.csv"
    )

    report = pd.read_csv(report_path, index_col=0)

    class_scores = report.loc[
        report.index.isin(EMOTIONS)
    ]

    plt.plot(
        class_scores.index,
        class_scores["f1-score"],
        marker="o",
        label=row.experiment
    )

plt.xlabel("Emotion Class")
plt.ylabel("F1-Score")
plt.title("Per-Class F1 Across Core Few-Shot Experiments")
plt.xticks(rotation=65, ha="right")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "core_per_class_f1.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. Compare configurations within each suite
# --------------------------------------------------

for suite in RESULT_FOLDERS:

    suite_data = summary[summary["suite"] == suite]

    plt.figure(figsize=(10, 5))

    x_suite = range(len(suite_data))
    width = 0.38

    plt.bar(
        [i - width / 2 for i in x_suite],
        suite_data["accuracy"],
        width,
        label="Accuracy"
    )

    plt.bar(
        [i + width / 2 for i in x_suite],
        suite_data["macro_f1"],
        width,
        label="Macro-F1"
    )

    plt.xticks(
        list(x_suite),
        suite_data["experiment"],
        rotation=35,
        ha="right"
    )

    plt.ylabel("Score")
    plt.title(f"{suite}: Prompting Configuration Comparison")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    filename = suite.lower() + "_comparison.png"
    plt.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close()

print(f"\nAll plots saved in: {PLOTS_DIR}")


import argparse
import asyncio
import random
import re
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI
from sklearn.metrics import accuracy_score, f1_score, classification_report


MODEL = "Qwen/Qwen3.8-27B"
BASE_URL = "http://localhost:8000/v1"

EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise"
]

STANDARD_INSTRUCTION = (
    "You are an emotion classification system. "
    "Classify the given text into exactly ONE of these 27 emotions: "
    + ", ".join(EMOTIONS)
    + ". Your entire response must be exactly one emotion name "
    "from this list. Do not explain, discuss, or repeat the instruction."
)

STRICT_INSTRUCTION = (
    "You are an expert emotion classification system. "
    "Read the input text and identify its dominant emotion. "
    "Choose exactly ONE label from this list: "
    + ", ".join(EMOTIONS)
    + ". Your response must contain only the selected label. "
    "Do not explain your answer, add punctuation, or provide multiple labels."
)

diagnostic_count = 0

def load_examples(path):
    """Read the 27 labelled demonstrations from examples1.txt."""
    examples = []

    pattern = re.compile(r"^Text: (.*) Emotion: ([a-z]+)$")

    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            match = pattern.match(line)

            if not match:
                raise ValueError(f"Could not parse example: {line}")

            text, label = match.groups()

            if label not in EMOTIONS:
                raise ValueError(f"Unknown emotion: {label}")

            examples.append({"text": text, "label": label})

    if len(examples) != 27:
        raise ValueError(
            f"Expected 27 examples, but found {len(examples)}"
        )

    labels = [example["label"] for example in examples]

    if len(set(labels)) != 27:
        raise ValueError("Examples must contain exactly one example per emotion.")

    return examples


def build_prompt(text, examples, instruction):
    """Construct the user message containing demonstrations and test text."""

    parts = []

    if examples:
        parts.append("Here are labelled examples:\n")

        for example in examples:
            parts.append(
                f"Text: {example['text']}\n"
                f"Emotion: {example['label']}\n"
            )

    parts.append(f"\nClassify this text:\n{text}")

    return "\n".join(parts)


def parse_prediction(response):
    """Extract a valid emotion label from the model response."""

    if not response:
        return None

    cleaned = response.strip().lower()

    # First try an exact match.
    if cleaned in EMOTIONS:
        return cleaned

    # Otherwise, look for a complete label in the response.
    matches = [
        emotion
        for emotion in EMOTIONS
        if re.search(rf"\b{re.escape(emotion)}\b", cleaned)
    ]

    return matches[0] if matches else None


async def classify_one(
    client, text, examples, instruction,
    temperature, semaphore
):
    async with semaphore:

        user_prompt = build_prompt(text, examples, instruction)

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=100,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            },
        )

        choice = response.choices[0]
        raw = choice.message.content or ""

        global diagnostic_count


        if diagnostic_count < 5:
            # Diagnostic information
            print("\n--- MODEL DIAGNOSTIC ---")
            print("Input:", repr(text))
            print("Raw response:", repr(raw))
            print("Finish reason:", choice.finish_reason)
            print("Usage:", response.usage)
            print("------------------------\n")
            diagnostic_count += 1

        return {
            "raw_prediction": raw,
            "prediction": parse_prediction(raw)
        }


def get_experiments(suite, examples):
    """Build the requested experiment configurations."""

    experiments = []

    def add(name, shots, instruction=STANDARD_INSTRUCTION,
            temperature=0.0, selected_examples=None):

        selected = (
            examples[:shots]
            if selected_examples is None
            else selected_examples
        )

        experiments.append({
            "name": name,
            "examples": selected,
            "instruction": instruction,
            "temperature": temperature
        })

    if suite in ("core", "all"):
        for shots in [0, 1, 5, 27]:
            add(f"shots_{shots}", shots)

    if suite in ("instruction", "all"):
        for instruction_name, instruction in [
            ("standard", STANDARD_INSTRUCTION),
            ("strict", STRICT_INSTRUCTION)
        ]:
            for shots in [0, 5]:
                add(
                    f"instruction_{instruction_name}_{shots}shot",
                    shots,
                    instruction=instruction
                )

    if suite in ("order", "all"):
        for shots in [5, 27]:
            selected = examples[:shots]

            add(
                f"order_original_{shots}shot",
                shots,
                selected_examples=selected
            )

            add(
                f"order_reversed_{shots}shot",
                shots,
                selected_examples=list(reversed(selected))
            )

    if suite in ("choice", "all"):
        random_examples = random.Random(42).sample(examples, 5)

        add("choice_first_5", 5)
        add(
            "choice_random_5",
            5,
            selected_examples=random_examples
        )

    if suite in ("sampling", "all"):
        for temperature in [0.0, 0.3]:
            for shots in [0, 5]:
                add(
                    f"temperature_{temperature}_{shots}shot",
                    shots,
                    temperature=temperature
                )

    return experiments


async def run_experiment(
    client, data, experiment, args
):
    name = experiment["name"]

    output_path = Path(args.output_dir) / f"{name}.csv"

    print(f"\nStarting experiment: {name}")
    print(f"Number of demonstrations: {len(experiment['examples'])}")
    print(f"Temperature: {experiment['temperature']}")

    semaphore = asyncio.Semaphore(args.concurrency_limit)

    predictions = []
    raw_predictions = []

    for start in range(0, len(data), args.chunk_size):

        chunk = data.iloc[start:start + args.chunk_size]

        tasks = [
            classify_one(
                client,
                text,
                experiment["examples"],
                experiment["instruction"],
                experiment["temperature"],
                semaphore
            )
            for text in chunk["text"].tolist()
        ]

        results = await asyncio.gather(*tasks)

        predictions.extend(
            result["prediction"] for result in results
        )

        raw_predictions.extend(
            result["raw_prediction"] for result in results
        )

        # Save intermediate results after every chunk.
        output = data.iloc[:len(predictions)].copy()

        output["prediction"] = predictions
        output["raw_prediction"] = raw_predictions

        output.to_csv(output_path, index=False)

        print(
            f"{name}: "
            f"{len(predictions)}/{len(data)} samples processed"
        )

    valid_predictions = [
        prediction if prediction in EMOTIONS else "__invalid__"
        for prediction in predictions
    ]

    accuracy = accuracy_score(
        data["label"], valid_predictions
    )

    macro_f1 = f1_score(
        data["label"],
        valid_predictions,
        labels=EMOTIONS,
        average="macro",
        zero_division=0
    )

    valid_rate = sum(
        prediction in EMOTIONS for prediction in predictions
    ) / len(predictions)

    result = {
        "experiment": name,
        "shots": len(experiment["examples"]),
        "temperature": experiment["temperature"],
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "valid_label_rate": valid_rate,
        "output_file": str(output_path)
    }

    print(f"\nResults for {name}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Valid-label rate: {valid_rate:.4f}")

    report = classification_report(
        data["label"],
        valid_predictions,
        labels=EMOTIONS,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        Path(args.output_dir) / f"{name}_class_report.csv"
    )

    return result


async def main(args):

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data_file)

    # TEMPORARY: Run only 5 examples for diagnosis
    # data = data.head(5)

    required = {"text", "label"}

    if not required.issubset(data.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns.")

    data = data.dropna(subset=["text", "label"]).reset_index(drop=True)

    data["text"] = data["text"].astype(str)
    data["label"] = data["label"].astype(str).str.lower()

    if not set(data["label"]).issubset(set(EMOTIONS)):
        raise ValueError("Dataset contains labels outside the 27 emotions.")

    examples = load_examples(args.examples_file)

    experiments = get_experiments(args.suite, examples)

    print(f"Dataset size: {len(data)}")
    print(f"Experiments to run: {len(experiments)}")

    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key="EMPTY",
        timeout=300.0,
        max_retries=2
    )

    results = []

    try:
        for experiment in experiments:
            result = await run_experiment(
                client, data, experiment, args
            )
            results.append(result)

    finally:
        await client.close()

    summary = pd.DataFrame(results)

    summary_path = Path(args.output_dir) / "summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n========== EXPERIMENT SUMMARY ==========")
    print(
        summary[
            ["experiment", "shots", "temperature",
             "accuracy", "macro_f1", "valid_label_rate"]
        ].to_string(index=False)
    )

    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--suite",
        choices=["core", "instruction", "order", "choice", "sampling", "all"],
        default="core"
    )

    parser.add_argument(
        "--data_file",
        default="test_set.csv"
    )

    parser.add_argument(
        "--examples_file",
        default="examples1.txt"
    )

    parser.add_argument(
        "--output_dir",
        default="prompting_results"
    )

    parser.add_argument(
        "--concurrency_limit",
        type=int,
        default=16
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=250
    )

    args = parser.parse_args()

    asyncio.run(main(args))

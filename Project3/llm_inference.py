import argparse

import pandas as pd
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")


def classify_emotion(sys_prompt, user_message):
    response = client.chat.completions.create(
        model="Qwen/Qwen3-32B",
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    print(response)
    result = response.choices[0].message.content

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type", choices=["zero-shot", "few-shot"], default="zero-shot"
    )
    parser.add_argument(
        "--data_file",
        choices=["test_set.csv", "test_set_different.csv", "test_set_paraphrased.csv"],
        default="test_set.csv",
    )
    parser.add_argument("--output_file", default="output.csv")
    args = parser.parse_args()

    emotions = [
        "admiration",
        "amusement",
        "anger",
        "annoyance",
        "approval",
        "caring",
        "confusion",
        "curiosity",
        "desire",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "realization",
        "relief",
        "remorse",
        "sadness",
        "surprise",
    ]
    sys_prompt = (
        "You are an emotion classifier. Classify the emotion of the following text into one of the following categories: "
        + ", ".join(emotions)
        + "."
    )
    if args.type == "few-shot":
        with open("examples1.txt", "r", encoding="utf-8") as f:
            few_shot_examples = f.read()
        sys_prompt += "\nHere are some examples:\n" + few_shot_examples

    prompts = pd.read_csv(args.data_file)
    output = pd.DataFrame(columns=["text", "label", "prediction"])
    for _, row in prompts.iterrows():
        text = row["text"]
        label = row["label"]
        prediction = classify_emotion(sys_prompt, text)
        row_output = pd.DataFrame(
            {"text": [text], "label": [label], "prediction": [prediction]}
        )
        output = pd.concat([output, row_output], ignore_index=True)
    output.to_csv(args.output_file, index=False)

import argparse
import asyncio

import pandas as pd
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")


async def classify_emotion(sys_prompt, user_message, semaphore):
    async with semaphore:
        response = await client.chat.completions.create(
            model="Qwen/Qwen3.8-27B",
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            max_tokens=500,
        )
        result = response.choices[0].message.content
        return result


async def classify_batch(sys_prompt, user_messages, semaphore):
    tasks = [
        classify_emotion(sys_prompt, user_message, semaphore)
        for user_message in user_messages
    ]
    return await asyncio.gather(*tasks)


async def main(args, sys_prompt):
    prompts = pd.read_csv(args.data_file)

    # Validate required columns
    required_columns = {args.text_column, "label"}
    if not required_columns.issubset(prompts.columns):
        raise ValueError(f"Input CSV must contain columns: {required_columns}")

    # Semaphore limits the number of concurrent requests to the API
    semaphore = asyncio.Semaphore(args.concurrency_limit)

    predictions = []

    # Process dataset in chunks
    for start in range(0, len(prompts), args.chunk_size):
        chunk = prompts.iloc[start : start + args.chunk_size]

        texts = chunk[args.text_column].tolist()

        try:
            chunk_predictions = await classify_batch(sys_prompt, texts, semaphore)

        except Exception as e:
            print(f"Error processing chunk starting at {start}: {e}")
            raise

        predictions.extend(chunk_predictions)

        # Save intermediate results after every chunk
        output = pd.DataFrame(
            {
                "text": prompts[args.text_column].iloc[: len(predictions)],
                "label": prompts["label"].iloc[: len(predictions)],
                "prediction": predictions,
            }
        )
        output.to_csv(args.output_file, index=False)

        print(f"Processed {len(predictions)}/{len(prompts)} samples")

    await client.close()

    print(f"\nClassification completed! Results saved to {args.output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type", choices=["zero-shot", "few-shot"], default="zero-shot"
    )
    # File containing the dataset to classify. Should be a CSV with 'text' and 'label' columns.
    parser.add_argument(
        "--data_file",
        choices=["test_set.csv", "new_dataset.csv", "test_set_paraphrased.csv"],
        default="test_set.csv",
    )
    # column name in the CSV that contains the text to classify
    parser.add_argument("--text_column", default="text")
    # File to save the output predictions
    parser.add_argument("--output_file", default="output.csv")
    # Maximum number of concurrent requests to the API
    parser.add_argument("--concurrency_limit", type=int, default=16)
    # Number of samples to process in each batch
    parser.add_argument("--chunk_size", type=int, default=500)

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

    asyncio.run(main(args, sys_prompt))

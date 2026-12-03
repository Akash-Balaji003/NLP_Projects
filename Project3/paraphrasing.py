import argparse
import asyncio
import csv
import json
import re
from pathlib import Path

from openai import AsyncOpenAI


def parse_response(content, expected_count):
    """Extract the model's JSON list, allowing for optional Markdown fences."""
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    data = json.loads(content)
    if isinstance(data, dict):
        data = data.get("paraphrases", data.get("results"))
    if not isinstance(data, list) or len(data) != expected_count:
        raise ValueError(f"Expected {expected_count} paraphrases in the model response")

    paraphrases = []
    for item in data:
        if isinstance(item, dict):
            item = item.get("paraphrase", "")
        if not isinstance(item, str) or not item.strip():
            raise ValueError("The model returned an empty or invalid paraphrase")
        paraphrases.append(item.strip())
    return paraphrases


async def paraphrase_batch(client, model, texts, batch_number, system_prompt):
    numbered_texts = "\n".join(
        f"{i + 1}. {json.dumps(text, ensure_ascii=False)}"
        for i, text in enumerate(texts)
    )
    response = await client.chat.completions.create(
        model=model,
        temperature=0.7,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": f"Paraphrase these {len(texts)} texts:\n{numbered_texts}",
            },
        ],
    )
    try:
        return parse_response(response.choices[0].message.content or "", len(texts))
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not parse response for batch {batch_number}: {exc}"
        ) from exc


async def main():
    parser = argparse.ArgumentParser(
        description="Asynchronously paraphrase test_set.csv while preserving emotional tone."
    )
    parser.add_argument("--input", default="test_set.csv", help="Input CSV path")
    parser.add_argument(
        "--output", default="test_set_paraphrased.csv", help="Output CSV path"
    )
    parser.add_argument(
        "--text-column", help="Text column (defaults to 'text' or the first column)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Texts per model request"
    )
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Number of requests in parallel"
    )
    parser.add_argument(
        "--system-prompt",
        default=(
            "Paraphrase each input text. Preserve its original meaning and emotional tone "
            "(including sentiment and intensity). Return only a JSON object with a "
            '"paraphrases" key containing an array of strings in the same order. '
            "Do not add explanations."
        ),
        help="System prompt to use for paraphrasing",
    )

    args = parser.parse_args()

    system_prompt = args.system_prompt

    if args.batch_size < 1 or args.concurrency < 1:
        parser.error("--batch-size and --concurrency must be positive")

    input_path = Path(args.input)
    with input_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError(f"{input_path} must have a header row")
        text_column = args.text_column or (
            "text" if "text" in reader.fieldnames else reader.fieldnames[0]
        )
        if text_column not in reader.fieldnames:
            raise ValueError(
                f"Text column {text_column!r} not found in {reader.fieldnames}"
            )
        rows = list(reader)

    batches = [
        (
            start // args.batch_size + 1,
            [row[text_column] for row in rows[start : start + args.batch_size]],
        )
        for start in range(0, len(rows), args.batch_size)
    ]
    client = AsyncOpenAI(
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
    )
    model = "google/gemma-4-31B-it"
    semaphore = asyncio.Semaphore(args.concurrency)

    async def limited_batch(number, texts):
        async with semaphore:
            return await paraphrase_batch(client, model, texts, number, system_prompt)

    results = await asyncio.gather(
        *(limited_batch(number, texts) for number, texts in batches)
    )
    paraphrases = [text for batch in results for text in batch]
    for row, paraphrase in zip(rows, paraphrases):
        row["paraphrase"] = paraphrase

    output_path = Path(args.output)
    fieldnames = (
        list(rows[0].keys()) if rows else list(reader.fieldnames) + ["paraphrase"]
    )
    if "paraphrase" not in fieldnames:
        fieldnames.append("paraphrase")
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    await client.close()
    print(f"Wrote {len(rows)} paraphrases to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())

import pandas as pd


def new_dataset():
    splits = {
        "train": "split/train-00000-of-00001.parquet",
        "validation": "split/validation-00000-of-00001.parquet",
        "test": "split/test-00000-of-00001.parquet",
    }
    df = pd.read_parquet("hf://datasets/dair-ai/emotion/" + splits["test"])

    #  sadness (0), joy (1), love (2), anger (3), fear (4), surprise (5).
    labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]

    # rename the labels from ints to strings
    df["label"] = df["label"].apply(lambda x: labels[x])

    og_df = pd.read_csv("test_set.csv")
    og_counts = og_df.groupby("label").size()
    print(og_counts)

    print(df.groupby("label").size())
    df.to_csv("new_dataset.csv", index=False)


def paraphrase_dataset():
    return NotImplementedError()


def calc_f1_score(df, emotion):
    tp = len(df[(df["label"] == emotion) & (df["prediction"] == emotion)])
    fp = len(df[(df["label"] != emotion) & (df["prediction"] == emotion)])
    fn = len(df[(df["label"] == emotion) & (df["prediction"] != emotion)])
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    if precision + recall == 0:
        return 0.0
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1


def analyze_results(emotions):
    few_shot = pd.read_csv("output_new_dataset_few_shot.csv")
    zero_shot = pd.read_csv("output_new_dataset_zero_shot.csv")

    print(f"Few-shot results: {len(few_shot)} samples")
    few_shot["prediction"] = few_shot["prediction"].apply(
        lambda x: x.split()[-1].strip()
    )
    # calc f1 score for each label
    macro_average = 0
    total = 0
    for emotion in emotions:
        # if not in labels, skip
        if emotion not in few_shot["label"].unique():
            continue

        f1_few_shot = calc_f1_score(few_shot, emotion)
        macro_average += f1_few_shot
        total += 1

        print(f"Emotion: {emotion}  F1 Score: {f1_few_shot:.4f}")

    # get predictions that are not a valid label
    invalid_predictions = few_shot[~few_shot["prediction"].isin(emotions)]
    print(f"Invalid predictions: {len(invalid_predictions) / len(few_shot) * 100:.2f}%")
    print(f"Macro average F1 score: {macro_average / total:.4f}")

    print(f"\nZero-shot results: {len(zero_shot)} samples")
    zero_shot["prediction"] = zero_shot["prediction"].apply(
        lambda x: x.split()[-1].strip()
    )
    # calc f1 score for each label
    macro_average = 0
    total = 0
    for emotion in emotions:
        # if not in labels, skip
        if emotion not in zero_shot["label"].unique():
            continue

        f1_zero_shot = calc_f1_score(zero_shot, emotion)
        macro_average += f1_zero_shot
        total += 1

        print(f"Emotion: {emotion}  F1 Score: {f1_zero_shot:.4f}")

    # get predictions that are not a valid label
    invalid_predictions = zero_shot[~zero_shot["prediction"].isin(emotions)]
    print(
        f"Invalid predictions: {len(invalid_predictions) / len(zero_shot) * 100:.2f}%"
    )
    print(f"F1 score for zero-shot: {macro_average / total:.4f}")
    # show top 10 wrong predictions (class x instead of class y)
    print("Top 10 invalid predictions:")
    wrong_predictions = zero_shot[zero_shot["label"] != zero_shot["prediction"]]
    print(
        wrong_predictions.groupby(["label", "prediction"])
        .size()
        .sort_values(ascending=False)
        .head(10)
        / len(zero_shot)
    )


if __name__ == "__main__":
    # new_dataset()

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
    analyze_results(emotions)

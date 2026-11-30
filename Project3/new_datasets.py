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


if __name__ == "__main__":
    new_dataset()

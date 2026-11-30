import pandas as pd

from Project1 import dataset


def get_examples():
    df, emotions = dataset.my_load_dataset()
    test_set = pd.read_csv("Project3/test_set.csv")[["text"]].values.flatten().tolist()
    examples = {emotion: [] for emotion in emotions}

    # get 2 examples per label
    for _, row in df.iterrows():
        text = row["text"]
        label = emotions[int(row["emotion"])]
        # skip if in test_set
        if text in test_set:
            pass
        else:
            if len(examples[label]) < 2:
                examples[label].append(text)

    # save to txt
    with open("Project3/examples1.txt", "w", encoding="utf-8") as f:
        f.writelines(
            f"Text: {examples[emotion][0]} Emotion: {emotion}\n" for emotion in emotions
        )

    with open("Project3/examples2.txt", "w", encoding="utf-8") as f:
        f.writelines(
            f"Text: {examples[emotion][1]} Emotion: {emotion}\n" for emotion in emotions
        )


if __name__ == "__main__":
    get_examples()

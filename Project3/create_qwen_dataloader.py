import os

import numpy as np
import spacy
import torch
import torch.nn.functional as F
from dataset import my_load_dataset
from qwen_tokenizer import get_tokenizer
from torch.utils.data import DataLoader, Dataset, TensorDataset

PAD, UNK = 0, 1
EMBEDDING_DIM = 300
CACHE_FORMAT_VERSION = 3


class TextTensorDataset(Dataset):
    """Torch Dataset for LoRA fine-tuning of Qwen on text classification.

    Each sample is returned at its own length (no padding here); padding
    happens per batch in `make_collate_fn`. Labels are class indices.

    Args:
        ids: sequence of token id lists/tensors (Qwen tokenizer).
        labels: sequence of integer class indices.
        texts: sequence of the raw texts (kept for inspection/evaluation).
        max_length: optional truncation length (None = no truncation).
    """

    def __init__(self, ids, labels, texts, max_length=None):
        assert len(ids) == len(labels) == len(texts), "ids, labels and texts must have equal length"
        self.ids = ids
        self.labels = labels
        self.texts = texts
        self.max_length = max_length

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        input_ids = torch.as_tensor(self.ids[index], dtype=torch.long)
        if self.max_length is not None:
            input_ids = input_ids[: self.max_length]
        return {
            "input_ids": input_ids,
            "labels": torch.as_tensor(self.labels[index], dtype=torch.long),  # class index
            "texts": self.texts[index],
        }


class CreateDataLoaders:
    def __init__(
        self,
        dataset,
        emotions,
        batch_size=32,
        word_embedder=None,
        npartitions=8,
        cache_path="goemotions_ids.pt",
        seed=42,
        num_workers=0,
    ):
        if word_embedder is None:
            raise ValueError("A FastTextEmbedder or GloveEmbedder is required")
        if len(dataset) == 0:
            raise ValueError("The dataset is empty")

        self.dataset = dataset
        self.emotions = list(emotions)
        self.batch_size = batch_size
        self.word_embedder = word_embedder
        self.npartitions = npartitions
        self.cache_path = cache_path
        self.seed = seed
        self.num_workers = num_workers
        self._nlp = spacy.blank("en")

    def _tokenize(self, text):
        """Tokenize without normalizing content that may carry emotional meaning."""
        if not isinstance(text, str):
            text = str(text)
        return [token.text for token in self._nlp.make_doc(text)]

    def _emotion_index(self, emotion):
        if (
            isinstance(emotion, (int, np.integer))
            or isinstance(emotion, str)
            and emotion.isdigit()
        ):
            emotion_index = int(emotion)
        else:
            if emotion not in self.emotions:
                raise ValueError(f"Unknown emotion label: {emotion!r}")
            return self.emotions.index(emotion)

        if 0 <= emotion_index < len(self.emotions):
            return emotion_index
        raise ValueError(f"Emotion index out of range: {emotion_index}")

    def _build_vocab(self):
        words = sorted(
            {token for text in self.dataset["text"] for token in self._tokenize(text)}
        )
        vocab = {w: i + 2 for i, w in enumerate(words)}  # 0=PAD, 1=UNK

        probe = np.asarray(self.word_embedder.encode(words[0] if words else "test"))
        dim = probe.reshape(-1).shape[0]
        if dim != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dimensional embeddings, got {dim}"
            )

        weights = np.zeros((len(vocab) + 2, dim), dtype=np.float32)
        for w, i in vocab.items():  # embed each word once
            weights[i] = np.asarray(
                self.word_embedder.encode(w), dtype=np.float32
            ).reshape(-1)
        return vocab, torch.from_numpy(weights)

    def _build_tensors(self):
        vocab, weights = self._build_vocab()

        seqs = [
            [vocab.get(token, UNK) for token in self._tokenize(text)]
            for text in self.dataset["text"]
        ]

        max_len = max((len(sequence) for sequence in seqs), default=1)
        max_len = max(max_len, 1)
        X = torch.zeros(len(seqs), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            X[i, : len(s)] = torch.tensor(s)

        y_idx = torch.tensor(
            [self._emotion_index(emotion) for emotion in self.dataset["emotion"]],
            dtype=torch.long,
        )
        y = F.one_hot(y_idx, num_classes=len(self.emotions)).float()
        return X, y, weights

    def _split(self, X, y, texts):
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(len(X), generator=g)
        X, y = X[perm], y[perm]
        permuted_texts = [texts[index] for index in perm.tolist()]
        n_tr, n_val = int(0.8 * len(X)), int(0.1 * len(X))
        return {
            "train": (X[:n_tr], y[:n_tr]),
            "val": (X[n_tr : n_tr + n_val], y[n_tr : n_tr + n_val]),
            "test": (
                X[n_tr + n_val :],
                y[n_tr + n_val :],
                permuted_texts[n_tr + n_val :],
            ),
        }

    def create_dataloaders(self):
        """Returns train, val, test loaders and the embedding weights."""
        metadata = {
            "cache_format_version": CACHE_FORMAT_VERSION,
            "embedder": type(self.word_embedder).__name__,
            "emotions": self.emotions,
            "seed": self.seed,
            "dataset_size": len(self.dataset),
        }
        cache = None

        if os.path.exists(self.cache_path):
            try:
                loaded = torch.load(self.cache_path, map_location="cpu")
                if all(loaded.get(key) == value for key, value in metadata.items()):
                    cache = loaded
            except OSError, RuntimeError, EOFError, KeyError, TypeError:
                cache = None

        if cache is None:
            X, y, weights = self._build_tensors()
            texts = self.dataset["text"].tolist()
            cache = {"splits": self._split(X, y, texts), "weights": weights}
            cache.update(metadata)
            torch.save(cache, self.cache_path)

        def make(name, shuffle):
            split = cache["splits"][name]
            X, y = split[:2]
            if name == "test":
                texts = split[2]
                return DataLoader(
                    TextTensorDataset(X, y, texts),
                    batch_size=self.batch_size,
                    shuffle=shuffle,
                    num_workers=self.num_workers,
                )
            return DataLoader(
                TensorDataset(X, y),
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=self.num_workers,
            )

        return (
            make("train", True),
            make("val", False),
            make("test", False),
            cache["weights"],
        )


if __name__ == "__main__":
    qwen_tokenizer = get_tokenizer("Qwen/Qwen3.8-27B")
    dataset, emotions = my_load_dataset()

    my_dataloader_creator = CreateDataLoaders(
        dataset, emotions, word_embedder=qwen_tokenizer, cache_path="qwen_goemotions_ids.pt"
    )
    train_loader, val_loader, test_loader, weights = (
        my_dataloader_creator.create_dataloaders()
    )
    # Test the dataloaders by iterating through one batch from each
    for loader, name in zip(
        [train_loader, val_loader, test_loader], ["train", "val", "test"]
    ):
        print(f"{name} loader:")
        for batch in loader:
            X, y = batch
            print(f"X shape: {X.shape}, y shape: {y.shape}")
            break
    # save the dataloaders and weights to disk for later use
    torch.save({
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "weights": weights,
    }, "qwen_dataloaders_and_weights.pt")
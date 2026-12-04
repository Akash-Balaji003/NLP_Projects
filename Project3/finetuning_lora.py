"""
LoRA fine-tuning of a Qwen model for 27-class emotion classification (GoEmotions).
Stack: Hugging Face transformers + PEFT (LoRA) + PyTorch Lightning + Weights & Biases.

Install:
    pip install torch lightning transformers peft wandb

Run (from the Project3 folder, so that `data/` and the cache file are found):
    python finetuning_lora.py --model_name Qwen/Qwen3.8-27B --cache_path goemotions_glove_ids.pt

    # Only build / inspect the data loaders (no model download, no training):
    python finetuning_lora.py --model_name Qwen/Qwen3.8-27B --data_only

How it works, in short:
  1. DATA
     The old cache `goemotions_glove_ids.pt` (written by Project2/create_dataloader2.py) holds the
     train / val / test split as GloVe word ids. GloVe ids are useless for Qwen, which has its own
     tokenizer. The cache does not store the raw texts for train / val (only for test), and it
     does not store the GloVe vocabulary, so the texts cannot be decoded from the ids.
     The split was made with `torch.randperm(len(dataset), seed)`, and the seed is stored in the
     cache. We therefore replay that permutation on the raw dataset to recover the texts of every
     split, check them against the cache, and tokenize them with the Qwen tokenizer.
     Result: new TensorDataset loaders with the SAME train / val / test split as before.

  2. MODEL
     Qwen backbone (transformer without the language-model head)
       -> LoRA adapters on the key and value projections (k_proj, v_proj); everything else frozen
       -> hidden state of the last real (non-padding) token = summary of the whole sentence
       -> new trainable linear layer: hidden_size -> 27 logits (one per emotion)
     Trained with cross-entropy against the class index.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import MulticlassF1Score
import wandb
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from transformers import BitsAndBytesConfig

from dataset import my_load_dataset  # Project3/dataset.py, the same loader used to build the cache

NUM_CLASSES = 27  # GoEmotions without "neutral"
torch.set_float32_matmul_precision("medium")

# --------------------------------------------------------------------------- #
# 1) The OLD data loaders (GloVe ids), kept unchanged so we use exactly the old split
# --------------------------------------------------------------------------- #
class DictDataset(Dataset):
    """Wraps one split of the old cache. Each sample is a dict with
    `ids` (GloVe ids), `labels` (one-hot vector of length 27) and `texts` (test split only)."""

    def __init__(self, ids, labels, texts=None, pad_token_id=None, mask_pad_in_labels=True):
        self.ids = ids
        self.labels = labels
        self.texts = texts
        self.pad_token_id = pad_token_id
        self.mask_pad_in_labels = mask_pad_in_labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        """Returns the GloVe ids at `index`, the corresponding label and (if stored) the text."""
        return {
            "ids": self.ids[index],
            "labels": self.labels[index],
            "texts": self.texts[index] if self.texts is not None else None,
        }


def create_dataloaders(
    path_to_loader: str,
    batch_size: int = 8,
    num_workers: int = 0,
    pad_token_id: int | None = None,
):
    """Returns the OLD train, val, test loaders and the GloVe embedding weights (unused for LoRA)."""
    cache = torch.load(path_to_loader, map_location="cpu")

    def make(name, shuffle):
        split = cache["splits"][name]
        X, y = split[:2]
        texts = split[2] if name == "test" else None  # only the test split stores its texts
        return DataLoader(
            DictDataset(X, y, texts, pad_token_id=pad_token_id),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )

    return (
        make("train", True),
        make("val", False),
        make("test", False),
        cache["weights"],
    )


# --------------------------------------------------------------------------- #
# 2) Recover the raw texts of every split of the old cache
# --------------------------------------------------------------------------- #
def rebuild_split_texts(path_to_loader: str) -> dict[str, list[str]]:
    """Returns {"train": [...], "val": [...], "test": [...]} with the raw texts of every split,
    in the same order as the samples in the old cache.

    The old split (Project2/create_dataloader2.py, `_split`) was made like this:
        perm = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
        train = first 80 % of perm, val = next 10 %, test = the rest
    We repeat exactly the same steps on the raw dataset. Afterwards we check the result
    against the cache, so a silent mismatch (e.g. a changed dataset file) cannot happen.
    """
    cache = torch.load(path_to_loader, map_location="cpu")
    dataset, _ = my_load_dataset()  # same filtering / de-duplication as when the cache was built
    texts = dataset["text"].tolist()
    label_idx = torch.tensor([int(e) for e in dataset["emotion"]], dtype=torch.long)

    # The dataset must be exactly the one the cache was built from.
    if cache.get("dataset_size") is not None and cache["dataset_size"] != len(texts):
        raise ValueError(
            f"Cache was built from {cache['dataset_size']} samples, the dataset now has {len(texts)}."
        )

    # Replay the permutation with the seed stored in the cache (default 42, as in Project2).
    seed = cache.get("seed", 42)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(texts), generator=g)

    # Apply the permutation and cut at 80 % / 10 % / 10 %, exactly like the old code.
    texts = [texts[i] for i in perm.tolist()]
    label_idx = label_idx[perm]
    n_tr, n_val = int(0.8 * len(texts)), int(0.1 * len(texts))
    bounds = {"train": (0, n_tr), "val": (n_tr, n_tr + n_val), "test": (n_tr + n_val, len(texts))}

    split_texts = {}
    for name, (start, end) in bounds.items():
        split_texts[name] = texts[start:end]

        # Check 1: the labels we rebuilt must equal the labels stored in the cache
        # (the cache stores one-hot vectors, argmax turns them back into class indices).
        cached_labels = cache["splits"][name][1].argmax(dim=1)
        if not torch.equal(cached_labels, label_idx[start:end]):
            raise ValueError(f"Rebuilt labels of split '{name}' do not match the cache.")

    # Check 2: the test split stores its texts, so we can compare them one by one.
    if split_texts["test"] != list(cache["splits"]["test"][2]):
        raise ValueError("Rebuilt test texts do not match the texts stored in the cache.")

    return split_texts


# --------------------------------------------------------------------------- #
# 3) Convert an OLD loader into a Qwen-ready TensorDataset loader
# --------------------------------------------------------------------------- #
def convert_dict_loader_to_tensor_loader(
    loader: DataLoader,
    tokenizer,
    texts: list[str] | None = None,
    max_length: int = 128,
    batch_size: int | None = None,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Takes a loader created by `create_dataloaders` and converts it to a TensorDataset loader
    that the LoRA model can use. Every batch is a tuple
        (input_ids [B, max_length], attention_mask [B, max_length], labels [B])

    Args:
        loader: an old loader (its dataset is a DictDataset with GloVe ids and one-hot labels).
        tokenizer: the Hugging Face tokenizer of the model (AutoTokenizer).
        texts: the raw texts of this split, in the same order as the loader's samples
            (from `rebuild_split_texts`). If None, the texts stored in the loader are used
            (only available for the test split).
        max_length: texts are padded / truncated to this many tokens.
        batch_size: batch size of the new loader (default: same as the old loader).
        shuffle: True for training, False for validation / test.
    """
    old_ds = loader.dataset

    # The texts: either given, or stored in the old dataset (test split only).
    if texts is None:
        texts = old_ds.texts
    if texts is None:
        raise ValueError("This loader stores no texts; pass them via `texts=`.")
    if len(texts) != len(old_ds):
        raise ValueError(f"Got {len(texts)} texts for a loader with {len(old_ds)} samples.")

    # The labels: the old loader stores one-hot vectors (float, length 27).
    # Cross-entropy needs the class index instead, so argmax turns [0,0,1,0,...] into 2.
    labels = torch.as_tensor(old_ds.labels)
    if labels.dim() == 2:
        labels = labels.argmax(dim=1)
    labels = labels.long()

    # Tokenize all texts with the Qwen tokenizer in one go.
    #  - padding="max_length": every sequence gets exactly `max_length` tokens, so they fit in one tensor
    #  - truncation=True: longer texts are cut (GoEmotions comments are short, 128 is plenty)
    #  - attention_mask: 1 for real tokens, 0 for padding; the model ignores the padding
    #  - padding is on the right, so the real tokens come first and the last real token
    #    sits at position attention_mask.sum() - 1 (used for pooling in the model)
    tokenizer.padding_side = "right"
    enc = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # Pack the three tensors into a TensorDataset: sample i = (input_ids[i], attention_mask[i], labels[i]).
    tensor_ds = TensorDataset(enc["input_ids"], enc["attention_mask"], labels)
    return DataLoader(
        tensor_ds,
        batch_size=batch_size or loader.batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def build_qwen_loaders(path_to_loader: str, tokenizer, max_length: int, batch_size: int, num_workers: int = 0):
    """Old cache -> new train / val / test loaders for Qwen, with the same split."""
    # The old loaders define the split and the labels.
    old_train, old_val, old_test, _ = create_dataloaders(path_to_loader, batch_size=batch_size)
    # The raw texts of every split, checked against the cache.
    split_texts = rebuild_split_texts(path_to_loader)

    common = dict(tokenizer=tokenizer, max_length=max_length, batch_size=batch_size, num_workers=num_workers)
    train_loader = convert_dict_loader_to_tensor_loader(old_train, texts=split_texts["train"], shuffle=True, **common)
    val_loader = convert_dict_loader_to_tensor_loader(old_val, texts=split_texts["val"], **common)
    test_loader = convert_dict_loader_to_tensor_loader(old_test, texts=split_texts["test"], **common)
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- #
# 4) LightningModule: Qwen backbone + LoRA (k, v) + linear classification head
# --------------------------------------------------------------------------- #
class LoraClassifier(L.LightningModule):
    def __init__(
        self,
        model_name: str,
        num_classes: int = NUM_CLASSES,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.0,
        warmup_ratio: float = 0.06,
        torch_dtype: str = "bfloat16",
        gradient_checkpointing: bool = False,
        spherical_loss: bool = False
    ):
        super().__init__()
        self.save_hyperparameters()  # stores all arguments in self.hparams (and logs them to W&B)
        self.spherical_loss = spherical_loss
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[torch_dtype]

        # (a) Load the pretrained Qwen backbone. AutoModel loads the transformer WITHOUT the
        #     language-model head: its output is one hidden vector per token, not vocabulary logits.
        #     That is all we need for classification, and it saves a lot of memory.
        backbone = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
        if gradient_checkpointing:
            # Recompute activations in the backward pass instead of storing them: less memory, a bit slower.
            backbone.gradient_checkpointing_enable()
            backbone.enable_input_require_grads()  # needed so checkpointing works with frozen embeddings
        backbone.config.use_cache = False  # the generation cache is not needed for training

        # (b) Add LoRA adapters. For each targeted weight matrix W (frozen), LoRA learns a low-rank
        #     update W + (alpha / r) * B @ A, with A: r x d and B: d x r. Only A and B are trained.
        #     We adapt the KEY and VALUE projection matrices of every attention layer.
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,  # backbone produces features, no LM head
            r=lora_r,                               # rank of the update
            lora_alpha=lora_alpha,                  # scaling = alpha / r
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["k_proj", "v_proj"],
        )
        # get_peft_model freezes ALL original weights and inserts the trainable A, B matrices.
        self.backbone = get_peft_model(backbone, lora_config)
        self.backbone.print_trainable_parameters()

        # (c) The extra linear layer: maps the sentence representation (hidden_size) to 27 logits.
        #     It is new, so it is trained fully (it is not part of the frozen backbone).
        #     Multimodal configs keep the size in `text_config`, plain LLM configs at the top level.
        config = getattr(backbone.config, "text_config", backbone.config)
        hidden_size = config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_classes)

        self.train_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")
        self.val_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")
        self.test_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")


    # ---- forward pass ----------------------------------------------------- #
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape [batch, num_classes]."""
        # Hidden state of every token: [batch, seq_len, hidden_size]
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        # Pooling: Qwen is a decoder (causal) model, so each token only sees the tokens BEFORE it.
        # Only the LAST real token has seen the whole sentence, so we use its hidden state as the
        # sentence representation. With right padding it sits at index (number of real tokens - 1).
        last_idx = attention_mask.sum(dim=1) - 1                      # [batch]
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)  # [0, 1, ..., batch-1]
        pooled = hidden[batch_idx, last_idx]                           # [batch, hidden_size]

        # Linear head -> one score per emotion. Cast to the head's dtype (backbone may run in bf16).
        return self.classifier(pooled.to(self.classifier.weight.dtype))

    def spherical_loss(
        self,
        logits: torch.Tensor,
        classifier_weight: torch.Tensor,
        norm_weight: float = 0.3,
        spread_weight: float = 0.2,
    ) -> torch.Tensor:
        """
        logits:             (batch, num_classes)  — output of the classification head
        classifier_weight:  (num_classes, hidden) — the head's weight matrix
        norm_weight:        strength of the L1-norm-to-1 penalty
        spread_weight:      strength of the spread penalty
        """
        # --- 1) L2 norm penalty: encourage ||logits||_1 = 1 per sample ---
        l2_norm = logits.norm().sum(dim=1)                    # (batch,)
        norm_loss = ((l2_norm - 1.0) ** 2).mean()

        # --- 2) Spread penalty: push class weight vectors apart ---
        # Normalize rows to unit L2 norm so we work with cosine similarities.
        W = F.normalize(classifier_weight, p=2, dim=1)        # (C, hidden)
        G = W @ W.T                                            # (C, C) cosine similarity matrix

        C = G.size(0)
        # Optimal pairwise cosine for C vectors uniformly spread in d >> C is -1/(C-1).
        target = -1.0 / (C - 1)

        # Mask out the diagonal (self-similarity is always 1, not informative).
        mask = ~torch.eye(C, dtype=torch.bool, device=G.device)
        spread_loss = ((G[mask] - target) ** 2).mean()

        return norm_weight * norm_loss + spread_weight * spread_loss

    def on_train_epoch_end(self):
        # empty the cuda cache
        torch.cuda.empty_cache()

    # ---- shared step for train / val / test ------------------------------ #
    def _step(self, batch, stage: str):
        input_ids, attention_mask, labels = batch  # the tuple from the TensorDataset
        logits = self(input_ids, attention_mask)
        loss = F.cross_entropy(logits, labels)     # softmax over the 27 classes + negative log-likelihood

        if self.spherical_loss:
            cls_weight = self.model.base_model.model.score.weight  # (num_classes, hidden)

            s_loss = self.spherical_loss(logits, cls_weight)
            loss = loss + s_loss

        
        acc = (logits.argmax(dim=1) == labels).float().mean()
        f1 = getattr(self, f"{stage}_f1")
        preds = logits.argmax(dim=1)
        f1.update(preds, labels)  # collects predictions; the score is computed at epoch end

        on_step = stage == "train"  # log every step while training, once per epoch for val / test
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=on_step, on_epoch=True,
                 sync_dist=not on_step, batch_size=labels.size(0))
        self.log(f"{stage}/acc", acc, prog_bar=True, on_step=on_step, on_epoch=True,
                 sync_dist=not on_step, batch_size=labels.size(0))

        # Pass the metric object itself: Lightning computes, syncs across GPUs and resets it per epoch.
        self.log(f"{stage}/f1_macro", f1, prog_bar=True, on_step=False, on_epoch=True)
        if self.spherical_loss:
            self.log(f"{stage}/spread_loss", s_loss, on_step=False, on_epoch=True)
        
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    # ---- optimizer -------------------------------------------------------- #
    def configure_optimizers(self):
        # Only the trainable parameters: the LoRA matrices A, B and the classification head.
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay
        )
        # Learning rate: linear warm-up for the first `warmup_ratio` of steps, then linear decay to 0.
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(self.hparams.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    # ---- checkpoints: store only the trained weights (LoRA + head) -------- #
    def on_save_checkpoint(self, checkpoint: dict) -> None:
        # The frozen backbone weights are huge and unchanged, so we drop them from the checkpoint.
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items()
            if "lora_" in k or k.startswith("classifier.")
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # Base weights are not in the checkpoint, so load non-strictly when resuming.
        self.strict_loading = False


# --------------------------------------------------------------------------- #
# 5) Command line arguments
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    # data / model
    p.add_argument("--model_name", required=True, help="Hugging Face model id or local path")
    p.add_argument("--cache_path", default="goemotions_glove_ids.pt", help="old cache with the split")
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--num_classes", type=int, default=NUM_CLASSES)
    p.add_argument("--max_length", type=int, default=128, help="max tokens per text")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--data_only", action="store_true", help="only build the loaders and print a batch")
    p.add_argument("--resume_from", type=str, default=None,
                    help="Path to a Lightning checkpoint to resume from")

    # LoRA
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    # training
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--spherical_loss", type=bool, default=False)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"],
                   help="dtype of the frozen base weights")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    # wandb
    p.add_argument("--wandb_project", default="lora-finetuning")
    p.add_argument("--wandb_run_name", default=None)
    p.add_argument("--wandb_offline", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# 6) Main: data -> model -> training -> test -> save adapter + head
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    L.seed_everything(args.seed, workers=True)  # reproducible shuffling, dropout, head init

    # ---- data ------------------------------------------------------------- #
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:          # some LLM tokenizers have no pad token;
        tokenizer.pad_token = tokenizer.eos_token  # padding is masked anyway, so EOS is fine

    train_loader, val_loader, test_loader = build_qwen_loaders(
        args.cache_path, tokenizer, args.max_length, args.batch_size, args.num_workers
    )

    if args.data_only:
        # Quick sanity check without loading the (large) model.
        for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
            input_ids, attention_mask, labels = next(iter(loader))
            print(f"{name}: {len(loader.dataset)} samples | input_ids {tuple(input_ids.shape)} "
                  f"| attention_mask {tuple(attention_mask.shape)} | labels {tuple(labels.shape)}")
        print("Example:", tokenizer.decode(input_ids[0][attention_mask[0].bool()]), "-> label", labels[0].item())
        return

    # ---- model ------------------------------------------------------------ #
    model = LoraClassifier(
        model_name=args.model_name,
        num_classes=args.num_classes,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        torch_dtype=args.dtype,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    # ---- logging ---------------------------------------------------------- #
    wandb_logger = WandbLogger(
        project=args.wandb_project,
        name=args.wandb_run_name,
        save_dir=args.output_dir,
        offline=args.wandb_offline,
        log_model=False,  # we upload the adapter ourselves below
    )
    wandb_logger.experiment.config.update(vars(args), allow_val_change=True)

    # Keep the checkpoint with the lowest validation loss (+ the last one).
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=Path(args.output_dir) / "checkpoints",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
    ]

    # ---- training --------------------------------------------------------- #
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=args.devices,
        precision=args.precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.grad_clip,
        logger=wandb_logger,
        callbacks=callbacks,
        log_every_n_steps=10,

    )
    if args.resume_from is None:
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader,
            ckpt_path=args.resume_from)
    else:
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # ---- test on the held-out split, using the best checkpoint ------------ #
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")

    # ---- save ------------------------------------------------------------- #
    if trainer.is_global_zero:
        adapter_dir = Path(args.output_dir) / "lora_adapter"
        model.backbone.save_pretrained(adapter_dir)                                     # LoRA weights (PEFT format)
        torch.save(model.classifier.state_dict(), adapter_dir / "classifier_head.pt")  # the linear head
        tokenizer.save_pretrained(adapter_dir)

        artifact = wandb.Artifact(name="lora-classifier", type="model")
        artifact.add_dir(str(adapter_dir))
        wandb_logger.experiment.log_artifact(artifact)

    wandb.finish()


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------- #
# Using the trained classifier later
# --------------------------------------------------------------------------- #
# from peft import PeftModel
# base = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16)
# backbone = PeftModel.from_pretrained(base, "outputs/lora_adapter").merge_and_unload()  # W = W0 + BA
# head = nn.Linear(backbone.config.hidden_size, 27)
# head.load_state_dict(torch.load("outputs/lora_adapter/classifier_head.pt"))
# -> logits = head(last-real-token hidden state of backbone(input_ids, attention_mask))

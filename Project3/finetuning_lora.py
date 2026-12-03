"""
LoRA fine-tuning template: Hugging Face LLM + PEFT + PyTorch Lightning + Weights & Biases.

Install:
    pip install torch lightning transformers peft wandb

Run:
    python lora_finetune.py \
        --model_name <hf-model-id> \
        --train_loader path/to/train_loader.pt \
        --val_loader path/to/val_loader.pt

Assumptions about the saved DataLoaders:
  * Saved with torch.save(dataloader, path).  Loading unpickles the object, so the
    Dataset / collate_fn classes used when saving must be importable here
    (same module path). Only load files you created yourself.
  * Every batch is a dict with at least `input_ids` and `attention_mask`.
    `labels` is optional; if missing, labels = input_ids (padding masked with -100).
    If your batches look different, adapt `LoraLM._unpack_batch`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import lightning as L
import torch
import wandb
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, TensorDataset, Dataset

# --------------------------------------------------------------------------- #
# LightningModule
# --------------------------------------------------------------------------- #
class LoraLM(L.LightningModule):
    def __init__(
        self,
        model_name: str,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.0,
        warmup_ratio: float = 0.06,
        torch_dtype: str = "bfloat16",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[torch_dtype]

        # 1) Load the frozen base model
        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        if gradient_checkpointing:
            base_model.gradient_checkpointing_enable()
            base_model.enable_input_require_grads()  # needed so checkpointing works with frozen embeddings
        base_model.config.use_cache = False  # incompatible with training / checkpointing

        # 2) Wrap with LoRA. target_modules=None lets PEFT pick defaults for known architectures;
        #    the paper adapts only the query and value projections (e.g. ["q_proj", "v_proj"]).
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,  # scaling = alpha / r
            lora_dropout=lora_dropout,
            bias="none",
            # add target_modules=["q_proj", "v_proj"]  # uncomment to override PEFT defaults
            target_modules=["q_proj", "v_proj"]  # uncomment to override PEFT defaults
        )
        self.model = get_peft_model(base_model, lora_config)
        self.model.print_trainable_parameters()


    # ---- helpers ---------------------------------------------------------- #
    @staticmethod
    def _unpack_batch(batch: dict) -> dict:
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels")
        if labels is None:
            labels = input_ids.clone()
            if attention_mask is not None:
                labels[attention_mask == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    def forward(self, **inputs):
        return self.model(**inputs)

    # ---- training / validation ------------------------------------------- #
    def training_step(self, batch, batch_idx):
        out = self(**self._unpack_batch(batch))
        self.log("train/loss", out.loss, prog_bar=True, on_step=True, on_epoch=True,
                 batch_size=batch["input_ids"].size(0))
        return out.loss

    def validation_step(self, batch, batch_idx):
        out = self(**self._unpack_batch(batch))
        self.log("val/loss", out.loss, prog_bar=True, on_epoch=True, sync_dist=True,
                 batch_size=batch["input_ids"].size(0))
        self.log("val/perplexity", torch.exp(out.loss), on_epoch=True, sync_dist=True,
                 batch_size=batch["input_ids"].size(0))

    # ---- optimizer -------------------------------------------------------- #
    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]  # LoRA params only
        optimizer = torch.optim.AdamW(
            params, lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay
        )
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(self.hparams.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    # ---- checkpoints: store only trainable (LoRA) weights ----------------- #
    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if "lora_" in k
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # Base weights are not in the checkpoint, so load non-strictly when resuming.
        self.strict_loading = False


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    # data / model
    p.add_argument("--model_name", required=True, help="Hugging Face model id or local path")
    p.add_argument("--output_dir", default="outputs")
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

def convert_dict_loader_to_tensor_loader(loader) -> DataLoader:
    """Gets a loader created by create_dataloaders and converts it 
    to a TensorDataset loader, that can be used by the LoRa script.
    To convert the text, use the auto tokenizer from the model.
    """

    # ToDo
    pass

def main():
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    path_to_loader = os.path.join("goemotions_glove_ids.pt")
    train_loader, val_loader, test_loader, _ = create_dataloaders(path_to_loader)

    
    model = LoraLM(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        torch_dtype=args.dtype,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    wandb_logger = WandbLogger(
        project=args.wandb_project,
        name=args.wandb_run_name,
        save_dir=args.output_dir,
        offline=args.wandb_offline,
        log_model=False,  # we upload the adapter ourselves below
    )
    wandb_logger.experiment.config.update(vars(args), allow_val_change=True)

    monitor = "val/loss" if val_loader is not None else "train/loss_epoch"
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=Path(args.output_dir) / "checkpoints",
            monitor=monitor,
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
    ]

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
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Save the LoRA adapter in PEFT format (small, loadable with PeftModel.from_pretrained)
    if trainer.is_global_zero:
        adapter_dir = Path(args.output_dir) / "lora_adapter"
        model.model.save_pretrained(adapter_dir)
        AutoTokenizer.from_pretrained(args.model_name).save_pretrained(adapter_dir)

        artifact = wandb.Artifact(name="lora-adapter", type="model")
        artifact.add_dir(str(adapter_dir))
        wandb_logger.experiment.log_artifact(artifact)

    wandb.finish()

class DictDataset(Dataset):
    """Returns dict samples so batches have the keys the LoRA script expects."""

    def __init__(self, ids, labels, texts=None, pad_token_id=None, mask_pad_in_labels=True):
        self.ids = ids
        self.labels = labels
        self.texts = texts
        self.pad_token_id = pad_token_id
        self.mask_pad_in_labels = mask_pad_in_labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        """Returns the ids at index and the corresponding label.
        
        """
        return {
            "ids": self.ids[index],
            "labels": self.labels[index],
            "texts": self.texts[index] if self.texts is not None else None,
        }

def create_dataloaders(
    path_to_loader: str,
    batch_size: int = 8,
    num_workers: int = 0,
    pad_token_id: int | None = None,  # pass tokenizer.pad_token_id
):
    """Returns train, val, test loaders and the embedding weights (unused for LoRA)."""
    cache = torch.load(path_to_loader, map_location="cpu")

    def make(name, shuffle):
        split = cache["splits"][name]
        X, y = split[:2]
        texts = split[2] if name == "test" else None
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

if __name__ == "__main__":
    path_to_loader = os.path.join("goemotions_glove_ids.pt")
    train_loader, val_loader, test_loader, _ = create_dataloaders(path_to_loader)
    print(type(train_loader))

    for i, (x, y) in enumerate(train_loader):
        print(f"Type of X: {type(x)}")
        print(f"Type of Y: {type(y)}")
        print(f"Shape of X: {x.size()}")#
        print(f"Shape of y: {y.size()}")#
        





# --------------------------------------------------------------------------- #
# Using the adapter later
# --------------------------------------------------------------------------- #
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
# model = PeftModel.from_pretrained(base, "outputs/lora_adapter")
# model = model.merge_and_unload()   # W = W0 + BA, no extra inference latency (Section 4.1 of the paper)
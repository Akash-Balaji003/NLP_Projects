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
            target_modules=["q_proj", "v_proj"]  # uncomment to override PEFT defaults
        )
        self.model = get_peft_model(base_model, lora_config)
        self.model.print_trainable_parameters()


    def inference(self, text: str):
        self.model.eval()
        out = self.model.generate(text)
        return out

if __name__ == "__main__":
    my_lora = LoraLM(
        model_name="Qwen/Qwen3.8-27B",
        lora_r=8,
        lora_alpha=16, 
        lora_dropout=0.05, 
        learning_rate=2e-4, 
        weight_decay=0.0, 
        warmup_ratio=0.06, 
        torch_dtype="bfloat16", 
        gradient_checkpointing=True
        )
    # Example inference
    my_lora.to("cuda")
    input_text = "Hello, how are you?"
    out = my_lora.inference(input_text)
    print(out)

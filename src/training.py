"""LoRA supervised fine-tuning for short subject-label generation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .modeling import DEFAULT_MODEL


def train_lora(
    train_csv: str = "data/processed/train.csv",
    output_dir: str = "artifacts/lora-adapter",
    model_name: str = DEFAULT_MODEL,
    epochs: int = 2,
    max_length: int = 512,
):
    """Train Qwen with LoRA adapters. Recommended on a Colab GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA training expects a CUDA GPU. In Colab, select Runtime > Change runtime type > T4 GPU.")
    frame = pd.read_csv(train_csv)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    def tokenize(batch):
        texts = [
            f"Classify this math problem into one subject label: {q}\nSubject: {label}"
            for q, label in zip(batch["question"], batch["subject"])
        ]
        return tokenizer(texts, truncation=True, max_length=max_length)

    from datasets import Dataset
    dataset = Dataset.from_pandas(frame[["question", "subject"]], preserve_index=False)
    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    args = TrainingArguments(
        output_dir=str(Path(output_dir).parent / "training-checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir

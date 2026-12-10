"""Reproducible BF16 LoRA SFT trainer, weight merger, and Hugging Face Hub uploader."""

from __future__ import annotations

import os

# Pin a single GPU and writable Triton cache before importing torch/trl.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")

import argparse
import json
from pathlib import Path
import random
import time

from datasets import Dataset
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from peft import LoraConfig
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.prompt_format import build_training_messages
from src.schemas import DatasetRecord

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_training_dataset(train_path: Path) -> Dataset:
    """Load canonical JSONL records and format with the single shared prompt serializer."""
    rows: list[dict[str, object]] = []
    for line in train_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = DatasetRecord.model_validate_json(line)
        rows.append({"messages": build_training_messages(record)})
    return Dataset.from_list(rows)


def train_and_merge(
    *,
    train_path: Path,
    output_dir: Path,
    base_model: str,
    epochs: float,
    learning_rate: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    seed: int,
    local_files_only: bool,
) -> Path:
    """Fine-tune BF16 LoRA on assistant JSON tokens only, merge weights, and save cleanly."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        local_files_only=local_files_only,
    )

    train_dataset = load_training_dataset(train_path)
    total_steps = max(1, int((len(train_dataset) * epochs) // (batch_size * grad_accum)))
    warmup_steps = max(1, int(round(0.05 * total_steps)))

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )

    sft_args = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        max_length=max_length,
        bf16=True,
        assistant_only_loss=True,
        seed=seed,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    runtime_sec = round(time.perf_counter() - t0, 2)

    adapter_dir = output_dir / "adapter"
    merged_dir = output_dir / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(adapter_dir)
    merged_model = trainer.model.merge_and_unload()
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    summary = {
        "base_model": base_model,
        "train_path": str(train_path),
        "num_rows": len(train_dataset),
        "epochs": epochs,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "seed": seed,
        "train_loss": round(float(train_result.training_loss), 5),
        "runtime_sec": runtime_sec,
        "merged_dir": str(merged_dir),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return merged_dir


def push_merged_to_hub(merged_dir: Path, repo_id: str, tag: str | None) -> None:
    """Upload merged BF16 weights + tokenizer to Hugging Face Hub and optionally tag."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    commit_msg = f"Upload merged org-policy-judge weights ({tag or 'main'})"
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_msg,
    )
    if tag:
        try:
            api.delete_tag(repo_id=repo_id, tag=tag, repo_type="model")
        except HfHubHTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                raise
        api.create_tag(repo_id=repo_id, tag=tag, repo_type="model")
    print(f"Uploaded {merged_dir} -> https://huggingface.co/{repo_id}" + (f" (tag: {tag})" if tag else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BF16 LoRA policy judge and merge weights.")
    parser.add_argument("--train-path", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/v0.1"))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Target HF repo_id (e.g. user/org-policy-judge-qwen3-4b)")
    parser.add_argument("--hub-tag", type=str, default=None, help="Optional git tag on HF Hub (e.g. v0.1)")
    parser.add_argument("--push-only", action="store_true", help="Skip training and push existing output_dir/merged")
    args = parser.parse_args()

    if args.push_only:
        merged_dir = args.output_dir / "merged"
        if not merged_dir.is_dir():
            raise FileNotFoundError(f"Merged checkpoint not found at {merged_dir}")
    else:
        merged_dir = train_and_merge(
            train_path=args.train_path,
            output_dir=args.output_dir,
            base_model=args.base_model,
            epochs=args.epochs,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            seed=args.seed,
            local_files_only=args.local_files_only,
        )

    if args.push_to_hub:
        push_merged_to_hub(merged_dir=merged_dir, repo_id=args.push_to_hub, tag=args.hub_tag)


if __name__ == "__main__":
    main()

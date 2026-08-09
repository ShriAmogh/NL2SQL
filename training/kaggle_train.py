import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import subprocess
import sys

def install_deps():
    print("Installing dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "trl", "peft", "bitsandbytes", "datasets", "transformers", "accelerate", "torchao"])

install_deps()

import torch
import shutil
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType

MODEL_ID = "Qwen/Qwen2.5-1.5B"
OUTPUT_DIR = Path("./lora_adapter")

def train_kaggle_lora(sft_jsonl_path: str = "train_sft.jsonl", epochs: int = 2):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading tokenizer & base model {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    device_map = {"": 0} if torch.cuda.is_available() else None

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True
    )

    import functools
    if hasattr(model, "forward") and isinstance(model.forward, functools.partial):
        model.forward = model.forward.func

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    print(f"Loading SFT dataset from {sft_jsonl_path}...")
    dataset = load_dataset("json", data_files=sft_jsonl_path, split="train")

    from trl import SFTConfig, SFTTrainer

    sft_config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        dataset_text_field="text",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported()
    )
    sft_config._n_gpu = 1  # Force single GPU execution to prevent DataParallel error

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        args=sft_config
    )

    print("🚀 Starting GPU LoRA Training on Kaggle...")
    trainer.train()

    print(f"Saving final adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    # Zip adapter folder for download
    shutil.make_archive("lora_adapter", 'zip', OUTPUT_DIR)
    print("✅ Training Complete! Zip file created: lora_adapter.zip")

if __name__ == "__main__":
    import glob
    
    sft_path = "train_sft.jsonl"
    if not os.path.exists(sft_path):
        # Search dynamically in Kaggle input directories
        found_files = glob.glob("/kaggle/input/**/train_sft.jsonl", recursive=True)
        if found_files:
            sft_path = found_files[0]
            print(f"Found SFT dataset at: {sft_path}")
        else:
            # Fallback path check
            sft_path = "/kaggle/input/train_sft/train_sft.jsonl"

    train_kaggle_lora(sft_path)

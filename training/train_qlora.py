import os
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer, SFTConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models" / "adapters" / "qlora_4bit"
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "train_sft.jsonl"

def train_qlora(epochs: int = 1, batch_size: int = 2):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading base model {MODEL_ID} for 4-bit QLoRA SFT training...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        bnb_4bit_use_double_quant=True
    ) if torch.cuda.is_available() else None

    device_map = "auto" if torch.cuda.is_available() else None

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True
    )

    if torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    dataset = load_dataset("json", data_files=str(DATASET_PATH), split="train")

    sft_config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="epoch",
        dataset_text_field="text",
        fp16=torch.cuda.is_available()
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        args=sft_config
    )

    print("Starting QLoRA 4-bit SFT Training...")
    trainer.train()

    print(f"Saving QLoRA 4-bit adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print("QLoRA training complete.")

if __name__ == "__main__":
    train_qlora()

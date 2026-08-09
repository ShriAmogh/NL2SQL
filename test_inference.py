import sys
from pathlib import Path

# Add project root to sys.path for importing local modules
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from database.sqlite_engine import SQLiteEngine

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B"
ADAPTER_PATH = ROOT_DIR / "models" / "adapters" / "lora_16bit"

def run_test_inference():
    if not ADAPTER_PATH.exists():
        print(f"Error: Adapter path not found at {ADAPTER_PATH}")
        print("Please check where your LoRA files are unzipped.")
        return

    # Check device: GPU (CUDA), Apple Silicon (MPS), or CPU
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
        
    print(f"Using device: {device}")
    print(f"Loading base model {BASE_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    
    # Load base model in 16-bit float for precision
    torch_dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch_dtype,
        trust_remote_code=True
    )
    
    print(f"Attaching LoRA adapter from {ADAPTER_PATH}...")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
    model = model.to(device)
    model.eval()

    # Define a test schema and question (Singer database example)
    test_schema = """CREATE TABLE singer (
  Singer_ID INTEGER PRIMARY KEY,
  Name TEXT,
  Country TEXT,
  Song_Name TEXT,
  Song_release_year TEXT,
  Age INTEGER,
  Is_male OTHERS
);"""
    test_question = "Find the names of singers who are older than 25, ordered by age descending."
    
    # Format the exact prompt used during SFT training
    prompt = f"### Schema:\n{test_schema}\n\n### Question:\n{test_question}\n\n### SQL:\n"
    
    print("\n" + "="*50)
    print("PROMPT FED TO MODEL:")
    print("="*50)
    print(prompt)
    
    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    print("Generating SQL query...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,  # Greedy decoding for deterministic queries
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id
        )
        
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated_sql = full_output[len(prompt):].strip() if full_output.startswith(prompt) else full_output
    
    print("\n" + "="*50)
    print("GENERATED SQL QUERY:")
    print("="*50)
    print(generated_sql)
    print("="*50)

if __name__ == "__main__":
    run_test_inference()

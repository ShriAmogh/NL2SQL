import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from evaluation.sql_validator import SQLValidator

class LoRAModelRunner:
    """Inference runner for LoRA / QLoRA fine-tuned adapters attached to Qwen2.5 base model."""

    def __init__(self, adapter_path: str | Path, base_model_id: str = "Qwen/Qwen2.5-1.5B"):
        self.adapter_path = Path(adapter_path)
        self.base_model_id = base_model_id
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        if not self.adapter_path.exists():
            raise FileNotFoundError(f"Adapter path does not exist: {self.adapter_path}")

        print(f"Loading base model {self.base_model_id} and adapter {self.adapter_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id, trust_remote_code=True)
        
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        self.device = device

        torch_dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )

        self.model = PeftModel.from_pretrained(base_model, str(self.adapter_path))
        self.model = self.model.to(self.device)
        self.model.eval()

    def generate_sql(self, question: str, schema: str) -> str:
        """Generates SQL query given schema and question using the fine-tuned adapter model."""
        prompt = f"### Schema:\n{schema}\n\n### Question:\n{question}\n\n### SQL:\n"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract response portion after prompt
        generated_part = full_output[len(prompt):].strip() if full_output.startswith(prompt) else full_output
        return SQLValidator.extract_sql_from_text(generated_part)

# NL2SQL Project — Fine-Tuning Challenges & Resolutions

This document outlines the fine-tuning specific challenges encountered during model adaptation and training on both local and Kaggle GPU environments.

---

### 1. TRL Library API Breaking Changes
* **Challenge**: Upgrading the Hugging Face `trl` library to version 0.12+ / 1.0+ introduced breaking parameter changes:
  * `max_seq_length` moved to `max_length` inside `SFTConfig` or directly to `SFTTrainer`.
  * `dataset_text_field` moved exclusively into `SFTConfig` instead of `SFTTrainer`.
  * Standard config initializations threw `TypeError` due to these unexpected keyword arguments.
* **Resolution**: Realigned SFT training scripts to place the text dataset field directly inside `SFTConfig` and passed clean configuration instances to the `SFTTrainer` class.

### 2. TRL Causal LM Loss Monkeypatching Bug
* **Challenge**: TRL's SFT Trainer attempts to hook the model's forward pass to chunk cross-entropy calculations. However, loading the model with `device_map="auto"` causes Hugging Face Accelerate to wrap `model.forward` in a `functools.partial` object, raising a crash:
  `AttributeError: 'functools.partial' object has no attribute '__func__'`
* **Resolution**: Bypassed Accelerate's partial forward wrapper by removing `device_map="auto"` and loading the model onto CUDA directly via `.to("cuda")`.

### 3. Multi-GPU Tensor Device Mismatch on Kaggle
* **Challenge**: Kaggle GPU sessions provision 2 Tesla T4 GPUs. By default, PyTorch `Trainer` detects both and wraps the causal model in `torch.nn.DataParallel`. This splits input batches across `cuda:0` and `cuda:1`, resulting in a mismatch crash:
  `RuntimeError: Expected all tensors to be on the same device, but got index is on cuda:1, different from other tensors on cuda:0`
* **Resolution**: Bypassed `DataParallel` by forcing single-GPU execution inside the trainer configurations:
  ```python
  sft_config._n_gpu = 1
  ```

### 4. Loss Inflation from Full Prompt Backpropagation
* **Challenge**: Standard causal LM fine-tuning computes cross-entropy loss over the entire input string (Schema + Question + SQL). This wastes model capacity learning to reproduce schema DDL text rather than focusing gradients on SQL syntax prediction.
* **Resolution**: Configured TRL's `DataCollatorForCompletionOnlyLM` with the template `response_template="### SQL:\n"`. This masks prompt tokens so gradient updates are computed strictly on generated SQL completion tokens.
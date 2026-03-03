# model/load_model.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

try:
    # Optional; only needed for true 4-bit
    from transformers import BitsAndBytesConfig
    _HAS_BNB_CFG = True
except Exception:
    BitsAndBytesConfig = None
    _HAS_BNB_CFG = False

try:
    from peft import PeftModel
    _HAS_PEFT = True
except Exception:
    PeftModel = None
    _HAS_PEFT = False


@dataclass
class LoadedModel:
    tokenizer: any
    model: any
    device: torch.device
    using_4bit: bool


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon (optional)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_codet5_with_adapter(
    base_model_name: str = "Salesforce/codet5p-220m",
    adapter_dir: str | Path = Path("model/step3_lora_adapter"),
    use_4bit: bool = True,
) -> LoadedModel:
    """
    Loads CodeT5+ base model + your QLoRA adapter.

    - Tries 4-bit quantization (bitsandbytes) if available.
    - Falls back to standard loading if 4-bit is not possible (common on Windows CPU).
    """
    adapter_dir = Path(adapter_dir)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter folder not found: {adapter_dir}")

    if not _HAS_PEFT:
        raise ImportError("peft is not installed. Run: pip install peft")

    device = _pick_device()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
    base_model_name,
    use_fast=False,
    trust_remote_code=True,
)

    using_4bit = False
    quant_config = None

    # Try 4-bit only if user requested, CUDA is present, and BitsAndBytesConfig is available
    if use_4bit and device.type == "cuda" and _HAS_BNB_CFG:
        try:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            using_4bit = True
        except Exception:
            quant_config = None
            using_4bit = False

    # Load base model
    if using_4bit:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            base_model_name,
            quantization_config=quant_config,
            device_map="auto",
        )
    else:
        # Safe fallback (works on Windows CPU)
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            base_model_name
        )
        base_model.to(device)

    # Attach adapter
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))

    # For inference
    model.eval()

    return LoadedModel(tokenizer=tokenizer, model=model, device=device, using_4bit=using_4bit)

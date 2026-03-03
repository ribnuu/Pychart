# model/generator.py
from __future__ import annotations

from dataclasses import dataclass
import torch

from model.load_model import load_codet5_with_adapter


@dataclass
class GenConfig:
    # Keep short to avoid repeating prompt / retrieved cases
    max_new_tokens: int = 220

    # Deterministic by default (better for a tutor output schema)
    num_beams: int = 1
    do_sample: bool = False

    # Only used if do_sample=True
    temperature: float = 0.2
    top_p: float = 0.95

    # Anti-ramble / anti-loop controls
    repetition_penalty: float = 1.12
    no_repeat_ngram_size: int = 4
    early_stopping: bool = True


class TutorGenerator:
    def __init__(
        self,
        base_model_name: str = "Salesforce/codet5p-220m",
        adapter_dir: str = "model/step3_lora_adapter",
        use_4bit: bool = True,
    ):
        self.loaded = load_codet5_with_adapter(
            base_model_name=base_model_name,
            adapter_dir=adapter_dir,
            use_4bit=use_4bit,
        )

    @torch.inference_mode()
    def generate_answer(self, prompt: str, cfg: GenConfig | None = None) -> str:
        if cfg is None:
            cfg = GenConfig()

        tok = self.loaded.tokenizer
        model = self.loaded.model
        device = self.loaded.device

        inputs = tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            # codet5p-220m can handle 1024 input tokens safely
            max_length=1024,
        )

        # Move tensors to device (cpu or cuda)
        for k in inputs:
            inputs[k] = inputs[k].to(device)

        # Build generation kwargs carefully
        gen_kwargs = dict(
            max_new_tokens=cfg.max_new_tokens,
            num_beams=cfg.num_beams,
            do_sample=cfg.do_sample,
            repetition_penalty=cfg.repetition_penalty,
            no_repeat_ngram_size=cfg.no_repeat_ngram_size,
            early_stopping=cfg.early_stopping,
        )

        # Only pass sampling params when sampling
        if cfg.do_sample:
            gen_kwargs["temperature"] = cfg.temperature
            gen_kwargs["top_p"] = cfg.top_p

        out_ids = model.generate(**inputs, **gen_kwargs)

        text = tok.decode(out_ids[0], skip_special_tokens=True).strip()
        return text

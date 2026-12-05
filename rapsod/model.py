"""Load a Whisper model + processor from a Hub id, a fine-tuned folder, or a LoRA adapter."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from rapsod.common import LANGUAGE


def load_model(name_or_path: str, device: str | None = None, dtype=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
    path = Path(name_or_path)

    if (path / "adapter_config.json").exists():  # LoRA adapter folder
        from peft import PeftModel

        base_id = json.loads((path / "adapter_config.json").read_text())["base_model_name_or_path"]
        model = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype)
        model = PeftModel.from_pretrained(model, str(path)).merge_and_unload()
        proc_src = str(path) if (path / "preprocessor_config.json").exists() else base_id
    else:
        model = WhisperForConditionalGeneration.from_pretrained(name_or_path, torch_dtype=dtype)
        proc_src = name_or_path

    processor = WhisperProcessor.from_pretrained(proc_src, language=LANGUAGE, task="transcribe")
    configure_generation(model)
    return model.to(device).eval(), processor, device


def configure_generation(model) -> None:
    gc = model.generation_config
    gc.language = LANGUAGE
    gc.task = "transcribe"
    gc.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if hasattr(model.config, "suppress_tokens"):
        model.config.suppress_tokens = []

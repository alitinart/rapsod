"""Shared helpers: text normalisation, manifests, audio loading."""
from __future__ import annotations

import csv
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
LANGUAGE = "albanian"  # Whisper language name (code "sq")
ROOT = Path(__file__).resolve().parent.parent


def _data_dir() -> Path:
    """Audio data can be large: keep it outside synced folders (OneDrive etc.).

    Priority: ASR_DATA_DIR env var > path in data_dir.txt > ./data
    """
    if os.environ.get("ASR_DATA_DIR"):
        return Path(os.environ["ASR_DATA_DIR"])
    cfg = ROOT / "data_dir.txt"
    if cfg.exists() and cfg.read_text(encoding="utf-8").strip():
        return Path(os.path.expandvars(cfg.read_text(encoding="utf-8").strip()))
    return ROOT / "data"


DATA_DIR = _data_dir()

# Albanian letters we must keep: ë, ç (plus the usual Latin alphabet).
_PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")


def clean_transcript(text: str) -> str:
    """Light cleanup for training targets: keep case, punctuation and diacritics."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return _SPACES.sub(" ", text).strip()


def normalize_for_wer(text: str) -> str:
    """Normalisation used only for scoring: lowercase, strip punctuation.

    Diacritics are deliberately KEPT - "është" vs "eshte" is a real error.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = _PUNCT.sub(" ", text)
    text = text.replace("_", " ")
    return _SPACES.sub(" ", text).strip()


def read_manifest(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    path = data_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run prepare_data.py first")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["audio"] = str((data_dir / r["audio"]).resolve())
        r["duration"] = float(r["duration"])
    return rows


def write_manifest(rows: list[dict], split: str, data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "text", "duration", "source"])
        w.writeheader()
        w.writerows(rows)


def load_audio(path: str) -> np.ndarray:
    """Load a 16 kHz mono wav produced by prepare_data.py."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio

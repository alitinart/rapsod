"""Convert raw Albanian speech data into 16 kHz wav files + CSV manifests.

Sources (use one or both):
  --cv-dir      An extracted Mozilla Common Voice Albanian ("sq") release.
                It contains train.tsv / dev.tsv / test.tsv and a clips/ folder.
  --custom-dir  Your own recordings: a folder with audio files and a
                metadata.csv with columns  file,text  (file relative to the folder).
                Use --custom-split to choose where they go (default: test, so
                your own recordings become an independent test set).

Output: data/train.csv, data/dev.csv, data/test.csv and data/audio/<source>/*.wav
"""
from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import soundfile as sf
from tqdm import tqdm

from rapsod.common import DATA_DIR, SAMPLE_RATE, clean_transcript, write_manifest

MAX_SECONDS = 30.0  # Whisper's input window
MIN_SECONDS = 0.5


def convert_one(job: tuple[str, str]) -> float | None:
    src, dst = job
    try:
        audio, _ = librosa.load(src, sr=SAMPLE_RATE, mono=True)
    except Exception as e:  # corrupt clip
        print(f"skip {src}: {e}")
        return None
    dur = len(audio) / SAMPLE_RATE
    if not (MIN_SECONDS <= dur <= MAX_SECONDS):
        return None
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, audio, SAMPLE_RATE, subtype="PCM_16")
    return dur


def run_jobs(items: list[dict], workers: int) -> list[dict]:
    """items: dicts with src, dst, text, source. Returns manifest rows."""
    todo = [(it["src"], it["dst"]) for it in items]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        durs = list(tqdm(ex.map(convert_one, todo, chunksize=16), total=len(todo)))
    for it, dur in zip(items, durs):
        if dur is None:
            continue
        rows.append(
            {
                "audio": str(Path(it["dst"]).relative_to(DATA_DIR)).replace("\\", "/"),
                "text": it["text"],
                "duration": f"{dur:.2f}",
                "source": it["source"],
            }
        )
    return rows


def _read_cv_tsv(tsv: Path) -> list[dict]:
    with open(tsv, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def common_voice_items(cv_dir: Path, use_validated: bool) -> dict[str, list[dict]]:
    # Accept either the language folder itself or a parent containing it.
    if not (cv_dir / "clips").exists():
        hits = [p.parent for p in cv_dir.rglob("clips") if p.is_dir()]
        if not hits:
            raise SystemExit(f"No clips/ folder found under {cv_dir}")
        cv_dir = hits[0]
    print(f"Common Voice folder: {cv_dir}")
    raw: dict[str, list[dict]] = {}
    for split in ("train", "dev", "test"):
        tsv = cv_dir / f"{split}.tsv"
        raw[split] = _read_cv_tsv(tsv) if tsv.exists() else []

    if use_validated and (cv_dir / "validated.tsv").exists():
        # Common Voice's official train split is tiny for small languages.
        # Train on every validated clip whose SENTENCE and SPEAKER are not in dev/test,
        # so the test set stays honest (no leakage of text or voices).
        held = raw["dev"] + raw["test"]
        held_sentences = {r["sentence"] for r in held}
        held_speakers = {r["client_id"] for r in held}
        raw["train"] = [
            r
            for r in _read_cv_tsv(cv_dir / "validated.tsv")
            if r["sentence"] not in held_sentences and r["client_id"] not in held_speakers
        ]

    out = {}
    for split, records in raw.items():
        items = []
        for r in records:
            text = clean_transcript(r.get("sentence") or "")
            if not text:
                continue
            stem = Path(r["path"]).stem
            items.append(
                {
                    "src": str(cv_dir / "clips" / r["path"]),
                    "dst": str(DATA_DIR / "audio" / "cv" / f"{stem}.wav"),
                    "text": text,
                    "source": "common_voice",
                }
            )
        out[split] = items
        print(f"  {split}: {len(items)} clips")
    return out


_SPS_KEEP_C = {"cila", "cili", "cilat", "cilin", "cilët", "cilit", "cilës", "cilave", "cilado", "cilido"}
_GREEK = re.compile(r"[Ͱ-Ͽ]")


def fix_gheg_spelling(text: str) -> str:
    """The Gheg Spontaneous Speech transcriber typed 'w' for 'ë' and 'C' for 'ç' (see its README)."""
    text = text.replace("w", "ë").replace("W", "Ë")

    def fix_word(m: re.Match) -> str:
        w = m.group(0)
        if w.lower() in _SPS_KEEP_C:  # sentence-initial "Cila" = "cila", a real c-word
            return w
        return w.replace("C", "ç")

    text = re.sub(r"\w*C\w*", fix_word, text)
    return re.sub(r"\[([^\]?]+)\]", r"\1", text)  # "[kush]" (uncertain word) -> "kush"


def spontaneous_speech_items(sps_dir: Path) -> dict[str, list[dict]]:
    """Mozilla Common Voice Spontaneous Speech release (e.g. Gheg Albanian, 'aln')."""
    tsvs = list(sps_dir.rglob("ss-corpus-*.tsv"))
    if not tsvs:
        raise SystemExit(f"No ss-corpus-*.tsv under {sps_dir}")
    tsv = tsvs[0]
    out: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    dropped = 0
    for r in _read_cv_tsv(tsv):
        split, text = r.get("split"), r.get("transcription") or ""
        if split not in out or not text.strip():
            continue
        if "[???]" in text or _GREEK.search(text):
            dropped += 1
            continue
        out[split].append(
            {
                "src": str(tsv.parent / "audios" / r["audio_file"]),
                "dst": str(DATA_DIR / "audio" / "gheg" / (Path(r["audio_file"]).stem + ".wav")),
                "text": clean_transcript(fix_gheg_spelling(text)),
                "source": "gheg_sps",
            }
        )
    print(f"Spontaneous Speech ({tsv.name}): " + ", ".join(f"{k} {len(v)}" for k, v in out.items())
          + f"  (dropped {dropped} with unclear/foreign text)")
    return out


def voxforge_items(vf_dir: Path) -> list[dict]:
    """VoxForge release: <session>/etc/prompts-original ("id text" per line) + <session>/wav/<id>.wav."""
    items = []
    for prompts in sorted(vf_dir.rglob("prompts-original")):
        session = prompts.parent.parent
        raw = prompts.read_bytes()
        try:
            text_all = raw.decode("utf-8")
        except UnicodeDecodeError:
            text_all = raw.decode("cp1252")
        for line in text_all.splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            uid, text = parts
            audio = next((p for p in (session / "wav" / f"{uid}.wav", session / "flac" / f"{uid}.flac") if p.exists()), None)
            if audio is None or not clean_transcript(text):
                continue
            items.append(
                {
                    "src": str(audio),
                    "dst": str(DATA_DIR / "audio" / "voxforge" / f"{session.name}_{uid}.wav"),
                    "text": clean_transcript(text),
                    "source": "voxforge",
                }
            )
    print(f"VoxForge: {len(items)} utterances from {len({Path(i['src']).parent.parent for i in items})} sessions")
    return items


def custom_items(custom_dir: Path) -> list[dict]:
    meta = custom_dir / "metadata.csv"
    if not meta.exists():
        raise SystemExit(f"{meta} missing (needs columns: file,text)")
    items = []
    with open(meta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text = clean_transcript(r["text"])
            if not text:
                continue
            items.append(
                {
                    "src": str(custom_dir / r["file"]),
                    "dst": str(DATA_DIR / "audio" / "custom" / (Path(r["file"]).stem + ".wav")),
                    "text": text,
                    "source": "custom",
                }
            )
    print(f"Custom recordings: {len(items)}")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-dir", type=Path)
    ap.add_argument("--sps-dir", type=Path,
                    help="Common Voice Spontaneous Speech release (Gheg 'aln') -> data/gheg_{train,dev,test}.csv")
    ap.add_argument("--voxforge-dir", type=Path, help="VoxForge sq release -> data/voxforge.csv (training only)")
    ap.add_argument("--custom-dir", type=Path)
    ap.add_argument("--custom-split", default="test", choices=["train", "dev", "test"])
    ap.add_argument(
        "--official-train-only",
        action="store_true",
        help="use only Common Voice's train.tsv (default: all validated clips not in dev/test)",
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if not (args.cv_dir or args.custom_dir or args.sps_dir or args.voxforge_dir):
        ap.error("give at least one of --cv-dir, --sps-dir, --voxforge-dir, --custom-dir")

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    if args.cv_dir:
        for k, v in common_voice_items(args.cv_dir, not args.official_train_only).items():
            splits[k].extend(v)
    if args.custom_dir:
        splits[args.custom_split].extend(custom_items(args.custom_dir))

    named = dict(splits)
    if args.sps_dir:  # Gheg kept in its own manifests so it can be reported separately
        for k, v in spontaneous_speech_items(args.sps_dir).items():
            named[f"gheg_{k}"] = v
    if args.voxforge_dir:
        named["voxforge"] = voxforge_items(args.voxforge_dir)

    for split, items in named.items():
        if not items:
            continue
        rows = run_jobs(items, args.workers)
        write_manifest(rows, split)
        hours = sum(float(r["duration"]) for r in rows) / 3600
        print(f"{split}: {len(rows)} utterances, {hours:.2f} h -> data/{split}.csv")


if __name__ == "__main__":
    main()

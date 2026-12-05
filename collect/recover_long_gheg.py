"""Recover Gheg Spontaneous Speech clips longer than Whisper's 30 s window.

prepare_data.py drops clips over 30 s. In the Gheg (aln) release that is ~2.8 h of TRAIN audio,
which is a lot when the whole Gheg train set is ~4 h. This script cuts each long clip at pauses
into <=20 s pieces, transcribes the pieces with Whisper, and matches each piece to the clip's own
human transcript (same matcher as harvest_parliament.py). Piece text comes from the human
transcript, never from Whisper.

  python -m collect.recover_long_gheg --sps-dir <albanian-asr-data>/raw/sps-corpus-5.0-...-aln \
      --asr-model <albanian-asr-data>/models/whisper-small-sq-v2/final
  python train.py --extra gheg_train --extra gheg_long ...
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import librosa
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import pipeline

from rapsod.common import DATA_DIR, SAMPLE_RATE, clean_transcript, write_manifest
from collect.harvest_parliament import TranscriptIndex, align_utterances, segment_by_pauses
from collect.prepare_data import _GREEK, MAX_SECONDS, fix_gheg_spelling


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sps-dir", type=Path, required=True)
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--split", default="train", help="only recover this split (dev/test stay untouched)")
    ap.add_argument("--max-cer", type=float, default=0.40,
                    help="looser than parliament: the text is known to belong to this clip")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    tsv = next(args.sps_dir.rglob("ss-corpus-*.tsv"))
    with open(tsv, encoding="utf-8") as f:
        records = [r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                   if r.get("split") == args.split and (r.get("transcription") or "").strip()
                   and float(r["duration_ms"]) / 1000 > MAX_SECONDS
                   and "[???]" not in r["transcription"] and not _GREEK.search(r["transcription"])]
    print(f"{len(records)} {args.split} clips over {MAX_SECONDS:.0f} s "
          f"({sum(float(r['duration_ms']) for r in records) / 3.6e6:.2f} h)")

    asr = pipeline("automatic-speech-recognition", model=args.asr_model, torch_dtype=torch.float16,
                   device=0 if torch.cuda.is_available() else -1)
    out_dir = DATA_DIR / "audio" / "gheg_long"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, total_s = [], 0.0
    for r in tqdm(records):
        audio, _ = librosa.load(str(tsv.parent / "audios" / r["audio_file"]), sr=SAMPLE_RATE, mono=True)
        total_s += len(audio) / SAMPLE_RATE
        text = clean_transcript(fix_gheg_spelling(r["transcription"]))
        pieces = segment_by_pauses(audio)
        outs = asr([{"raw": audio[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)], "sampling_rate": SAMPLE_RATE}
                    for s, e in pieces], batch_size=args.batch_size,
                   generate_kwargs={"language": "albanian", "task": "transcribe"})
        utts = [(s, e, o["text"].strip()) for (s, e), o in zip(pieces, outs) if o["text"].strip()]
        kept, _ = align_utterances(utts, TranscriptIndex(text), args.max_cer)
        stem = Path(r["audio_file"]).stem
        for k, (s, e, ref, _cer) in enumerate(kept):
            s0, e0 = max(0.0, s - 0.1), min(len(audio) / SAMPLE_RATE, e + 0.2)
            name = f"{stem}_{k:03d}.wav"
            sf.write(out_dir / name, audio[int(s0 * SAMPLE_RATE): int(e0 * SAMPLE_RATE)], SAMPLE_RATE,
                     subtype="PCM_16")
            rows.append({"audio": f"audio/gheg_long/{name}", "text": clean_transcript(ref),
                         "duration": f"{e0 - s0:.2f}", "source": "gheg_sps_long"})
    write_manifest(rows, "gheg_long")
    kept_h = sum(float(x["duration"]) for x in rows) / 3600
    print(f"data/gheg_long.csv: {len(rows)} pieces, {kept_h:.2f} h of {total_s / 3600:.2f} h")


if __name__ == "__main__":
    main()

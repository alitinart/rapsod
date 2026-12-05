"""Score a Whisper model on an Albanian test split (WER + CER).

Examples:
  python evaluate_model.py --model openai/whisper-small            # baseline
  python evaluate_model.py --model models/whisper-small-sq         # your fine-tune
  python evaluate_model.py --model openai/whisper-small --source custom   # only your own recordings

Writes results/<run>.json (metrics) and results/<run>_predictions.csv (every utterance),
which is what you use for error analysis and the README results table.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import jiwer
import torch
from tqdm import tqdm

from rapsod.common import ROOT, SAMPLE_RATE, load_audio, normalize_for_wer, read_manifest
from rapsod.model import load_model


def score(refs: list[str], hyps: list[str]) -> dict:
    refs_n = [normalize_for_wer(r) for r in refs]
    hyps_n = [normalize_for_wer(h) for h in hyps]
    keep = [i for i, r in enumerate(refs_n) if r]
    refs_n = [refs_n[i] for i in keep]
    hyps_n = [hyps_n[i] for i in keep]
    return {
        "wer": round(100 * jiwer.wer(refs_n, hyps_n), 2),
        "cer": round(100 * jiwer.cer(refs_n, hyps_n), 2),
        "wer_raw": round(100 * jiwer.wer([refs[i] for i in keep], [hyps[i] or "" for i in keep]), 2),
        "n_utterances": len(keep),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--split", default="test")
    ap.add_argument("--source", help="only rows from this source (common_voice / custom)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--limit", type=int, help="only the first N utterances (quick checks)")
    ap.add_argument("--name", help="run name for the results files")
    args = ap.parse_args()

    rows = read_manifest(args.split)
    if args.source:
        rows = [r for r in rows if r["source"] == args.source]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no utterances to evaluate")

    model, processor, device = load_model(args.model)
    print(f"Evaluating {args.model} on {len(rows)} utterances ({device})")

    hyps: list[str] = []
    t0 = time.time()
    for i in tqdm(range(0, len(rows), args.batch_size)):
        batch = rows[i : i + args.batch_size]
        audio = [load_audio(r["audio"]) for r in batch]
        feats = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        feats = feats.to(device, dtype=model.dtype)
        with torch.inference_mode():
            ids = model.generate(
                input_features=feats,
                language="albanian",
                task="transcribe",
                num_beams=args.num_beams,
                max_new_tokens=225,
            )
        hyps.extend(t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True))
    elapsed = time.time() - t0

    refs = [r["text"] for r in rows]
    metrics = score(refs, hyps)
    audio_s = sum(r["duration"] for r in rows)
    metrics.update(
        model=args.model,
        split=args.split,
        source=args.source or "all",
        num_beams=args.num_beams,
        audio_hours=round(audio_s / 3600, 3),
        real_time_factor=round(elapsed / audio_s, 4),
    )

    run = args.name or re.sub(r"[^\w.-]+", "_", f"{Path(args.model).name}_{args.split}_{args.source or 'all'}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{run}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / f"{run}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audio", "reference", "prediction", "utt_wer"])
        for r, h in zip(rows, hyps):
            rn, hn = normalize_for_wer(r["text"]), normalize_for_wer(h)
            uw = round(100 * jiwer.wer(rn, hn), 1) if rn else ""
            w.writerow([Path(r["audio"]).name, r["text"], h, uw])

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"-> results/{run}.json")


if __name__ == "__main__":
    main()

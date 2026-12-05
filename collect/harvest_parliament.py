"""Harvest Albanian training data from the Albanian Parliament (Kuvendi i Shqipërisë).

The parliament publishes VERBATIM transcripts ("procesverbal") of plenary sessions and committee
meetings through its public API, and streams every session on its official YouTube channel.
Transcripts are not time-aligned, so this script aligns them to the audio itself:

  list   Fetch every procesverbal from the API and every video from the channel, pair them by
         date + body (plenary / committee name)          -> data/parliament/pairs.json
  fetch  For the selected pairs: download the PDFs, extract + clean the text (speaker labels,
         stage directions, page headers removed), download 16 kHz audio
  align  Cut the audio at pauses, transcribe each piece with Whisper, locate it in the
         official transcript with fuzzy matching, and keep only clips where Whisper and the
         transcript agree (--max-cer). Clip text always comes from the OFFICIAL transcript.
                                                          -> data/parliament.csv
  all    list -> fetch -> align

Examples:
  python -m collect.harvest_parliament list
  python -m collect.harvest_parliament all --plenary-only --max-pairs 1 --max-audio-minutes 30   # quick test
  python -m collect.harvest_parliament all --max-pairs 40                                       # big run
  python train.py --extra parliament
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

from rapsod.common import DATA_DIR, SAMPLE_RATE, clean_transcript, normalize_for_wer, write_manifest

API = "https://kuvendiapi.azurewebsites.net/api"
PROCESVERBAL_TYPE = "cc439e41-586a-45b0-a005-a505f6a141a4"
CHANNEL = "https://www.youtube.com/channel/UC-lFCv9oCDYUbVi7GJa78FQ"  # "Kuvendi Shqipërisë" (official)
P_DIR = DATA_DIR / "parliament"
PAIRS = P_DIR / "pairs.json"
TEXT_DIR = P_DIR / "text"
RAW_DIR = P_DIR / "raw"
ALIGNED_DIR = P_DIR / "aligned"
CLIP_DIR = DATA_DIR / "audio" / "parliament"

MONTHS = {"janar": 1, "shkurt": 2, "mars": 3, "prill": 4, "maj": 5, "qershor": 6, "korrik": 7,
          "gusht": 8, "shtator": 9, "tetor": 10, "nëntor": 11, "nentor": 11, "dhjetor": 12}


# ------------------------------------------------------------------ helpers
def http_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def safe_url(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(p._replace(path=urllib.parse.quote(urllib.parse.unquote(p.path))))


def body_key(name: str) -> str:
    """Normalise a body name ('Seancë plenare', 'Komisioni për ...') for matching."""
    n = unicodedata.normalize("NFKD", name.lower())
    n = "".join(c for c in n if not unicodedata.combining(c))
    if "plenar" in n:
        return "plenary"
    words = [w for w in re.findall(r"[a-z]+", n) if w not in {"komisioni", "per", "dhe", "e", "te", "i", "se", "ne"}]
    return " ".join(words[:6])


def similar_bodies(a: str, b: str) -> bool:
    if a == "plenary" or b == "plenary":
        return a == b
    sa, sb = set(a.split()), set(b.split())
    return bool(sa and sb) and len(sa & sb) / min(len(sa), len(sb)) >= 0.6


def date_from_filename(name: str) -> str | None:
    m = re.search(r"(\d{1,2})[.\-/ ](\d{1,2})[.\-/ ]\s*(\d{4}|\d{2})(?!\d)", name)
    if not m:
        return None
    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    y = y + 2000 if y < 100 else y
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def date_from_title(title: str) -> str | None:
    m = re.search(r"(\d{1,2})\s+([A-Za-zëË]+)\s+(\d{4})", title)
    if m and m.group(2).lower() in MONTHS:
        return f"{int(m.group(3)):04d}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    return date_from_filename(title)


# ------------------------------------------------------------------ list
def list_pairs(args) -> None:
    P_DIR.mkdir(parents=True, exist_ok=True)
    docs, skip = [], 0
    while True:
        q = (f"{API}/dokumentet?$orderby=datekrijimi%20desc&$filter=tipdokumentid%20eq%20{PROCESVERBAL_TYPE}"
             f"&$expand=strukturedokumentet($expand=strukture($select=Emer))&$select=FileName,Url"
             f"&$top=500&$skip={skip}")
        page = http_json(q)
        docs += page
        if len(page) < 500:
            break
        skip += 500
    print(f"API: {len(docs)} procesverbal documents")

    import yt_dlp

    videos = []
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": "in_playlist", "source_address": "0.0.0.0",
                           "ignoreerrors": True}) as y:
        for tab in ("streams", "videos"):
            info = y.extract_info(f"{CHANNEL}/{tab}", download=False) or {}
            videos += [e for e in info.get("entries") or [] if e and e.get("id")]
    print(f"YouTube: {len(videos)} videos on the official channel")

    groups: dict[tuple[str, str], dict] = {}
    for d in docs:
        sds = d.get("StruktureDokumentet") or []
        body = (sds[0].get("Strukture") or {}).get("Emer", "") if sds else ""
        date = date_from_filename(d["FileName"])
        if not date or not body:
            continue
        g = groups.setdefault((date, body_key(body)), {"date": date, "body": body, "docs": [], "videos": []})
        g["docs"].append({"name": d["FileName"], "url": d["Url"]})
    unmatched = 0
    for v in videos:
        date = date_from_title(v.get("title") or "")
        if not date:
            unmatched += 1
            continue
        vb = body_key(v["title"])
        for (gd, gb), g in groups.items():
            if gd == date and similar_bodies(gb, vb):
                g["videos"].append({"id": v["id"], "title": v["title"], "duration": v.get("duration") or 0})
                break
        else:
            unmatched += 1
    pairs = sorted((g for g in groups.values() if g["videos"]), key=lambda g: g["date"], reverse=True)
    for g in pairs:
        g["key"] = re.sub(r"[^\w]+", "_", f"{g['date']}_{body_key(g['body'])}")[:80]
        g["kind"] = "plenary" if body_key(g["body"]) == "plenary" else "committee"
    PAIRS.write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    hours = lambda ps: sum(v["duration"] for p in ps for v in p["videos"]) / 3600
    pl = [p for p in pairs if p["kind"] == "plenary"]
    print(f"paired: {len(pairs)} sessions with transcript + video ({hours(pairs):.0f} h of video): "
          f"{len(pl)} plenary ({hours(pl):.0f} h), {len(pairs) - len(pl)} committee ({hours(pairs) - hours(pl):.0f} h)")
    print(f"videos without a transcript (yet): {unmatched + sum(1 for g in groups.values() if not g['videos'])}")


# ------------------------------------------------------------------ fetch
_HEADER = re.compile(r"^\s*(Kuvendi i Shqipërisë|LEGJISLATURA\b.*|KUVENDI\b.*|\d{1,4})\s*$", re.I)
_SPEAKER = re.compile(r"^\s*(?:[A-ZÇË][\wçëÇË'’\.]+\s+){1,4}[–—-]\s+")
_STAGE = re.compile(r"\([^()]{0,400}\)")


def pdf_to_clean_text(pdf_bytes: bytes) -> str:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    lines = []
    for page in reader.pages:
        for line in (page.extract_text() or "").splitlines():
            if _HEADER.match(line):
                continue
            lines.append(_SPEAKER.sub(" ", line))
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # hyphenated line breaks
    text = _STAGE.sub(" ", text)  # (Bie gongu.) (Zoti X flet pa mikrofon.)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", text).strip()


def selected_pairs(args) -> list[dict]:
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    if args.plenary_only:
        pairs = [p for p in pairs if p["kind"] == "plenary"]
    if args.since:
        pairs = [p for p in pairs if p["date"] >= args.since]
    if args.shortest_first:
        pairs.sort(key=lambda p: sum(v["duration"] for v in p["videos"]))
    return pairs[: args.max_pairs] if args.max_pairs else pairs


def fetch(args) -> None:
    from collect.harvest_youtube import ydl

    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for p in selected_pairs(args):
        if (ALIGNED_DIR / f"{p['key']}.csv").exists() and not args.redo:
            continue
        txt = TEXT_DIR / f"{p['key']}.txt"
        if not txt.exists():
            parts = []
            for d in p["docs"]:
                with urllib.request.urlopen(safe_url(d["url"]), timeout=120) as r:
                    data = r.read()
                if d["name"].lower().endswith(".pdf"):
                    parts.append(pdf_to_clean_text(data))
            txt.write_text("\n".join(parts), encoding="utf-8")
        words = len(txt.read_text(encoding="utf-8").split())
        todo = [v for v in p["videos"] if not (RAW_DIR / f"{v['id']}.wav").exists()]
        print(f"{p['key']}: transcript {words} words, {len(p['videos'])} video(s), {len(todo)} to download", flush=True)
        if todo:
            opts = {
                "format": "bestaudio/best",
                "outtmpl": str(RAW_DIR / "%(id)s.%(ext)s"),
                "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
                "postprocessor_args": {"extractaudio": ["-ar", str(SAMPLE_RATE), "-ac", "1"]},
                "quiet": True,
            }
            with ydl(opts) as y:
                y.download([f"https://www.youtube.com/watch?v={v['id']}" for v in todo])


# ------------------------------------------------------------------ align
class TranscriptIndex:
    """Normalised transcript string + mapping back to the original (cased, punctuated) words."""

    def __init__(self, text: str):
        self.orig, norm_words = [], []
        for w in text.split():
            n = normalize_for_wer(w)
            if n:
                self.orig.append(w)
                norm_words.append(n)
        self.starts, pos = [], 0
        for n in norm_words:
            self.starts.append(pos)
            pos += len(n) + 1
        self.norm = " ".join(norm_words)

    def word_at(self, char_pos: int) -> int:
        return max(0, bisect.bisect_right(self.starts, char_pos) - 1)

    def span_text(self, c0: int, c1: int) -> str:
        return " ".join(self.orig[self.word_at(c0) : self.word_at(max(c0, c1 - 1)) + 1])


def speech_regions(audio, top_db: float = 35.0, max_len: float = 20.0):
    """Non-silent regions (seconds), each at most max_len. Long regions are re-split at softer pauses."""
    import librosa

    out = []
    for a, b in librosa.effects.split(audio, top_db=top_db, frame_length=1024, hop_length=256):
        s, e = a / SAMPLE_RATE, b / SAMPLE_RATE
        if e - s <= max_len:
            out.append((s, e))
        elif top_db > 20:  # no pause found at this threshold: look for quieter dips
            out += [(s + x, s + y) for x, y in speech_regions(audio[a:b], top_db - 5, max_len)]
        else:  # continuous speech: hard cut (alignment CER check rejects clips with cut-off words)
            n = int((e - s) // max_len) + 1
            step = (e - s) / n
            out += [(s + i * step, s + (i + 1) * step) for i in range(n)]
    return out


def segment_by_pauses(audio, max_len: float = 20.0, max_gap: float = 0.8, min_len: float = 1.5):
    """Merge speech regions into utterances of <= max_len seconds, cutting at pauses."""
    utts, cur = [], None
    for s, e in speech_regions(audio, max_len=max_len):
        if cur and s - cur[1] <= max_gap and e - cur[0] <= max_len:
            cur = (cur[0], e)
        else:
            if cur:
                utts.append(cur)
            cur = (s, e)
    if cur:
        utts.append(cur)
    return [u for u in utts if u[1] - u[0] >= min_len]


def transcribe_by_pauses(asr, wav: Path, max_minutes: float | None, batch_size: int, block_s: int = 600):
    """Cut a long recording at pauses and transcribe each <=20 s piece -> [(start, end, text)].

    Segmentation does NOT use Whisper timestamps: a model fine-tuned without timestamp tokens
    (like ours) predicts them badly, which produced few, huge, unusable segments.
    """
    import soundfile as sf

    info = sf.info(str(wav))
    total = info.frames / info.samplerate
    if max_minutes:
        total = min(total, max_minutes * 60)
    # Save each transcribed block, so a crash or power cut only loses the block in progress.
    cache = wav.with_suffix(".utts.jsonl")
    done = {}
    if cache.exists() and not max_minutes:
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["b0"]] = [tuple(u) for u in rec["utts"]]
    utts = []
    for b0 in range(0, int(total), block_s):
        if b0 in done:
            utts += done[b0]
            continue
        frames = int(min(block_s, total - b0) * SAMPLE_RATE)
        audio, _ = sf.read(str(wav), start=int(b0 * SAMPLE_RATE), frames=frames, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        pieces = segment_by_pauses(audio)
        inputs = [{"raw": audio[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)], "sampling_rate": SAMPLE_RATE}
                  for s, e in pieces]
        outs = asr(inputs, batch_size=batch_size, generate_kwargs={"language": "albanian", "task": "transcribe"})
        block = [(b0 + s, b0 + e, o["text"].strip()) for (s, e), o in zip(pieces, outs) if o["text"].strip()]
        utts += block
        if not max_minutes:
            with open(cache, "a", encoding="utf-8") as f:
                f.write(json.dumps({"b0": b0, "utts": block}, ensure_ascii=False) + "\n")
        print(f"    transcribed {min(b0 + block_s, total) / 60:.0f}/{total / 60:.0f} min", flush=True)
    return utts


def align_utterances(utts, index: TranscriptIndex, max_cer: float):
    """Walk through the transcript in order, fuzzy-matching each Whisper utterance near a moving pointer."""
    import jiwer
    from rapidfuzz import fuzz

    ptr, misses, kept, rejected = 0, 0, [], []
    for s, e, hyp in utts:
        h = normalize_for_wer(hyp)
        if len(h) < 15:
            continue
        lo = max(0, ptr - 2000)
        hi = len(index.norm) if misses >= 15 else min(len(index.norm), ptr + 40000)
        if misses >= 15:
            lo = 0  # lost: search the whole transcript once
        al = fuzz.partial_ratio_alignment(h, index.norm[lo:hi])
        if al is None or al.score < 70:
            misses += 1
            rejected.append((s, e, hyp, "", 1.0))
            continue
        c0, c1 = lo + al.dest_start, lo + al.dest_end
        ref = index.span_text(c0, c1)
        cer = jiwer.cer(normalize_for_wer(ref), h)
        if cer <= max_cer:
            kept.append((s, e, ref, cer))
            ptr, misses = c1, 0
        else:
            rejected.append((s, e, hyp, ref, cer))
            misses += 1
    return kept, rejected


def align(args) -> None:
    import soundfile as sf
    import torch
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition",
        model=args.asr_model,
        torch_dtype=torch.float16,
        device=0 if torch.cuda.is_available() else -1,
    )
    ALIGNED_DIR.mkdir(parents=True, exist_ok=True)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    for p in selected_pairs(args):
        out_csv = ALIGNED_DIR / f"{p['key']}.csv"
        txt = TEXT_DIR / f"{p['key']}.txt"
        wavs = [RAW_DIR / f"{v['id']}.wav" for v in p["videos"]]
        if not txt.exists() or not all(w.exists() for w in wavs):
            continue
        if out_csv.exists():
            if not args.redo:
                continue
            with open(out_csv, newline="", encoding="utf-8") as fh:  # drop the old clips first
                for r in csv.DictReader(fh):
                    (DATA_DIR / r["audio"]).unlink(missing_ok=True)
        index = TranscriptIndex(txt.read_text(encoding="utf-8"))
        print(f"{p['key']}: aligning {len(wavs)} video(s) against {len(index.orig)} transcript words", flush=True)
        rows, report, total_s = [], [], 0.0
        for wav in wavs:
            utts = transcribe_by_pauses(asr, wav, args.max_audio_minutes, args.batch_size)
            kept, rejected = align_utterances(utts, index, args.max_cer)
            total_s += sum(u[1] - u[0] for u in utts)
            audio_info = sf.info(str(wav))
            for k, (s, e, ref, cer) in enumerate(kept):
                s0, e0 = max(0.0, s - 0.1), min(audio_info.duration, e + 0.2)
                clip, _ = sf.read(str(wav), start=int(s0 * SAMPLE_RATE), frames=int((e0 - s0) * SAMPLE_RATE),
                                  dtype="float32")
                name = f"{wav.stem}_{k:05d}.wav"
                sf.write(CLIP_DIR / name, clip, SAMPLE_RATE, subtype="PCM_16")
                rows.append({"audio": f"audio/parliament/{name}", "text": clean_transcript(ref),
                             "duration": f"{e0 - s0:.2f}", "source": f"parliament:{p['key']}"})
                report.append([name, f"{cer:.3f}", ref])
            report += [["REJECTED", f"{c:.3f}", f"WHISPER: {h} || TRANSCRIPT: {r}"] for _, _, h, r, c in rejected]
            if not args.keep_raw and not args.max_audio_minutes:
                wav.unlink()
                wav.with_suffix(".utts.jsonl").unlink(missing_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["audio", "text", "duration", "source"])
            w.writeheader()
            w.writerows(rows)
        with open(ALIGNED_DIR / f"{p['key']}_report.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["clip", "cer", "text"]] + report)
        kept_h = sum(float(r["duration"]) for r in rows) / 3600
        print(f"  -> kept {len(rows)} clips, {kept_h:.2f} h of {total_s / 3600:.2f} h speech "
              f"({100 * kept_h * 3600 / max(total_s, 1):.0f}%)", flush=True)
    merge_manifest()


def merge_manifest() -> None:
    rows = []
    for f in sorted(ALIGNED_DIR.glob("*.csv")):
        if f.name.endswith("_report.csv"):
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    write_manifest(rows, "parliament")
    print(f"data/parliament.csv: {len(rows)} clips, {sum(float(r['duration']) for r in rows) / 3600:.2f} h")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["list", "fetch", "align", "all"])
    ap.add_argument("--plenary-only", action="store_true")
    ap.add_argument("--since", help="only sessions on/after this date (YYYY-MM-DD)")
    ap.add_argument("--max-pairs", type=int, help="process at most N sessions")
    ap.add_argument("--shortest-first", action="store_true", help="start with the shortest sessions")
    ap.add_argument("--max-audio-minutes", type=float, help="only align the first N minutes (testing)")
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-cer", type=float, default=0.30)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--redo", action="store_true", help="re-align sessions that were already aligned")
    args = ap.parse_args()
    stages = ["list", "fetch", "align"] if args.stage == "all" else [args.stage]
    for st in stages:
        print(f"\n=== {st} ===")
        {"list": list_pairs, "fetch": fetch, "align": align}[st](args)


if __name__ == "__main__":
    main()

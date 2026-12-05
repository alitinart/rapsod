"""Harvest Albanian training data from YouTube videos that have HUMAN-MADE Albanian subtitles.

Pipeline (each stage is resumable; state lives in data/youtube/):

  search    Run Albanian search queries (+ any channels/playlists you give) with YouTube's
            "Subtitles/CC" filter, then inspect each video's metadata and keep only those with
            manually uploaded Albanian subtitles (auto-generated captions are rejected).
            Text check: the subtitle file must look like Albanian (stop-words, ë/ç).
  download  Download audio (16 kHz mono wav) + the Albanian .vtt for every accepted video.
  segment   Merge subtitle cues into <=25 s clips and cut the audio -> data/audio/youtube/.
  verify    Transcribe every clip with a strong Whisper model and compare against the subtitle.
            Clips whose character error rate is above --max-cer are dropped. This catches
            subtitle timing drift, paraphrased subtitles, and videos whose AUDIO is not Albanian
            (e.g. an English video with Albanian translation subs).
            Accepted clips -> data/youtube.csv (use with: python train.py --extra youtube)
  all       search -> download -> segment -> verify

Examples:
  python -m collect.harvest_youtube search --per-query 50
  python -m collect.harvest_youtube search --channel https://www.youtube.com/@SomeChannel/videos
  python -m collect.harvest_youtube all --max-videos 30 --cc-only

Please respect copyright: by default every license is accepted and recorded per video.
Use --cc-only to keep only Creative Commons videos if you plan to publish data or a model.
YouTube clips are only ever added to TRAINING data, never dev/test.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rapsod.common import DATA_DIR, SAMPLE_RATE, normalize_for_wer, write_manifest

YT_DIR = DATA_DIR / "youtube"
CANDIDATES = YT_DIR / "candidates.jsonl"  # every video inspected (accepted or not, with reason)
RAW_DIR = YT_DIR / "raw"
CLIP_DIR = DATA_DIR / "audio" / "youtube"
SEGMENTS = YT_DIR / "segments.csv"
SUBS_FILTER = "EgIoAQ%3D%3D"  # YouTube search filter: "Subtitles/CC"

DEFAULT_QUERIES = [
    "dokumentar shqip", "lajme shqip", "intervistë shqip", "podcast shqip", "bisedë shqip",
    "histori shqipëria", "kosova dokumentar", "emision shqip", "TEDx shqip", "fjalim shqip",
    "mësim shqip", "ligjëratë", "reportazh shqip", "film shkurtër shqip", "debat shqip",
    "kuzhina shqiptare", "shëndeti këshilla shqip", "teknologji shqip", "sport shqip intervistë",
    "libra shqip", "edukim shqip", "tregime shqip", "arkeologji shqipëri", "parlamenti shqiptar",
    "përralla shqip", "histori për fëmijë shqip", "vlog shqip", "udhëtim shqipëri", "receta shqip",
    "psikologji shqip", "motivim shqip", "biznes shqip", "ekonomia shqip", "shkencë shqip",
    "mjekësi shqip", "fe islame shqip ligjërata", "predikim shqip", "politikë shqip analizë",
    "gazetari shqip", "rrëfim jete shqip", "film dokumentar kosova", "luftë kosova dëshmi",
    "trashëgimi kulturore shqiptare", "gjuha shqipe mësim", "letërsi shqipe", "poezi shqip recitim",
    "teatër shqip", "humor shqip skeç", "lajmet e mbrëmjes", "intervistë ekskluzive",
    "maqedonia shqiptarët", "diaspora shqiptare", "studentë shqiptarë", "mësues shqip",
    # TEDx talks in Albanian: TED's volunteer translators often add human transcripts
    "TEDxTirana", "TEDxPrishtina", "TEDxKosovo", "TEDxBlloku", "TEDxTiranaSalon", "TEDxPrizren",
    "TEDxDurrës", "TEDxShkodër", "TEDxKorçë", "TEDxVlorë", "TEDxTetovo", "TEDxSkopje shqip",
]
ALBANIAN_LANG_CODES = ("sq", "sq-AL", "sq-XK", "sq-MK", "alb", "sqi")

# Frequent Albanian function words used to check that subtitle text really is Albanian.
SQ_STOPWORDS = set(
    "dhe është të në që një për me nga se ka do janë si por u ai ajo ne ju ata ato jam "
    "kjo ky këtë këtu atje edhe mund duhet nuk s'ka shumë më pas tani ishte kanë kemi keni "
    "unë ti saj tij tyre mos çfarë pse kur ku cili cila deri pra sepse vetëm gjithë".split()
)


def ydl(opts: dict):
    import yt_dlp

    # source_address forces IPv4: on some networks YouTube over IPv6 is 10-30x slower.
    base = {"quiet": True, "no_warnings": True, "ignoreerrors": True, "source_address": "0.0.0.0"}
    try:  # bundled ffmpeg so nothing has to be installed system-wide
        import imageio_ffmpeg

        base["ffmpeg_location"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    base.update(opts)
    return yt_dlp.YoutubeDL(base)


def albanian_sub_lang(info: dict) -> str | None:
    """Return the language key of a MANUAL Albanian subtitle track, or None."""
    subs = info.get("subtitles") or {}  # manual uploads only; auto ones live in automatic_captions
    for key in subs:
        if key in ALBANIAN_LANG_CODES or key.split("-")[0] in ("sq", "alb", "sqi"):
            return key
    return None


def looks_albanian(text: str) -> tuple[bool, float]:
    words = re.findall(r"[\w']+", text.lower())
    words = [w for w in words if not w.isdigit()]
    if len(words) < 30:
        return False, 0.0
    ratio = sum(w in SQ_STOPWORDS for w in words) / len(words)
    has_diacritics = ("ë" in text.lower()) or ("ç" in text.lower())
    return ratio >= 0.12 and has_diacritics, round(ratio, 3)


# ---------------------------------------------------------------- search
def load_candidates() -> dict[str, dict]:
    if not CANDIDATES.exists():
        return {}
    out = {}
    for line in CANDIDATES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d["status"] == "error":  # transient failure: retry on the next run
                out.pop(d["id"], None)
            else:
                out[d["id"]] = d
    return out


def append_candidate(d: dict) -> None:
    YT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CANDIDATES, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def fetch_text(url: str) -> str:
    import urllib.request

    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")


CHANNELS_FILE = Path(__file__).resolve().parent / "channels.txt"  # curated channels, one URL per line


def read_channels_file() -> list[str]:
    if not CHANNELS_FILE.exists():
        return []
    return [l.split("#")[0].strip() for l in CHANNELS_FILE.read_text(encoding="utf-8").splitlines()
            if l.split("#")[0].strip()]


def channel_videos_url(ch: str) -> str:
    if ch.startswith("@"):
        ch = f"https://www.youtube.com/{ch}"
    if "/playlist" in ch or ch.rstrip("/").endswith(("/videos", "/streams")):
        return ch
    return ch.rstrip("/") + "/videos"


def probe(args) -> None:
    """Sample the newest videos of candidate channels and report how many have MANUAL sq subtitles.

    Channels with hits are appended to channels.txt (and their sampled videos are logged as candidates,
    so nothing is inspected twice).
    """
    seen = load_candidates()
    channels = list(args.channel or [])
    if args.channels_from:
        channels += [l.split("#")[0].strip() for l in Path(args.channels_from).read_text(encoding="utf-8").splitlines()
                     if l.split("#")[0].strip()]
    known = set(read_channels_file())
    flat = ydl({"extract_flat": "in_playlist", "playlistend": args.probe_n})
    good = []
    for ch in channels:
        url = channel_videos_url(ch)
        try:
            listing = flat.extract_info(url, download=False) or {}
        except Exception as e:
            print(f"{ch}: listing failed ({e})")
            continue
        ids = [e["id"] for e in (listing.get("entries") or []) if e and e.get("id")]
        if not ids:
            print(f"{ch}: no videos found")
            continue
        recs = []
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            for rec in pool.map(lambda v: seen.get(v) or inspect_video(v, f"probe:{ch}", args), ids):
                if rec["id"] not in seen:
                    seen[rec["id"]] = rec
                    append_candidate(rec)
                recs.append(rec)
        hits = [r for r in recs if r["status"] == "accepted"]
        manual = [r for r in recs if r.get("sub_lang") or r["status"] == "accepted"]
        auto = sum(r.get("reason") == "only auto-generated sq captions" for r in recs)
        name = listing.get("channel") or listing.get("title") or ch
        print(f"{len(hits):>3}/{len(recs):<3} accepted | {auto:>3} auto-only | {name}  ({ch})", flush=True)
        if hits and url not in known:
            good.append((url, name, len(hits), len(recs)))
    if good:
        with open(CHANNELS_FILE, "a", encoding="utf-8") as f:
            for url, name, h, n in good:
                f.write(f"{url}  # {name}: {h}/{n} sampled videos had manual sq subs\n")
        print(f"\nadded {len(good)} channels to {CHANNELS_FILE.name}")


def search(args) -> None:
    seen = load_candidates()
    sources = []
    # Curated channels first (best yield), then search queries.
    for ch in read_channels_file() + list(args.channel or []):
        sources.append((f"channel:{ch}", channel_videos_url(ch)))
    queries = args.query or DEFAULT_QUERIES
    for q in queries:
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}&sp={SUBS_FILTER}"
        sources.append((f"search:{q}", url))

    def accepted_hours() -> float:
        return sum((d.get("duration") or 0) for d in seen.values() if d["status"] == "accepted") / 3600

    accepted = sum(1 for d in seen.values() if d["status"] == "accepted")
    print(f"{len(seen)} videos already inspected ({accepted} accepted, {accepted_hours():.1f} h)")

    # Channels that upload human Albanian subtitles tend to do it for many videos:
    # every accepted video's channel is queued for a full scan (channels first, they yield best).
    scanned = set()
    channel_queue = [] if args.no_expand else [
        d["channel_url"] for d in seen.values() if d["status"] == "accepted" and d.get("channel_url")
    ]
    flat_search = ydl({"extract_flat": "in_playlist", "playlistend": args.per_query})
    flat_channel = ydl({"extract_flat": "in_playlist", "playlistend": args.per_channel})

    def next_source():
        while channel_queue:
            ch = channel_queue.pop(0)
            if ch not in scanned:
                scanned.add(ch)
                return f"channel:{ch}", ch.rstrip("/") + "/videos", flat_channel
        while sources:
            label, url = sources.pop(0)
            if url not in scanned:
                scanned.add(url)
                return label, url, flat_channel if label.startswith("channel:") else flat_search
        return None

    while (src := next_source()) is not None:
        if args.target_hours and accepted_hours() >= args.target_hours:
            print(f"reached --target-hours {args.target_hours}")
            break
        label, url, flat = src
        try:
            listing = flat.extract_info(url, download=False) or {}
        except Exception as e:
            print(f"[{label}] failed: {e}")
            continue
        entries = [e for e in (listing.get("entries") or []) if e and e.get("id")]
        new = []
        for e in entries:
            if e["id"] in seen:
                continue
            d = e.get("duration")
            if d and not (args.min_duration <= d <= args.max_duration):  # cheap pre-filter
                rec = {"id": e["id"], "found_by": label, "title": e.get("title"), "duration": d,
                       "status": "rejected", "reason": "duration out of range"}
                seen[e["id"]] = rec
                append_candidate(rec)
            else:
                new.append(e["id"])
        print(f"[{label}] {len(entries)} results, {len(new)} new to inspect")
        stop = False
        # Channels are scanned in batches and abandoned after a batch with no hits:
        # subtitled videos are rare and clustered, a full 400-video scan rarely pays off.
        is_channel = label.startswith("channel:")
        batch = args.channel_batch if is_channel else len(new) or 1
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            for start in range(0, len(new), batch):
                hits = 0
                futures = [pool.submit(inspect_video, vid, label, args) for vid in new[start : start + batch]]
                for fut in as_completed(futures):
                    rec = fut.result()
                    seen[rec["id"]] = rec
                    append_candidate(rec)
                    if rec["status"] == "accepted":
                        accepted += 1
                        hits += 1
                        print(f"  + {rec['id']}  {rec.get('duration')}s  [{accepted_hours():.1f} h]  "
                              f"{(rec.get('title') or '')[:60]}", flush=True)
                        ch = rec.get("channel_url")
                        if ch and not args.no_expand and ch not in scanned and ch not in channel_queue:
                            channel_queue.append(ch)
                    stop = (args.max_videos and accepted >= args.max_videos) or (
                        args.target_hours and accepted_hours() >= args.target_hours)
                    if stop:
                        for f in futures:
                            f.cancel()
                        print("reached the --max-videos / --target-hours limit")
                        break
                if stop:
                    break
                if is_channel and hits == 0:
                    print(f"  (no hits in {start + batch} videos, leaving channel)", flush=True)
                    break
        if stop:
            break
    print(f"\naccepted videos: {accepted}  (~{accepted_hours():.1f} h of raw audio before filtering)")


def inspect_video(vid: str, label: str, args) -> dict:
    """Fetch full metadata for one video and decide whether its subtitles are usable."""
    rec = {"id": vid, "found_by": label}
    try:
        # Metadata only: skip the player-JS challenge (only needed for media URLs).
        opts = {"skip_download": True, "ignore_no_formats_error": True,
                "extractor_args": {"youtube": {"player_skip": ["js"]}}}
        info = ydl(opts).extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
    except Exception as e:
        info = None
        rec["error"] = str(e)[:200]
    if not info:
        return dict(rec, status="rejected", reason="unavailable")
    rec.update(
        title=info.get("title"),
        channel=info.get("channel"),
        channel_url=info.get("channel_url") or info.get("uploader_url"),
        duration=info.get("duration"),
        license=info.get("license") or "Standard YouTube License",
        audio_language=info.get("language"),
    )
    lang = albanian_sub_lang(info)
    if not lang:
        auto = any(k.startswith("sq") for k in (info.get("automatic_captions") or {}))
        return dict(rec, status="rejected", reason="only auto-generated sq captions" if auto else "no manual sq subtitles")
    if not (args.min_duration <= (info.get("duration") or 0) <= args.max_duration):
        return dict(rec, status="rejected", reason="duration out of range")
    if args.cc_only and "creative commons" not in rec["license"].lower():
        return dict(rec, status="rejected", reason="not creative commons")
    if rec["audio_language"] and not str(rec["audio_language"]).startswith("sq"):
        return dict(rec, status="rejected", reason=f"audio language is {rec['audio_language']}")
    vtt = next((f for f in info["subtitles"][lang] if f.get("ext") == "vtt"), None)
    text = ""
    if vtt:
        try:
            text = " ".join(c[2] for c in parse_vtt(fetch_text(vtt["url"])))
        except Exception as e:  # network hiccup: not stored as a final verdict
            return dict(rec, status="error", reason=str(e)[:200])
    ok, ratio = looks_albanian(text)
    return dict(rec, sub_lang=lang, stopword_ratio=ratio,
                status="accepted" if ok else "rejected", reason="" if ok else "subtitle text not Albanian")


# ---------------------------------------------------------------- download
def download(args) -> None:
    cands = [d for d in load_candidates().values() if d["status"] == "accepted"]
    if args.max_videos:
        cands = cands[: args.max_videos]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [d for d in cands if not (RAW_DIR / f"{d['id']}.wav").exists()]
    print(f"{len(cands)} accepted videos, {len(todo)} to download")
    if not todo:
        return
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(RAW_DIR / "%(id)s.%(ext)s"),
        "writesubtitles": True,
        "writeautomaticsub": False,
        "subtitleslangs": list(ALBANIAN_LANG_CODES) + ["sq.*"],
        "subtitlesformat": "vtt",
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "postprocessor_args": {"extractaudio": ["-ar", str(SAMPLE_RATE), "-ac", "1"]},
        "quiet": False,
        "noprogress": True,
    }
    with ydl(opts) as y:
        y.download([f"https://www.youtube.com/watch?v={d['id']}" for d in todo])


# ---------------------------------------------------------------- segment
_TS = re.compile(r"(\d+:)?(\d{1,2}):(\d{2})[.,](\d{3})")


def _secs(ts: str) -> float:
    m = _TS.match(ts.strip())
    h = int(m.group(1)[:-1]) if m.group(1) else 0
    return h * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000


def parse_vtt(text: str) -> list[tuple[float, float, str]]:
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [l for l in block.split("\n") if l.strip()]
        for i, line in enumerate(lines):
            if "-->" in line:
                a, b = line.split("-->")
                body = " ".join(lines[i + 1 :])
                body = re.sub(r"<[^>]+>", "", body)  # inline tags
                body = re.sub(r"\[[^\]]*\]|\([^)]*\)|♪", " ", body)  # [muzikë], (të qeshura), ♪
                body = re.sub(r"^\s*-\s*", "", body)
                body = re.sub(r"\s+", " ", body).strip()
                if body:
                    cues.append((_secs(a), _secs(b.split()[0]), body))
                break
    # drop exact repeats that some uploads contain
    out = []
    for c in cues:
        if not out or c[2] != out[-1][2]:
            out.append(c)
    return out


def merge_cues(cues, max_len=25.0, max_gap=1.0):
    segs, cur = [], None
    for s, e, t in cues:
        if cur and (s - cur[1] <= max_gap) and (e - cur[0] <= max_len):
            cur = (cur[0], e, cur[2] + " " + t)
        else:
            if cur:
                segs.append(cur)
            cur = (s, e, t)
    if cur:
        segs.append(cur)
    return [g for g in segs if 1.0 <= g[1] - g[0] <= 30.0 and len(g[2]) >= 5]


def segment(args) -> None:
    import soundfile as sf

    from rapsod.common import clean_transcript

    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in sorted(RAW_DIR.glob("*.wav")):
        vid = wav.stem
        vtts = sorted(RAW_DIR.glob(f"{vid}.*.vtt"))
        if not vtts:
            print(f"  {vid}: no subtitle file, skipped")
            continue
        cues = parse_vtt(vtts[0].read_text(encoding="utf-8", errors="replace"))
        audio, sr = sf.read(wav, dtype="float32")
        n = 0
        for k, (s, e, t) in enumerate(merge_cues(cues)):
            s, e = max(0.0, s - 0.15), e + 0.25  # small padding: subtitle timing is approximate
            clip = audio[int(s * sr) : int(e * sr)]
            if len(clip) < sr:
                continue
            name = f"{vid}_{k:04d}.wav"
            sf.write(CLIP_DIR / name, clip, sr, subtype="PCM_16")
            rows.append({"audio": f"audio/youtube/{name}", "text": clean_transcript(t),
                         "duration": f"{len(clip) / sr:.2f}", "source": f"youtube:{vid}"})
            n += 1
        print(f"  {vid}: {n} clips")
        if not args.keep_raw:
            wav.unlink()
    # merge with clips from earlier runs
    existing = []
    if SEGMENTS.exists():
        with open(SEGMENTS, newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    known = {r["audio"] for r in existing}
    allrows = existing + [r for r in rows if r["audio"] not in known]
    with open(SEGMENTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "text", "duration", "source"])
        w.writeheader()
        w.writerows(allrows)
    hours = sum(float(r["duration"]) for r in allrows) / 3600
    print(f"{len(allrows)} candidate clips ({hours:.2f} h) -> {SEGMENTS.relative_to(DATA_DIR.parent)}")


# ---------------------------------------------------------------- verify
def verify(args) -> None:
    import jiwer
    import torch
    from tqdm import tqdm

    from rapsod.common import load_audio
    from rapsod.model import load_model

    with open(SEGMENTS, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Reuse Whisper output from earlier runs, so a re-run only transcribes new clips.
    report = YT_DIR / "verify_report.csv"
    done = {}
    if report.exists() and not args.reverify:
        with open(report, newline="", encoding="utf-8") as f:
            done = {r["audio"]: r["whisper"] for r in csv.DictReader(f)}
    kept, rejected = [], []

    def judge(r, hyp):
        ref_n, hyp_n = normalize_for_wer(r["text"]), normalize_for_wer(hyp)
        cer = jiwer.cer(ref_n, hyp_n) if ref_n else 1.0
        r2 = dict(r, whisper=hyp.strip(), cer=f"{cer:.3f}")
        (kept if cer <= args.max_cer else rejected).append(r2)

    for r in rows:
        if r["audio"] in done:
            judge(r, done[r["audio"]])
    todo = [r for r in rows if r["audio"] not in done]
    print(f"{len(rows) - len(todo)} clips already transcribed, {len(todo)} new")
    model, processor, device = load_model(args.verify_model)
    print(f"verifying {len(todo)} clips with {args.verify_model} (max CER {args.max_cer})")
    for i in tqdm(range(0, len(todo), args.batch_size)):
        batch = todo[i : i + args.batch_size]
        audio = [load_audio(str(DATA_DIR / r["audio"])) for r in batch]
        feats = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = model.generate(input_features=feats.to(device, dtype=model.dtype),
                                 language="albanian", task="transcribe", max_new_tokens=225)
        for r, hyp in zip(batch, processor.batch_decode(ids, skip_special_tokens=True)):
            judge(r, hyp)

    write_manifest([{k: r[k] for k in ("audio", "text", "duration", "source")} for r in kept], "youtube")
    with open(YT_DIR / "verify_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "text", "whisper", "cer", "duration", "source"])
        w.writeheader()
        w.writerows(sorted(kept + rejected, key=lambda r: float(r["cer"])))
    kh = sum(float(r["duration"]) for r in kept) / 3600
    th = sum(float(r["duration"]) for r in rows) / 3600
    print(f"kept {len(kept)}/{len(rows)} clips ({kh:.2f} of {th:.2f} h) -> data/youtube.csv")
    print("inspect data/youtube/verify_report.csv to tune --max-cer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["probe", "search", "download", "segment", "verify", "all"])
    ap.add_argument("--channels-from", help="probe: text file with one channel URL/@handle per line")
    ap.add_argument("--probe-n", type=int, default=15, help="probe: newest videos sampled per channel")
    ap.add_argument("--query", action="append", help="search query (repeatable; default: built-in Albanian list)")
    ap.add_argument("--channel", action="append", help="channel/playlist URL to scan (repeatable)")
    ap.add_argument("--per-query", type=int, default=80, help="search results to inspect per query")
    ap.add_argument("--per-channel", type=int, default=400, help="videos to inspect per channel")
    ap.add_argument("--no-expand", action="store_true", help="don't scan channels of accepted videos")
    ap.add_argument("--channel-batch", type=int, default=30,
                    help="channel videos per batch; a channel is left after a batch with no hits")
    ap.add_argument("--target-hours", type=float,
                    help="stop searching at this many hours of accepted raw video (~70%% survives verify)")
    ap.add_argument("--skip-verify", action="store_true", help="'all' without the GPU verify stage")
    ap.add_argument("--max-videos", type=int, help="stop after this many accepted videos")
    ap.add_argument("--threads", type=int, default=8, help="videos inspected in parallel")
    ap.add_argument("--min-duration", type=int, default=60)
    ap.add_argument("--max-duration", type=int, default=3 * 3600)
    ap.add_argument("--cc-only", action="store_true", help="only Creative Commons licensed videos")
    ap.add_argument("--keep-raw", action="store_true", help="keep full-length wavs after segmenting")
    ap.add_argument("--verify-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--max-cer", type=float, default=0.35, help="max char error rate vs subtitle to keep a clip")
    ap.add_argument("--reverify", action="store_true", help="re-transcribe clips already in verify_report.csv")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    stages = ["search", "download", "segment", "verify"] if args.stage == "all" else [args.stage]
    if args.skip_verify and "verify" in stages and args.stage == "all":
        stages.remove("verify")
    for st in stages:
        print(f"\n=== {st} ===")
        {"probe": probe, "search": search, "download": download, "segment": segment, "verify": verify}[st](args)


if __name__ == "__main__":
    main()

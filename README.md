# Albanian Speech-to-Text (Whisper fine-tune)

Fine-tuning OpenAI Whisper for Albanian (shqip), with a data pipeline that harvests
**human-subtitled** Albanian YouTube videos and verifies audio–text alignment automatically.

## Results

| Model | Training data | CV test WER ↓ | CV test CER ↓ | Gheg test WER ↓ | Gheg test CER ↓ |
|---|---|---|---|---|---|
| whisper-small (zero-shot) | – | 92.7 | 34.4 | 98.8 | 55.3 |
| whisper-large-v3-turbo (zero-shot) | – | 62.7 | 20.9 | 91.4 | 47.8 |
| whisper-large-v3 (zero-shot) | – | 50.9 | 14.0 | 76.4 | 35.9 |
| whisper-small, round 1 | CV + Gheg + VoxForge (11.8 h) | 33.6 | 9.6 | 57.7 | 26.8 |
| whisper-small, round 2 | + verified YouTube (14.8 h) + Parliament (42.2 h) = 68.8 h | 22.2 | 6.1 | 49.5 | 21.8 |
| whisper-small, round 3 | + more YouTube (18.6 h), Parliament (220 h), long Gheg clips (1.8 h) = 252 h | **19.4** | **5.4** | **47.0** | **21.0** |

Scores use lowercase text without punctuation, keeping the Albanian diacritics (ë, ç): "eshte" for "është" counts as an error.

## Setup (Windows, RTX 3060 12 GB)

```powershell
python -m venv $env:USERPROFILE\.venvs\albanian-asr
& $env:USERPROFILE\.venvs\albanian-asr\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## 1. Data

### Common Voice (Albanian)
Since October 2025, Common Voice is distributed only through the
[Mozilla Data Collective](https://datacollective.mozillafoundation.org/). Create an account,
download the **Albanian (sq)** release, and extract it. Then:

```powershell
python prepare_data.py --cv-dir D:\datasets\cv-corpus-xx\sq
```

By default, training uses every validated clip whose sentence **and** speaker do not appear in dev/test.
This gives far more data than the official `train.tsv`, with no leakage into the test set.

### Gheg (Common Voice Spontaneous Speech, `aln`)
```powershell
python prepare_data.py --sps-dir D:\datasets\sps-corpus-5.0-aln     # -> gheg_train/dev/test
python recover_long_gheg.py --sps-dir D:\datasets\sps-corpus-5.0-aln --asr-model <fine-tuned model>
```
About 2.7 h of Gheg training clips are longer than Whisper's 30 s window. `recover_long_gheg.py`
cuts them at pauses and matches every piece to the clip's own human transcript. This recovers
1.8 h (`gheg_long.csv`), about 40% more Gheg training audio. Dev and test clips are not touched.

### Your own recordings (recommended independent test set)
Make a folder of recordings plus a `metadata.csv` with columns `file,text`:

```powershell
python prepare_data.py --cv-dir D:\datasets\cv\sq --custom-dir D:\my_recordings --custom-split test
```

### YouTube videos with human Albanian subtitles
```powershell
python harvest_youtube.py all --max-videos 30
```
| Stage | What it does |
|---|---|
| `search` | Runs Albanian queries with YouTube's "Subtitles/CC" filter. Keeps only videos that have a **manually uploaded** `sq` subtitle track; auto-generated captions are rejected. It also checks that the subtitle text is really Albanian (stop-word ratio, ë/ç). |
| `download` | Downloads 16 kHz mono audio and the `.vtt` subtitles (ffmpeg is bundled via `imageio-ffmpeg`). |
| `segment` | Merges subtitle cues into clips of at most 25 s and cuts the audio. |
| `verify` | Transcribes every clip with `whisper-large-v3-turbo` and drops clips whose CER against the subtitle is above `--max-cer`. This removes timing drift, paraphrased subtitles, and videos whose *audio* isn't Albanian. |

What a first test run found: about 1 in 10 search results qualifies. Most videos have only
auto-generated Albanian captions, and some have Albanian subtitles over French, English or German audio.
About 70% of the cut clips pass verification. The worst rejects are mostly Whisper hallucination
loops ("në në në…") rather than bad subtitles. Re-run `verify --verify-model <your fine-tuned model>`
later to recover some of them. Podcasts are long, so raise `--max-duration` (default 3 h) if needed.

Every stage can be resumed. Every video inspected is logged with its accept/reject reason in
`data/youtube/candidates.jsonl`. Check `data/youtube/verify_report.csv` to tune `--max-cer`.
You can also add channels you know have good subtitles: `--channel https://www.youtube.com/@Name/videos`.

YouTube clips are only ever used for **training**, never for dev or test.
**Licensing:** each video's license is recorded. Use `--cc-only` if you plan to publish the data or the model.

### Albanian Parliament (Kuvendi): verbatim transcripts + session video
The parliament publishes verbatim transcripts (*procesverbal*) of plenary sessions and committee
meetings through its public API, and streams every session on its official YouTube channel.
About **700 sessions (≈1,570 h of video)** have both.

```powershell
python harvest_parliament.py list                       # pair transcripts with videos
python harvest_parliament.py all --plenary-only --max-pairs 15
python harvest_parliament.py align --asr-model <your fine-tuned model>   # better yield
```
The transcripts aren't time-aligned, so `align` transcribes the audio with Whisper (with timestamps),
fuzzy-matches each piece of speech against the official transcript as it moves through it in order,
and keeps a clip only if the two agree (CER ≤ 0.30). **Clip text always comes from the official
transcript**, never from Whisper. Speaker labels, stage directions like "(Bie gongu.)" and page
headers are stripped before matching. In a first test with zero-shot Whisper, 53% of the speech
was kept. Using the fine-tuned model for alignment raises the yield, since most rejections are
Whisper mishearing Albanian.

Data note: audio is about 115 MB per hour (16 kHz wav). Raw audio is deleted after alignment.

## 2. Baseline
```powershell
python evaluate_model.py --model openai/whisper-small
python evaluate_model.py --model openai/whisper-medium --batch-size 8
```

## 3. Train
```powershell
python train.py                                     # whisper-small, full fine-tune
python train.py --extra youtube                     # + harvested YouTube clips
python train.py --model openai/whisper-medium --lora --batch-size 8 --grad-accum 2
tensorboard --logdir models
```

## 4. Evaluate and demo
```powershell
python evaluate_model.py --model models/whisper-small-sq/final
python app.py --model models/whisper-small-sq/final
```
`results/*_predictions.csv` lists every test utterance with its own WER, so you can do error analysis
on the hardest cases (dialect, names, numbers, noise).

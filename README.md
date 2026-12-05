# Rapsod

Rapsod is an Albanian speech-to-text model. It is OpenAI's Whisper small, fine-tuned on 252 hours of Albanian audio. The model is on Hugging Face as [alitinart/rapsod-small](https://huggingface.co/alitinart/rapsod-small).

Try it in your browser: [Rapsod demo](https://huggingface.co/spaces/alitinart/rapsod-small-demo). Record or upload Albanian speech and get a transcript.

I built it to learn how machine learning works, and to have a model of my own that others can use and improve.

## Results

WER is the share of words wrong, CER the share of characters wrong. Lower is better.

| Model | Common Voice WER | Common Voice CER | Gheg WER | Gheg CER |
|---|---|---|---|---|
| Whisper small | 92.7 | 34.4 | 98.8 | 55.3 |
| Whisper large-v3-turbo | 62.7 | 20.9 | 91.4 | 47.8 |
| Whisper large-v3 | 50.9 | 14.0 | 76.4 | 35.9 |
| Rapsod, round 1 (11.8 h) | 33.6 | 9.6 | 57.7 | 26.8 |
| Rapsod, round 2 (68.8 h) | 22.2 | 6.1 | 49.5 | 21.8 |
| Rapsod, round 3 (252 h) | **19.4** | **5.4** | **47.0** | **21.0** |

Scoring ignores case and punctuation but keeps ë and ç, so "eshte" for "është" is an error. The Whisper rows have no Albanian fine-tuning.

## Known problems

- Gheg and casual speech are weak. On one Prishtina speaker, about 74% of words were wrong.
- The Gheg test set has only 3 speakers.
- About 220 of the 252 hours are Parliament, so formal speech works best.

A test copy trained on 6 minutes of that speaker reading short lines. On the same speaker talking freely, errors fell from 73.6% to 59.6%. The other tests got about 1 point worse. It needs more speakers to know if this holds.

## Use it

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="alitinart/rapsod-small")
print(asr("clip.wav", generate_kwargs={"language": "albanian", "task": "transcribe"})["text"])
```

Or start the web demo:

```powershell
python app.py --model alitinart/rapsod-small
```

Add `--host <your PC's IP> --ssl-cert cert.pem --ssl-key key.pem` to use it from a phone. Phones only allow the microphone over HTTPS.

## Project layout

```
app.py              web demo
train.py            fine-tune Whisper
evaluate_model.py   score a model on a test set
rapsod/             shared code: text cleanup, audio, model loading
collect/            scripts that build the datasets
docs/               recording script for new speakers
results/            scores for every round
```

## Setup

Built on Windows 11, Python 3.10 and an RTX 3060 (12 GB).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Audio is stored in the folder named in `data_dir.txt`. Set `ASR_DATA_DIR` to use another one.

## Data

| Source | Hours |
|---|---|
| Albanian Parliament recordings and official transcripts | 220 |
| YouTube videos with human-made subtitles | 18.6 |
| Common Voice, Gheg Spontaneous Speech and VoxForge | 11.8 |
| Long Gheg clips cut at pauses | 1.8 |

Run the scripts from the repo root:

```powershell
python -m collect.prepare_data --cv-dir D:\datasets\cv-corpus-xx\sq --sps-dir D:\datasets\sps-corpus-5.0-aln
python -m collect.recover_long_gheg --sps-dir D:\datasets\sps-corpus-5.0-aln --asr-model path\to\model
python -m collect.harvest_youtube all --max-videos 30
python -m collect.harvest_parliament all --plenary-only --max-pairs 15
```

- **Common Voice** comes from the [Mozilla Data Collective](https://datacollective.mozillafoundation.org/). Clips whose speaker or sentence is in the test set are left out of training.
- **YouTube** uses only subtitles written by people. A clip is kept if Whisper large-v3-turbo's transcript is within 35% CER of the subtitle. This can also drop good dialect speech.
- **Parliament** transcripts have no timings. The audio is cut at pauses, transcribed, and matched to the transcript. A clip is kept at 30% CER or less, using the official text.
- **Your own recordings:** a folder with a `metadata.csv` (`file,text`), added with `--custom-dir`. `docs/casual_script.md` has lines to read in Prishtina speech.

## Train and test

```powershell
python train.py --run-name whisper-small-sq-v3 --extra gheg_train --extra gheg_dev --extra gheg_long --extra voxforge --extra youtube --extra parliament --train-on-dev-rest --max-steps 12000 --warmup-steps 500 --eval-steps 1000 --batch-size 16
python evaluate_model.py --model path\to\model --split test
python evaluate_model.py --model path\to\model --split gheg_test
```

Round 3 took about 6.5 hours to train and test. Add `--resume` to continue a run. Scores go to `results/`.

## Built with

PyTorch, Hugging Face Transformers, librosa, yt-dlp, FFmpeg, pypdf, RapidFuzz, jiwer and Gradio.

## License

The code and the model are released under the [Apache License 2.0](LICENSE).

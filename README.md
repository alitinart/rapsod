# Rapsod

Rapsod turns spoken Albanian into text. It is OpenAI's Whisper small model, fine-tuned on 252 hours of Albanian audio. This repo has the code to collect the data, train the model and test it.

I built Rapsod to learn how machine learning works and to make a model of my own that can be improved over time and used by people.

## Results

Lower is better. WER is the percentage of words the model gets wrong, and CER is the percentage of characters.

| Model | Training audio | Common Voice WER | Common Voice CER | Gheg WER | Gheg CER |
|---|---|---|---|---|---|
| Whisper small, not fine-tuned | none | 92.7 | 34.4 | 98.8 | 55.3 |
| Whisper large-v3-turbo, not fine-tuned | none | 62.7 | 20.9 | 91.4 | 47.8 |
| Whisper large-v3, not fine-tuned | none | 50.9 | 14.0 | 76.4 | 35.9 |
| Rapsod, round 1 | 11.8 h | 33.6 | 9.6 | 57.7 | 26.8 |
| Rapsod, round 2 | 68.8 h | 22.2 | 6.1 | 49.5 | 21.8 |
| Rapsod, round 3 | 252 h | 19.4 | 5.4 | 47.0 | 21.0 |

Scoring ignores capital letters and punctuation. Writing "eshte" for "është" counts as an error. The other Whisper models had no Albanian fine-tuning, so the table does not show how a fine-tuned larger model would do. Other people's Albanian models have not been tested here.

## Known problems

- Rapsod is weak on Gheg and casual speech. On recordings from one Prishtina speaker, it got about 74% of words wrong.
- The Gheg test set has only 3 speakers.
- About 220 of the 252 training hours come from Parliament, so the model knows formal speech best.
- It expects Albanian. English speech does not work.
- It does not give reliable timestamps.
- YouTube and Parliament clips were not checked for overlap with the test speakers or sentences.

A small experiment trained a copy of round 3 on 100 short lines (about 6 minutes) from that Prishtina speaker. Errors on 4 recordings of the same person talking freely fell from 73.6% to 59.6%. Errors rose by about 1 point on samples of the other tests: 18.2% to 19.2% on 300 Common Voice clips, and 47.3% to 48.2% on 150 Gheg clips. This is one voice and less than 2 minutes of free speech, so it needs testing with more people.

## Setup

The project was built on Windows 11 with Python 3.10 and an RTX 3060 (12 GB).

```powershell
python -m venv $env:USERPROFILE\.venvs\albanian-asr
& $env:USERPROFILE\.venvs\albanian-asr\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Data is stored in the folder named in `data_dir.txt`. Set the `ASR_DATA_DIR` environment variable to use a different one.

## Try it

The model is in a private Hugging Face repo for now. If you have a trained model folder, start the demo with:

```powershell
python app.py --model path\to\model
```

To use it from a phone on the same Wi-Fi, see the options at the top of `app.py`. Phones only allow the microphone over HTTPS.

## Training data

| Source | Hours used in round 3 |
|---|---|
| Albanian Parliament recordings and official transcripts | 220 |
| YouTube videos with human-made subtitles | 18.6 |
| Common Voice, Gheg Spontaneous Speech and VoxForge | 11.8 |
| Gheg clips cut from longer recordings | 1.8 |

### Common Voice

Download the Albanian release from the [Mozilla Data Collective](https://datacollective.mozillafoundation.org/), extract it, then run:

```powershell
python prepare_data.py --cv-dir D:\datasets\cv-corpus-xx\sq
```

Training leaves out any clip whose sentence or speaker appears in the dev or test set.

### Gheg

```powershell
python prepare_data.py --sps-dir D:\datasets\sps-corpus-5.0-aln
python recover_long_gheg.py --sps-dir D:\datasets\sps-corpus-5.0-aln --asr-model path\to\model
```

Whisper reads at most 30 seconds at a time. The second script cuts longer training clips at pauses and matches each piece to the clip's transcript.

### YouTube

```powershell
python harvest_youtube.py all --max-videos 30
```

This finds videos with Albanian subtitles uploaded by a person, cuts them into clips, then transcribes each clip with Whisper large-v3-turbo. A clip is kept if its character error rate against the subtitle is at most 35%. Auto-generated captions are rejected. This check can also reject good dialect speech that Whisper does not understand.

Each stage can be resumed. `candidates.jsonl` records each video's result, and its license when the video's details could be read.

### Parliament

```powershell
python harvest_parliament.py list
python harvest_parliament.py all --plenary-only --max-pairs 15
```

Transcripts have no timings. The script cuts the audio at pauses, transcribes each piece with Whisper, and looks for matching text in the official transcript. A clip is kept if the character error rate is at most 30%. Its text comes from the official transcript. Progress is saved every 10 minutes of audio.

### Your own recordings

Make a folder of recordings with a `metadata.csv` that has the columns `file,text`. This is a good way to test the model on new voices.

```powershell
python prepare_data.py --cv-dir D:\datasets\cv\sq --custom-dir D:\my_recordings --custom-split test
```

`casual_script.md` has lines and topics to record, written for Prishtina speech.

## Train

This is the round 3 setup:

```powershell
python train.py --run-name whisper-small-sq-v3 --extra gheg_train --extra gheg_dev --extra gheg_long --extra voxforge --extra youtube --extra parliament --train-on-dev-rest --max-steps 12000 --warmup-steps 500 --eval-steps 1000 --batch-size 16
```

Add `--resume` to continue from the last checkpoint. Training and the final tests took about 6.5 hours. `train.py` can also train larger models with LoRA (`--lora`), but these results do not use it.

## Test

```powershell
python evaluate_model.py --model path\to\model --split test
python evaluate_model.py --model path\to\model --split gheg_test
```

Scores are saved in `results/`. The matching `_predictions.csv` file lists each clip with its own score.

## Built with

PyTorch, Hugging Face Transformers, librosa, yt-dlp, FFmpeg, pypdf, RapidFuzz, jiwer and Gradio.

## License

No license has been chosen yet. The terms of the training sources have not been fully reviewed, and most of the YouTube videos inspected use YouTube's standard license. The model will stay private until that is done.

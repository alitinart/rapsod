"""Gradio demo: speak Albanian into the mic (or upload a file) and get a transcript.

  python app.py --model models/whisper-small-sq/final
  python app.py --model openai/whisper-small        # compare with the baseline

Phone on the same Wi-Fi (phones only allow the mic over HTTPS, so a certificate is needed):
  python app.py --model <model> --host <this PC's IP> --ssl-cert cert.pem --ssl-key key.pem
"""
from __future__ import annotations

import argparse
import threading

import gradio as gr
import librosa
import numpy as np
import torch

from rapsod.common import SAMPLE_RATE
from rapsod.model import load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/whisper-small-sq/final")
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--host", default="127.0.0.1", help="this PC's network IP lets other devices connect")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--http-port", type=int, help="also serve plain HTTP here (upload only on phones: no mic)")
    ap.add_argument("--ssl-cert")
    ap.add_argument("--ssl-key")
    args = ap.parse_args()

    model, processor, device = load_model(args.model)
    gpu = threading.Lock()  # the HTTP and HTTPS pages share one model

    def transcribe(audio):
        if audio is None:
            return ""
        sr, data = audio
        data = data.astype(np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        peak = np.abs(data).max()
        if peak > 1.0:
            data /= peak
        data = librosa.resample(data, orig_sr=sr, target_sr=SAMPLE_RATE)
        # Long audio: transcribe in 30 s windows.
        texts = []
        for start in range(0, len(data), 30 * SAMPLE_RATE):
            chunk = data[start : start + 30 * SAMPLE_RATE]
            feats = processor.feature_extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            with gpu, torch.inference_mode():
                ids = model.generate(
                    input_features=feats.to(device, dtype=model.dtype), language="albanian", task="transcribe"
                )
            texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return " ".join(texts)

    def build():
        with gr.Blocks(title="Rapsod") as demo:
            gr.Markdown(
                "# Rapsod\nAlbanian speech-to-text. Record or upload a clip, then press Transkripto.",
                elem_id="title",
            )
            with gr.Row(equal_height=True):
                audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Fol shqip")
                text = gr.Textbox(label="Teksti", lines=5, elem_id="out")
            with gr.Row():
                gr.ClearButton([audio, text], value="Pastro")
                run = gr.Button("Transkripto", variant="primary")
            run.click(transcribe, audio, text)
        return demo

    look = dict(
        theme=gr.themes.Base(
            primary_hue="blue", neutral_hue="slate", radius_size=gr.themes.sizes.radius_lg,
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        ),
        css=CSS,
    )
    if args.http_port:
        build().launch(server_name=args.host, server_port=args.http_port, prevent_thread_lock=True, **look)
    build().launch(
        share=args.share, server_name=args.host, server_port=args.port,
        ssl_certfile=args.ssl_cert, ssl_keyfile=args.ssl_key, ssl_verify=False, **look,
    )


CSS = """
footer { display: none !important; }
.gradio-container { max-width: 1040px !important; margin: 0 auto !important; padding-top: 36px !important; }
#title h1 { font-size: 46px; font-weight: 600; letter-spacing: -0.03em; margin: 0 0 4px; }
#title p { font-size: 17px; color: var(--body-text-color-subdued); margin: 0 0 8px; }
#out textarea { font-size: 21px !important; line-height: 1.5 !important; }
"""


if __name__ == "__main__":
    main()

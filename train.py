"""Fine-tune Whisper on Albanian.

Defaults are tuned for an RTX 3060 12 GB:
  python train.py                                   # whisper-small, full fine-tune
  python train.py --model openai/whisper-medium --lora --batch-size 8 --grad-accum 2
  python train.py --max-steps 20 --eval-steps 10    # quick smoke run

Checkpoints + TensorBoard logs go to models/<run-name>/ .
Watch training:  tensorboard --logdir models
"""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from rapsod.common import DATA_DIR, LANGUAGE, ROOT, SAMPLE_RATE, load_audio, normalize_for_wer, read_manifest
from rapsod.model import configure_generation


class SpeechDataset(Dataset):
    """Reads wavs lazily and computes log-mel features on the fly (no giant cache on disk)."""

    def __init__(self, rows, processor, augment: bool = False):
        self.rows = rows
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        audio = load_audio(r["audio"])
        if self.augment:
            audio = augment_audio(audio)
        feats = self.processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE).input_features[0]
        labels = self.processor.tokenizer(r["text"]).input_ids
        return {"input_features": feats, "labels": labels}


def augment_audio(audio: np.ndarray) -> np.ndarray:
    """Cheap augmentation that helps a lot when data is scarce."""
    if random.random() < 0.5:  # random gain
        audio = audio * random.uniform(0.6, 1.4)
    if random.random() < 0.3:  # light background noise
        audio = audio + np.random.randn(len(audio)).astype(np.float32) * random.uniform(0.001, 0.01)
    if random.random() < 0.3:  # speed perturbation
        import librosa

        audio = librosa.effects.time_stretch(audio, rate=random.uniform(0.9, 1.1))
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        label_feats = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_feats, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # The model prepends <|startoftranscript|> itself; drop it if the tokenizer added it.
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--run-name")
    ap.add_argument("--output-root", default=str(DATA_DIR / "models"),
                    help="where checkpoints go (keep the path short on Windows: 260-char limit)")
    ap.add_argument("--lora", action="store_true", help="train LoRA adapters instead of all weights")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, help="default: 1e-5 full fine-tune, 1e-3 LoRA")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--eval-limit", type=int, default=400, help="dev utterances scored during training")
    ap.add_argument("--extra", action="append", default=[],
                    help="extra training manifest, e.g. --extra youtube (data/youtube.csv)")
    ap.add_argument("--train-on-dev-rest", action="store_true",
                    help="train on the dev utterances beyond --eval-limit (test sets stay untouched)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint of this run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    run_name = args.run_name or f"{Path(args.model).name}-sq{'-lora' if args.lora else ''}"
    out_dir = Path(args.output_root) / run_name

    processor = WhisperProcessor.from_pretrained(args.model, language=LANGUAGE, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    configure_generation(model)
    model.config.use_cache = False  # required with gradient checkpointing

    if args.lora:
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=2 * args.lora_r,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            ),
        )
        model.print_trainable_parameters()
    lr = args.lr or (1e-3 if args.lora else 1e-5)

    train_rows = read_manifest("train")
    for extra in args.extra:
        rows = read_manifest(extra)
        print(f"+ {len(rows)} extra training utts from data/{extra}.csv")
        train_rows += rows
    dev_rows = read_manifest("dev")
    random.Random(args.seed).shuffle(dev_rows)
    dev_rows, dev_rest = dev_rows[: args.eval_limit], dev_rows[args.eval_limit :]
    if args.train_on_dev_rest:  # low-resource trick: the scored dev slice stays held out
        print(f"+ {len(dev_rest)} dev utts not used for scoring -> training")
        train_rows += dev_rest
    # Whisper's decoder takes at most 448 tokens; longer labels are mis-cut clips anyway.
    n_tok = [len(ids) for ids in processor.tokenizer([r["text"] for r in train_rows]).input_ids]
    too_long = sum(n > 440 for n in n_tok)
    if too_long:
        print(f"- dropping {too_long} training utts with > 440 label tokens")
        train_rows = [r for r, n in zip(train_rows, n_tok) if n <= 440]
    hours = sum(r["duration"] for r in train_rows) / 3600
    print(f"train: {len(train_rows)} utts ({hours:.2f} h) | dev (scored): {len(dev_rows)}")

    train_ds = SpeechDataset(train_rows, processor, augment=not args.no_augment)
    dev_ds = SpeechDataset(dev_rows, processor)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        pred_ids[pred_ids == -100] = processor.tokenizer.pad_token_id  # padding between eval batches
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = [normalize_for_wer(t) for t in processor.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [normalize_for_wer(t) for t in processor.batch_decode(label_ids, skip_special_tokens=True)]
        pairs = [(r, h) for r, h in zip(refs, hyps) if r]
        refs, hyps = [p[0] for p in pairs], [p[1] for p in pairs]
        return {"wer": 100 * jiwer.wer(refs, hyps), "cer": 100 * jiwer.cer(refs, hyps)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        lr_scheduler_type="linear",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        report_to=["tensorboard"],
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )
    # --resume continues from the newest checkpoint in the run folder (e.g. after a crash or shutdown).
    has_ckpt = any(out_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if (args.resume and has_ckpt) else None)

    final = out_dir / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    print(f"\nDone. Best model saved to {final}")
    print(f"Next: python evaluate_model.py --model {final.as_posix()}")


if __name__ == "__main__":
    main()

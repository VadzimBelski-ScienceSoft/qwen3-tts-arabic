#!/usr/bin/env python3
# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Inference for a finetuned Qwen3-TTS Arabic checkpoint.

The model is loaded from a local directory (e.g. output/checkpoint-epoch-N)
or directly from the Hugging Face Hub (e.g. vadimbelsky/qwen3-TTS-KSA).

Example:
    python infer.py \\
        --checkpoint vadimbelsky/qwen3-TTS-KSA \\
        --text "مرحباً، كيف حالك اليوم؟" \\
        --language arabic \\
        --output out.wav

    # Batch from a file (one utterance per line):
    python infer.py \\
        --checkpoint output/checkpoint-epoch-2 \\
        --text_file sentences.txt \\
        --output_dir outputs/
"""
import argparse
import os

# Trim the BOS audio artifact from generated talker codes at runtime.
# Import must happen before the model is instantiated.
import arabic_patch  # noqa: F401

import soundfile as sf
import torch
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with a finetuned Qwen3-TTS Arabic checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Local checkpoint directory or HF repo id (e.g. vadimbelsky/qwen3-TTS-KSA).")
    parser.add_argument("--text", type=str, default=None,
                        help="Single utterance to synthesise.")
    parser.add_argument("--text_file", type=str, default=None,
                        help="Path to a text file with one utterance per line.")
    parser.add_argument("--language", type=str, default="arabic",
                        help="Language tag registered in the checkpoint's codec_language_id.")
    parser.add_argument("--speaker", type=str, default="emirati_speaker",
                        help="Speaker name as saved in the checkpoint's config.")
    parser.add_argument("--output", type=str, default="output.wav",
                        help="Destination wav (single-text mode).")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Destination directory (batch mode). Overrides --output.")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device. Use 'cuda:0' on NVIDIA, 'mps' on Apple Silicon, 'cpu' otherwise.")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.9)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.text_file:
        with open(args.text_file) as f:
            texts = [line.strip() for line in f if line.strip()]
    elif args.text:
        texts = [args.text]
    else:
        raise ValueError("Provide either --text or --text_file.")

    # MPS doesn't yet support bf16 cleanly for all ops — fall back to fp32.
    dtype = torch.float32 if args.device == "mps" else torch.bfloat16

    print(f"Loading checkpoint: {args.checkpoint}")
    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.checkpoint,
        dtype=dtype,
        device_map=args.device,
        attn_implementation="sdpa",
    )
    print(f"  model_type:  {qwen3tts.model.tts_model_type}")
    print(f"  speakers:    {qwen3tts.get_supported_speakers()}")
    print(f"  languages:   {qwen3tts.get_supported_languages()}")

    if args.output_dir or len(texts) > 1:
        out_dir = args.output_dir or "outputs"
        os.makedirs(out_dir, exist_ok=True)
        output_paths = [os.path.join(out_dir, f"output_{i:04d}.wav") for i in range(len(texts))]
    else:
        output_paths = [args.output]

    print(f"Synthesising {len(texts)} utterance(s) as '{args.speaker}' in '{args.language}'...")
    wavs, sr = qwen3tts.generate_custom_voice(
        text=texts,
        speaker=args.speaker,
        language=args.language,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    for wav, path in zip(wavs, output_paths):
        sf.write(path, wav, sr)
        print(f"  saved: {path}  ({len(wav)/sr:.2f}s)")

    print("Done.")


if __name__ == "__main__":
    main()

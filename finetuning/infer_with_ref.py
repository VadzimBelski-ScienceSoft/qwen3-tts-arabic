#!/usr/bin/env python3
# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Inference with reference-audio voice cloning.

The finetuned checkpoint doesn't ship the speaker encoder (it's only
used during training), so we load the encoder from the upstream base
model, derive a speaker embedding from a reference utterance, and
temporarily swap it into the codec embedding slot the model uses for
the registered speaker name.

Example:
    python infer_with_ref.py \\
        --checkpoint vadimbelsky/qwen3-TTS-KSA \\
        --ref_audio  path/to/reference.wav \\
        --text       "مرحباً، صوتي الجديد." \\
        --language   arabic \\
        --output     out.wav
"""
import argparse

# Trim the BOS audio artifact from generated talker codes at runtime.
# Import must happen before the model is instantiated.
import arabic_patch  # noqa: F401

import librosa
import soundfile as sf
import torch
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

# Codec slot index reserved for the custom-voice speaker embedding.
# The finetune script writes the target speaker into this position.
SPEAKER_EMBED_SLOT = 3000


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with reference-audio voice cloning")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Local checkpoint directory or HF repo id.")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                        help="HF repo id (or local path) for the upstream base model that contains the speaker encoder.")
    parser.add_argument("--ref_audio", type=str, required=True,
                        help="Reference wav for the target voice.")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--language", type=str, default="arabic")
    parser.add_argument("--speaker", type=str, default="emirati_speaker",
                        help="Speaker name registered in the checkpoint config — used to route generation through SPEAKER_EMBED_SLOT.")
    parser.add_argument("--output", type=str, default="output.wav")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device. Use 'cuda:0' on NVIDIA, 'mps' on Apple Silicon, 'cpu' otherwise.")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.9)
    return parser.parse_args()


def extract_mel_from_audio(audio_path: str, device, dtype: torch.dtype) -> torch.Tensor:
    audio, sr = librosa.load(audio_path, sr=None, mono=True)
    if sr != 24000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=24000)
    mels = mel_spectrogram(
        torch.from_numpy(audio).unsqueeze(0).to(device).to(dtype),
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    ).transpose(1, 2)
    return mels


def main():
    args = parse_args()

    dtype = torch.float32 if args.device == "mps" else torch.bfloat16

    print(f"Loading finetuned checkpoint: {args.checkpoint}")
    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.checkpoint,
        dtype=dtype,
        device_map=args.device,
        attn_implementation="sdpa",
    )
    print(f"  languages: {qwen3tts.get_supported_languages()}")

    print(f"Loading speaker encoder from base model: {args.base_model}")
    base_model = Qwen3TTSModel.from_pretrained(
        args.base_model,
        dtype=dtype,
        device_map=args.device,
        attn_implementation="sdpa",
    )
    speaker_encoder = base_model.model.speaker_encoder

    print(f"Extracting speaker embedding from: {args.ref_audio}")
    ref_mel = extract_mel_from_audio(args.ref_audio, qwen3tts.device, dtype)
    with torch.no_grad():
        speaker_embedding = speaker_encoder(ref_mel)
    print(f"  embedding: shape={tuple(speaker_embedding.shape)}, norm={speaker_embedding.norm().item():.2f}")

    text_formatted = f"<|im_start|>assistant\n{args.text}<|im_end|>\n<|im_start|>assistant\n"
    tokenized = qwen3tts.processor(text=text_formatted, return_tensors="pt", padding=True)
    input_ids = [tokenized["input_ids"].to(qwen3tts.device)]

    codec_emb = qwen3tts.model.talker.model.codec_embedding
    original = codec_emb.weight[SPEAKER_EMBED_SLOT].clone()
    try:
        with torch.no_grad():
            codec_emb.weight[SPEAKER_EMBED_SLOT] = speaker_embedding[0].to(codec_emb.weight.dtype)

        talker_codes_list, _ = qwen3tts.model.generate(
            input_ids=input_ids,
            languages=[args.language.lower()],
            speakers=[args.speaker],
            non_streaming_mode=True,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

        wavs, sr = qwen3tts.model.speech_tokenizer.decode(
            [{"audio_codes": c} for c in talker_codes_list]
        )
        sf.write(args.output, wavs[0], sr)
        print(f"Saved: {args.output} ({len(wavs[0])/sr:.2f}s)")
    finally:
        with torch.no_grad():
            codec_emb.weight[SPEAKER_EMBED_SLOT] = original


if __name__ == "__main__":
    main()

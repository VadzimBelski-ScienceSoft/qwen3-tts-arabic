#!/usr/bin/env python3
# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Convert a NeMo-style manifest into Qwen3-TTS train_raw.jsonl.

Input manifest is a JSONL with one record per line. Common NeMo fields
recognised here:
    audio_filepath  -> remapped against --wav_root
    text / normalized_text
    duration        -> used for length filtering

Output JSONL has the fields expected by prepare_data.py:
    audio       -> resolved local wav path
    text        -> transcript
    ref_audio   -> path to a single reference utterance for the speaker
    language    -> optional, otherwise auto-detected by dataset.py

Example:
    python convert_dataset.py \\
        --input_manifest /path/to/train.json \\
        --wav_root        /path/to/wavs \\
        --ref_audio       /path/to/wavs/utt_0001_neutral.wav \\
        --output_jsonl    train_raw.jsonl
"""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_manifest", type=str, required=True,
                        help="Source NeMo-style JSONL.")
    parser.add_argument("--wav_root", type=str, required=True,
                        help="Directory containing the actual wav files.")
    parser.add_argument("--ref_audio", type=str, default=None,
                        help="Reference wav for the target speaker. If unset, the first valid wav is used.")
    parser.add_argument("--output_jsonl", type=str, default="train_raw.jsonl")
    parser.add_argument("--min_duration", type=float, default=1.0,
                        help="Skip samples shorter than this many seconds.")
    parser.add_argument("--max_duration", type=float, default=20.0,
                        help="Skip samples longer than this many seconds.")
    parser.add_argument("--language", type=str, default=None,
                        help="Optional explicit language tag ('arabic' or 'english'). Auto-detected from the text by default.")
    args = parser.parse_args()

    with open(args.input_manifest) as f:
        records = [json.loads(l) for l in f if l.strip()]

    ref_audio = args.ref_audio
    if ref_audio is None:
        for r in records:
            candidate = os.path.join(args.wav_root, os.path.basename(r["audio_filepath"]))
            if os.path.exists(candidate):
                ref_audio = candidate
                break
    if ref_audio is None:
        raise RuntimeError("Could not find a valid ref_audio. Pass --ref_audio explicitly.")
    print(f"Using ref_audio: {ref_audio}")

    skipped = 0
    out_lines = []
    for r in records:
        duration = r.get("duration")
        if duration is not None and (duration < args.min_duration or duration > args.max_duration):
            skipped += 1
            continue

        filename = os.path.basename(r["audio_filepath"])
        audio_path = os.path.join(args.wav_root, filename)
        if not os.path.exists(audio_path):
            skipped += 1
            continue

        text = r.get("normalized_text") or r.get("text", "")
        record = {"audio": audio_path, "text": text, "ref_audio": ref_audio}
        if args.language:
            record["language"] = args.language
        out_lines.append(json.dumps(record, ensure_ascii=False))

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    print(f"Wrote {len(out_lines)} samples to {args.output_jsonl} (skipped {skipped})")


if __name__ == "__main__":
    main()

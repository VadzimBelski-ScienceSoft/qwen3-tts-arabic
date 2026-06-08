#!/usr/bin/env bash
#
# End-to-end example launcher for Arabic Qwen3-TTS fine-tuning.
# Edit the paths in the "Paths" section to match your dataset, then run:
#     bash run_finetune.sh
#
# To continue training from the published Arabic checkpoint instead of
# the base model, set INIT_MODEL_PATH to vadimbelsky/qwen3-TTS-KSA.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Paths ────────────────────────────────────────────────────────────────────
WAVS_ROOT="/path/to/your/wavs"
INPUT_MANIFEST="/path/to/your/train.jsonl"   # NeMo-style manifest
REF_AUDIO=""                                  # Optional: explicit ref-audio wav

RAW_JSONL="train_raw.jsonl"
TRAIN_JSONL="train_with_codes.jsonl"
OUTPUT_DIR="output"

# ── Model & hyper-parameters ─────────────────────────────────────────────────
DEVICE="cuda:0"
TOKENIZER_MODEL_PATH="Qwen/Qwen3-TTS-Tokenizer-12Hz"

# Fine-tune from base:
INIT_MODEL_PATH="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
# Or continue training the published Arabic checkpoint:
# INIT_MODEL_PATH="vadimbelsky/qwen3-TTS-KSA"

SPEAKER_NAME="arabic_speaker"
BATCH_SIZE=2
LR=2e-6
EPOCHS=10

# ── 1) Convert manifest → train_raw.jsonl ────────────────────────────────────
REF_FLAG=()
if [[ -n "${REF_AUDIO}" ]]; then
  REF_FLAG=(--ref_audio "${REF_AUDIO}")
fi

echo "==> [1/3] Converting manifest to ${RAW_JSONL}"
python convert_dataset.py \
  --input_manifest "${INPUT_MANIFEST}" \
  --wav_root       "${WAVS_ROOT}" \
  "${REF_FLAG[@]}" \
  --output_jsonl   "${RAW_JSONL}"

# ── 2) Extract audio codes ───────────────────────────────────────────────────
echo "==> [2/3] Extracting audio codes (prepare_data.py)"
python prepare_data.py \
  --device               "${DEVICE}" \
  --tokenizer_model_path "${TOKENIZER_MODEL_PATH}" \
  --input_jsonl          "${RAW_JSONL}" \
  --output_jsonl         "${TRAIN_JSONL}"

# ── 3) Fine-tune ─────────────────────────────────────────────────────────────
echo "==> [3/3] Starting SFT"
python sft_12hz.py \
  --init_model_path   "${INIT_MODEL_PATH}" \
  --output_model_path "${OUTPUT_DIR}" \
  --train_jsonl       "${TRAIN_JSONL}" \
  --batch_size        "${BATCH_SIZE}" \
  --lr                "${LR}" \
  --num_epochs        "${EPOCHS}" \
  --speaker_name      "${SPEAKER_NAME}"

echo "==> Done. Checkpoints in ${OUTPUT_DIR}/"

#!/usr/bin/env bash
#
# Run SFT inside a tmux session so a disconnect doesn't kill training.
# Assumes train_with_codes.jsonl already exists (run convert_dataset.py +
# prepare_data.py first, e.g. via run_finetune.sh's first two steps).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Config ───────────────────────────────────────────────────────────────────
# Fine-tune from base:
INIT_MODEL_PATH="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
# Or continue training the published Arabic checkpoint:
# INIT_MODEL_PATH="vadimbelsky/qwen3-TTS-KSA"

TRAIN_JSONL="train_with_codes.jsonl"
OUTPUT_DIR="output"
SPEAKER_NAME="arabic_speaker"
LR=2e-6
EPOCHS=10
BATCH_SIZE=32
SESSION="qwen3-tts-train"

tmux kill-session -t "${SESSION}" 2>/dev/null || true
tmux new-session -d -s "${SESSION}" -x 220 -y 50

tmux send-keys -t "${SESSION}" "cd '${SCRIPT_DIR}'" Enter
tmux send-keys -t "${SESSION}" "
python sft_12hz.py \
  --init_model_path   '${INIT_MODEL_PATH}' \
  --output_model_path '${OUTPUT_DIR}' \
  --train_jsonl       '${TRAIN_JSONL}' \
  --batch_size        ${BATCH_SIZE} \
  --lr                ${LR} \
  --num_epochs        ${EPOCHS} \
  --speaker_name      '${SPEAKER_NAME}' \
  --use_wandb \
  2>&1 | tee train.log
" Enter

echo "Training launched in tmux session '${SESSION}'."
echo "  Attach: tmux attach -t ${SESSION}"
echo "  Logs:   tail -f ${SCRIPT_DIR}/train.log"

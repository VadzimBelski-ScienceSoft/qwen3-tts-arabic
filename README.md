# Qwen3-TTS Arabic Fine-Tuning

Clean fine-tuning recipe that extends [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) with first-class support for **Arabic** as a target language. Use it to:

- Fine-tune [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) on your own Arabic speech dataset, or
- Continue fine-tuning the published Arabic (Saudi) checkpoint [`vadimbelsky/qwen3-TTS-KSA`](https://huggingface.co/vadimbelsky/qwen3-TTS-KSA) on your own data / dialect.

Released under Apache 2.0, same license as the upstream model.

---

## What's Arabic-specific

Upstream Qwen3-TTS exposes a fixed set of codec language ids in `talker_config.codec_language_id` (English, Chinese, etc.) and routes generation through one of them. Arabic is not in that set, so the model has no way to condition on it at all. This repo adds it.

Three small surgical changes were enough to make Arabic train and generate reliably:

| File | Change | Why |
| --- | --- | --- |
| `finetuning/dataset.py` | Auto-detects Arabic via the `؀–ۿ` Unicode block. Resamples non-24 kHz reference audio. Emits a **4-token language-conditioned codec prefix** (`codec_think_id / think_bos / lang_id / think_eos`) instead of the upstream 3-token "nothink" prefix. Speaker slot moves from position 6 → 7; all subsequent positions shift by +1. | The language id has to be **inside the think block** so the talker actually attends to it. Without this, an unseen lang id is ignored and the model defaults to the closest training language. |
| `finetuning/sft_12hz.py` | Registers `"arabic"` in `talker_config.codec_language_id` at codec token **2072**. Warm-starts that token's codec embedding from the **mean of existing language embeddings** (warm start dramatically outperforms random init). Persists the new id into the saved `config.json` so checkpoints are self-contained. | Lets a single training run teach the model a brand-new language without disturbing the existing ones. |
| `qwen_tts/core/models/modeling_qwen3_tts.py` | Skips the first generated talker token (BOS) when decoding to audio. | The BOS token gets decoded by the codec tokenizer into a noticeable click/artifact at the start of every utterance. See `patches/skip_bos_in_decode.patch`. |

A runtime monkey-patch (`finetuning/arabic_patch.py`) applies the third change without modifying the installed `qwen-tts` package — see *Apply the BOS-skip patch* below.

---

## Repository layout

```
finetuning/
  dataset.py             # Arabic-aware dataset + collator
  sft_12hz.py            # SFT script (registers Arabic, warm-starts embedding)
  prepare_data.py        # Extracts audio codes from raw wavs
  convert_dataset.py     # Converts NeMo-style manifests → train_raw.jsonl
  infer.py               # Inference with a finetuned checkpoint
  infer_with_ref.py      # Inference + voice cloning from a reference wav
  arabic_patch.py        # Runtime monkey-patch (BOS-skip)
  run_finetune.sh        # End-to-end shell launcher
  train_tmux.sh          # Long-running SFT inside tmux
patches/
  skip_bos_in_decode.patch
examples/
  train_raw.example.jsonl
```

---

## Setup

Requires Python ≥ 3.10 and a CUDA-capable GPU for training. Inference also runs on Apple Silicon (MPS) and CPU.

```bash
git clone <your-fork-url> qwen3-tts-arabic
cd qwen3-tts-arabic

# Install with uv (recommended) or pip:
uv sync                                        # uv
# or
pip install -e .                               # pip
pip install -e ".[wandb]"                      # optional W&B logging
```

### Apply the BOS-skip patch

The third Arabic-specific change lives inside the installed `qwen-tts` package. You have two options — pick one.

**Option A — Runtime monkey-patch (recommended).** The inference scripts already do `import arabic_patch` at the top. No further action needed.

**Option B — Patch the installed package directly.** Useful if you want the fix to apply globally (e.g. for third-party serving stacks).

```bash
# Locate the installed file
QWEN_TTS_FILE=$(python -c "import qwen_tts.core.models.modeling_qwen3_tts as m; print(m.__file__)")
# Apply the patch
patch "${QWEN_TTS_FILE}" < patches/skip_bos_in_decode.patch
```

---

## Data format

Training input is a JSONL with one record per line:

```jsonl
{"audio":"./data/utt_0001.wav","text":"مرحباً، كيف حالك؟","ref_audio":"./data/ref.wav"}
{"audio":"./data/utt_0002.wav","text":"السلام عليكم.","ref_audio":"./data/ref.wav"}
{"audio":"./data/utt_0003.wav","text":"Mixed-language samples are fine too.","ref_audio":"./data/ref.wav","language":"english"}
```

Fields:

- `audio` — path to the target training wav (any sample rate; will be resampled to 24 kHz).
- `text` — transcript.
- `ref_audio` — reference utterance from the target speaker. **Use the same `ref_audio` across the whole dataset** for stability.
- `language` *(optional)* — `arabic` or `english`. Auto-detected from the text if omitted (Arabic = any character in the `؀–ۿ` block).

If you already have a NeMo-style manifest (`audio_filepath` / `text` / `duration`), convert it with:

```bash
python finetuning/convert_dataset.py \
  --input_manifest /path/to/train.jsonl \
  --wav_root        /path/to/wavs \
  --ref_audio       /path/to/wavs/utt_0001.wav \
  --output_jsonl    finetuning/train_raw.jsonl
```

Then extract audio codes once:

```bash
python finetuning/prepare_data.py \
  --device               cuda:0 \
  --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \
  --input_jsonl          finetuning/train_raw.jsonl \
  --output_jsonl         finetuning/train_with_codes.jsonl
```

---

## Fine-tune from the base model

This is the path used to produce the published Arabic checkpoint. It will register Arabic and warm-start its codec embedding before the first step.

```bash
cd finetuning
python sft_12hz.py \
  --init_model_path   Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --output_model_path output \
  --train_jsonl       train_with_codes.jsonl \
  --batch_size        2 \
  --lr                2e-6 \
  --num_epochs        10 \
  --speaker_name      arabic_speaker
```

Checkpoints land in `output/checkpoint-epoch-{0..N}/`. The first log line confirms warm-start:

```
Arabic language embedding warm-started at codec token 2072
```

Add `--use_wandb` for Weights & Biases logging.

For an end-to-end launcher (convert → extract codes → train) edit the paths in `finetuning/run_finetune.sh` and run it. For long jobs, `finetuning/train_tmux.sh` runs SFT inside a tmux session.

---

## Continue fine-tuning the published Arabic checkpoint

To pick up where [`vadimbelsky/qwen3-TTS-KSA`](https://huggingface.co/vadimbelsky/qwen3-TTS-KSA) left off — for example to fine-tune on a different Arabic dialect, a new speaker, or just more data — point `--init_model_path` at the HF repo id:

```bash
cd finetuning
python sft_12hz.py \
  --init_model_path   vadimbelsky/qwen3-TTS-KSA \
  --output_model_path output \
  --train_jsonl       train_with_codes.jsonl \
  --batch_size        2 \
  --lr                5e-7 \
  --num_epochs        5 \
  --speaker_name      my_arabic_speaker
```

The script detects that `"arabic"` is already present in the loaded config and **skips the warm-start step**, printing instead:

```
Arabic already registered at codec token 2072 — skipping warm-start.
```

Tips when continuing training:

- Use a smaller learning rate (e.g. `5e-7` or `1e-6`) — the model is already converged for Arabic and aggressive updates undo that.
- Use a *new* `--speaker_name` if you're targeting a different voice. The script saves the trained speaker embedding into codec slot 3000 and tags the new name in `talker_config.spk_id`.
- Keep `ref_audio` identical across your dataset for the cleanest speaker conditioning.

---

## Inference

### Standard inference (speaker registered in the checkpoint)

```bash
cd finetuning
python infer.py \
  --checkpoint vadimbelsky/qwen3-TTS-KSA \
  --text       "مرحباً، كيف حالك اليوم؟" \
  --language   arabic \
  --speaker    emirati_speaker \
  --output     out.wav
```

Batch from a file (one utterance per line):

```bash
python infer.py \
  --checkpoint output/checkpoint-epoch-9 \
  --text_file  sentences.txt \
  --output_dir outputs/
```

On Apple Silicon use `--device mps`; on CPU use `--device cpu` (float32 is forced in both cases).

### Reference-audio voice cloning

The finetuned checkpoint doesn't include the speaker encoder — it's only needed during training. `infer_with_ref.py` loads the encoder from the upstream base model, derives a speaker embedding from a reference wav, and swaps it into the codec slot the model uses for the registered speaker.

```bash
python infer_with_ref.py \
  --checkpoint vadimbelsky/qwen3-TTS-KSA \
  --base_model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --ref_audio  /path/to/voice_sample.wav \
  --text       "النص الذي تريد توليده بصوت مختلف." \
  --language   arabic \
  --output     cloned.wav
```

---

## How the language conditioning works (one paragraph)

Internally, every utterance is built as two parallel channels: a text channel and a codec channel. The codec channel begins with a small prefix that tells the talker *what kind of generation to do*. Upstream uses a 3-token "auto" prefix (`nothink / think_bos / think_eos`). Arabic uses a 4-token "thinking" prefix (`think / think_bos / lang_id / think_eos`) where `lang_id = 2072` is the new codec token reserved for Arabic and warm-started from the mean of the existing language embeddings. That shifts the speaker-embedding slot from position 6 to position 7, which is the only reason the position offsets in `dataset.py` and the speaker injection in `sft_12hz.py` differ from upstream.

---

## Acknowledgements

- Upstream model and original fine-tuning recipe: [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Alibaba Qwen team (Apache 2.0).
- Published Arabic checkpoint: [`vadimbelsky/qwen3-TTS-KSA`](https://huggingface.co/vadimbelsky/qwen3-TTS-KSA) — fine-tuned from `Qwen/Qwen3-TTS-12Hz-1.7B-Base` using this recipe.

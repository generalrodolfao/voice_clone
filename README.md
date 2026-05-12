# Voice Cloning with OmniVoice

Zero-shot voice cloning using [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice). Provide a short reference audio clip (3–10s) and generate speech in that voice from any text.

## Features

- **Web UI** (`app.py`) — Gradio interface with voice cache: save voices once, reuse them instantly
- **CLI** (`clone.py`) — single-command voice cloning from the terminal
- Auto-transcription via Whisper when reference text is not provided
- Apple Silicon (MPS), CUDA, and CPU support

## Requirements

```bash
pip install omnivoice gradio soundfile torch
```

## Usage

### Web UI

```bash
python app.py
# Open http://localhost:8001
```

1. **Tab 1 — Save a Voice**: upload a reference audio, give it a name, click Save
2. **Tab 2 — Generate**: pick a saved voice, type your text, click Generate

### CLI

```bash
python clone.py \
  --text "Hello, this is a cloned voice." \
  --ref_audio path/to/reference.wav \
  --output result.wav
```

| Argument | Required | Description |
|---|---|---|
| `--text` | Yes | Text to synthesize |
| `--ref_audio` | Yes | Reference audio file (3–10s) |
| `--ref_text` | No | Transcript of the reference (auto if omitted) |
| `--output` | No | Output file path (default: `output.wav`) |
| `--device` | No | `cuda:0`, `mps`, or `cpu` |

## Model

Uses `k2-fsa/OmniVoice` from Hugging Face. Downloaded automatically on first run.

## Notes

- `voice_cache/` stores saved voice profiles locally and is excluded from version control
- Output audio is 24 kHz mono WAV

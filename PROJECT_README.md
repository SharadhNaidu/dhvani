# Dhvani — Kannada Zero-Shot TTS with Dialect Cloning

A Kannada text-to-speech system that clones regional dialects using zero-shot voice cloning. Built by fine-tuning [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) with LoRA on the Kannada subset of [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r).

## What It Does

- Converts Kannada text to natural speech
- Clones the voice and dialect of a reference speaker
- Supports 13 Karnataka districts/dialects: Mysore, Bangalore Urban, Bangalore Rural, Shimoga, Kolar, Tumkur, Chitradurga, Davanagere, Chikkaballapur, Bidar, Chamarajanagar, Udupi, Mandya
- Works with any Kannada reference audio (zero-shot)

## Architecture

```
Base Model:  IndicF5 (F5-TTS with DiT backbone, 337M params)
Fine-tuning: LoRA (r=16, alpha=32) on attention + FFN layers
             5M trainable params (1.47% of total)
Training:    3,500 steps on 8,000 curated Kannada clips (18.86 hours)
Vocoder:     Vocos (24kHz, frozen)
Output:      24kHz mono WAV
```

## Quick Start

### Generate with a district dialect

```bash
cd /workspace/dhvani
conda activate kannada_tts

python kannada_tts/scripts/infer.py \
  --text "ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ?" \
  --district Mysore \
  --output kannada_tts/outputs/mysore_hello.wav
```

### Generate with a custom reference voice

```bash
python kannada_tts/scripts/infer.py \
  --text "ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಎಲ್ಲಾ ಜಿಲ್ಲೆಗಳಲ್ಲಿ ವಿಭಿನ್ನ ಉಪಭಾಷೆಗಳನ್ನು ಮಾತನಾಡಲಾಗುತ್ತದೆ." \
  --reference_audio path/to/your/reference.wav \
  --reference_text "ಉಲ್ಲೇಖ ಆಡಿಯೋದ ಪಠ್ಯ" \
  --output kannada_tts/outputs/custom_voice.wav
```

### Generate dialect samples across all districts

```bash
python kannada_tts/scripts/generate_dialects.py
python kannada_tts/scripts/generate_dialects.py --districts "Mysore,Bidar,Udupi"
```

### Run the Gradio demo

```bash
python kannada_tts/scripts/demo.py
# Opens at http://localhost:7860
```

## Available Districts

| District | Region | Training Clips |
|----------|--------|---------------|
| Shimoga | Central-West | 1,671 |
| Kolar | South-East | 1,183 |
| Tumkur | Central | 1,096 |
| Chitradurga | Central | 952 |
| Davanagere | Central | 913 |
| Chikkaballapur | South-East | 652 |
| Bidar | North | 552 |
| Bangalore Rural | South | 393 |
| Mysore | South | 160 |
| Bangalore Urban | South | 153 |
| Chamarajanagar | South | 136 |
| Udupi | Coastal | 90 |
| Mandya | South | 49 |

## Training Details

- **Dataset**: 8,000 clips from IndicVoices-R Kannada (18.86 hours, 361 speakers)
- **Filters**: Duration 3-15s, SNR >= 35dB, C50 >= 35dB, CER < 0.15
- **Training**: 3,500 steps, batch size 4, grad accumulation 8 (effective BS 32)
- **Optimizer**: AdamW8bit, LR 7.5e-5, cosine schedule with 100-step warmup
- **LoRA targets**: to_q, to_k, to_v, to_out.0, ff.ff.0.0, ff.ff.2 (all 22 DiT blocks)
- **Best validation loss**: 0.5858 (step 3500)
- **Training time**: ~2.5 hours on A100 MIG 3g.20gb
- **VRAM usage**: 7.1 GB peak

## File Structure

```
kannada_tts/
├── scripts/
│   ├── infer.py                  # Main inference script (CLI)
│   ├── demo.py                   # Gradio web demo
│   ├── train.py                  # Training script (chunked, resumable)
│   ├── dataset.py                # Dataset class for training
│   ├── generate_dialects.py      # Batch dialect sample generation
│   ├── generate_finetuned.py     # Single test generation
│   ├── generate_baseline.py      # Pre-training baseline generation
│   ├── build_training_data.py    # Data curation pipeline
│   ├── build_report.py           # Generation report builder
│   ├── model_analysis.txt        # DiT architecture notes
│   └── part{1-5}_summary.txt     # Per-part build summaries
├── data/
│   ├── audio/                    # 8,000 training WAVs (24kHz)
│   ├── reference_clips/          # 361 reference clips (one per speaker)
│   ├── metadata.jsonl            # Full metadata
│   ├── train_split.jsonl         # Training split (7,174 samples)
│   └── val_split.jsonl           # Validation split (826 samples)
├── checkpoints/
│   ├── best_lora/                # Best LoRA adapter (20MB)
│   ├── chunk_step_3500/          # Final checkpoint with optimizer state
│   ├── training_metrics.jsonl    # Per-step training metrics
│   └── training_report.txt       # Training summary
├── outputs/
│   ├── dialects/                 # 39 dialect samples (13 districts x 3 sentences)
│   ├── baseline_kannada.wav      # Pre-training baseline
│   ├── finetuned_kannada_test.wav # Post-training test
│   └── generation_report.txt     # Dialect generation report
└── PROJECT_README.md             # This file
```

## Requirements

```
Python 3.10
torch==2.1.2+cu118
torchaudio==2.1.2+cu118
f5-tts==0.1.0
peft==0.12.0
bitsandbytes==0.43.3
safetensors==0.4.5
huggingface-hub==0.25.2
gradio==6.12.0
```

Also requires: `ffmpeg` (installed via conda-forge)

## Limitations

- **Single language**: Only Kannada is supported (the LoRA is Kannada-specific; base IndicF5 supports other Indic languages)
- **Dialect quality varies**: Districts with fewer training clips (Mandya: 49, Udupi: 90) produce less representative dialect cloning than well-represented districts (Shimoga: 1,671)
- **Reference audio quality matters**: Clean, 3-15 second reference clips with clear speech work best
- **No prosody control**: Intonation follows the reference speaker's style; no explicit control over speed, pitch, or emotion
- **CFM inference speed**: Real-time factor ~1.0x (not real-time streaming)

## Future Work

- Extend to other Indic languages using the same pipeline
- Multi-speaker fine-tuning with speaker embeddings
- Prosody and emotion control
- Streaming inference for real-time applications
- Larger training dataset (full IndicVoices-R has 256K Kannada samples)
- Quantization for faster inference on consumer GPUs

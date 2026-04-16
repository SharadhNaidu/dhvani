import os
import sys
import gc
import json
import time
import argparse
from pathlib import Path

import torch
import torchaudio
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from peft import PeftModel

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")

PROJECT_ROOT = Path("/workspace/dhvani/kannada_tts")
LORA_PATH = PROJECT_ROOT / "checkpoints" / "best_lora"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.jsonl"
REF_CLIPS_DIR = PROJECT_ROOT / "data" / "reference_clips"


def load_metadata():
    samples = []
    with open(METADATA_PATH) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def find_best_speaker_for_district(metadata, district):
    district_samples = [s for s in metadata if s["district"].lower() == district.lower()]
    if not district_samples:
        available = sorted(set(s["district"] for s in metadata))
        print(f"District '{district}' not found. Available: {', '.join(available)}", flush=True)
        return None, None, None

    speaker_counts = {}
    for s in district_samples:
        sid = s["speaker_id"]
        speaker_counts[sid] = speaker_counts.get(sid, 0) + 1

    best_speaker = max(speaker_counts, key=speaker_counts.get)
    ref_path = REF_CLIPS_DIR / f"ref_{best_speaker}.wav"
    if not ref_path.exists():
        for sid in sorted(speaker_counts, key=speaker_counts.get, reverse=True):
            candidate = REF_CLIPS_DIR / f"ref_{sid}.wav"
            if candidate.exists():
                best_speaker = sid
                ref_path = candidate
                break

    speaker_samples = [s for s in district_samples if s["speaker_id"] == best_speaker]
    best_sample = max(speaker_samples, key=lambda s: s.get("original_snr", 0))
    ref_text = best_sample["text"]

    return str(ref_path), ref_text, best_speaker


def load_model(device):
    from f5_tts.model import DiT, CFM
    from f5_tts.model.utils import get_tokenizer
    from f5_tts.infer.utils_infer import load_vocoder

    vocab_path = hf_hub_download("ai4bharat/IndicF5", "checkpoints/vocab.txt")
    vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")

    cfm_model = CFM(
        transformer=DiT(
            dim=1024, depth=22, heads=16, ff_mult=2,
            text_dim=512, conv_layers=4, text_num_embeds=vocab_size, mel_dim=100,
        ),
        mel_spec_kwargs=dict(
            n_fft=1024, hop_length=256, win_length=1024,
            n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos",
        ),
        vocab_char_map=vocab_char_map,
    )

    safetensors_path = hf_hub_download("ai4bharat/IndicF5", "model.safetensors")
    full_state_dict = load_file(safetensors_path, device="cpu")

    ema_keys = {
        k.replace("ema_model._orig_mod.", ""): v
        for k, v in full_state_dict.items()
        if k.startswith("ema_model._orig_mod.")
    }
    cfm_model.load_state_dict(ema_keys, strict=False)

    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device="cpu")
    vocoder_keys = {
        k.replace("vocoder._orig_mod.", ""): v
        for k, v in full_state_dict.items()
        if k.startswith("vocoder._orig_mod.")
    }
    if vocoder_keys:
        vocoder.load_state_dict(vocoder_keys, strict=False)

    del full_state_dict, ema_keys
    gc.collect()

    cfm_model.transformer = PeftModel.from_pretrained(
        cfm_model.transformer, str(LORA_PATH), is_trainable=False,
    )
    cfm_model.transformer = cfm_model.transformer.merge_and_unload()

    cfm_model = cfm_model.to(device).eval()
    vocoder = vocoder.to(device)

    return cfm_model, vocoder


def generate(cfm_model, vocoder, text, ref_audio_path, ref_text, output_path, device):
    from f5_tts.infer.utils_infer import preprocess_ref_audio_text, infer_process

    ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(ref_audio_path, ref_text)

    t0 = time.time()
    audio_result, sr, _ = infer_process(
        ref_audio_processed, ref_text_processed, text,
        cfm_model, vocoder, device=device,
    )
    gen_time = time.time() - t0

    audio_tensor = torch.tensor(audio_result).unsqueeze(0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), audio_tensor, sr)

    duration = len(audio_result) / sr
    rtf = duration / gen_time if gen_time > 0 else 0

    return {
        "output_path": str(output_path),
        "duration": round(duration, 2),
        "gen_time": round(gen_time, 2),
        "rtf": round(rtf, 2),
        "sr": sr,
        "size_kb": round(Path(output_path).stat().st_size / 1024, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Kannada TTS inference with dialect cloning")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--reference_audio", type=str, default=None)
    parser.add_argument("--reference_text", type=str, default=None)
    parser.add_argument("--district", type=str, default=None)
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "outputs" / "output.wav"))
    args = parser.parse_args()

    if args.reference_audio is None and args.district is None:
        print("ERROR: Provide either --reference_audio or --district", flush=True)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = load_metadata()

    if args.district and not args.reference_audio:
        ref_audio, ref_text, speaker_id = find_best_speaker_for_district(metadata, args.district)
        if ref_audio is None:
            sys.exit(1)
        print(f"District: {args.district}", flush=True)
        print(f"Selected speaker: {speaker_id}", flush=True)
        print(f"Reference text: {ref_text}", flush=True)
    else:
        ref_audio = args.reference_audio
        ref_text = args.reference_text
        if ref_text is None:
            print("ERROR: --reference_text required when using --reference_audio", flush=True)
            sys.exit(1)

    print("Loading model...", flush=True)
    cfm_model, vocoder = load_model(device)
    print(f"VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)

    print(f"Generating: {args.text[:80]}...", flush=True)
    result = generate(cfm_model, vocoder, args.text, ref_audio, ref_text, args.output, device)

    print(f"\nOutput: {result['output_path']}", flush=True)
    print(f"Duration: {result['duration']}s", flush=True)
    print(f"Generation time: {result['gen_time']}s", flush=True)
    print(f"Real-time factor: {result['rtf']}x", flush=True)
    print(f"File size: {result['size_kb']} KB", flush=True)


if __name__ == "__main__":
    main()

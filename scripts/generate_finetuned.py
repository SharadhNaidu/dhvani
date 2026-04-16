import os
import sys
import gc
from pathlib import Path

import torch
import torchaudio
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from peft import PeftModel

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")

LORA_PATH = Path("/workspace/dhvani/kannada_tts/checkpoints/best_lora")
REF_AUDIO = Path("/workspace/dhvani/kannada_tts/data/reference_clips/ref_S4259290600360547.wav")
OUTPUT_PATH = Path("/workspace/dhvani/kannada_tts/outputs/finetuned_kannada_test.wav")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TARGET_TEXT = "ನಮಸ್ಕಾರ, ನಾನು ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡುತ್ತಿದ್ದೇನೆ. ಈ ಮಾದರಿ ಧ್ವನಿ ಹೇಗಿದೆ?"

REF_TEXT = "ಆದರೆ ಅಷ್ಟೇ ಬೇಸರ ಕೂಡ ಇದೆ ಬೇಸರ ಯಾಕಂದರೆ"


def main():
    device = torch.device("cuda")

    print("Loading base model...", flush=True)
    from f5_tts.model import DiT, CFM
    from f5_tts.model.utils import get_tokenizer
    from f5_tts.infer.utils_infer import load_vocoder, preprocess_ref_audio_text, infer_process
    from f5_tts.model import DiT as DiTClass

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
    del full_state_dict, ema_keys
    gc.collect()

    print("Loading LoRA adapter...", flush=True)
    cfm_model.transformer = PeftModel.from_pretrained(
        cfm_model.transformer,
        str(LORA_PATH),
        is_trainable=False,
    )

    print("Merging LoRA weights...", flush=True)
    cfm_model.transformer = cfm_model.transformer.merge_and_unload()

    cfm_model = cfm_model.to(device)
    cfm_model.eval()
    print(f"Model loaded and merged. VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)

    print("Loading vocoder...", flush=True)
    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

    vocoder_keys = {
        k.replace("vocoder._orig_mod.", ""): v
        for k, v in load_file(safetensors_path, device="cpu").items()
        if k.startswith("vocoder._orig_mod.")
    }
    if vocoder_keys:
        vocoder.load_state_dict(vocoder_keys, strict=False)
        print(f"Loaded {len(vocoder_keys)} vocoder keys from checkpoint", flush=True)
    vocoder = vocoder.to(device)

    print(f"Processing reference audio: {REF_AUDIO}", flush=True)
    ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(
        str(REF_AUDIO), REF_TEXT
    )

    print(f"Generating: {TARGET_TEXT}", flush=True)
    audio_result, sr, _ = infer_process(
        ref_audio_processed,
        ref_text_processed,
        TARGET_TEXT,
        cfm_model,
        vocoder,
        device=device,
    )

    audio_tensor = torch.tensor(audio_result).unsqueeze(0)
    torchaudio.save(str(OUTPUT_PATH), audio_tensor, sr)

    duration = len(audio_result) / sr
    print(f"\nOutput saved: {OUTPUT_PATH}", flush=True)
    print(f"Duration: {duration:.2f}s", flush=True)
    print(f"Sample rate: {sr} Hz", flush=True)
    print(f"File size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB", flush=True)

    baseline_path = Path("/workspace/dhvani/kannada_tts/outputs/baseline_kannada.wav")
    if baseline_path.exists():
        bl_info = torchaudio.info(str(baseline_path))
        bl_duration = bl_info.num_frames / bl_info.sample_rate
        bl_size = baseline_path.stat().st_size / 1024
        print(f"\nBaseline comparison:", flush=True)
        print(f"  Baseline: {bl_duration:.2f}s, {bl_size:.1f} KB", flush=True)
        print(f"  Finetuned: {duration:.2f}s, {OUTPUT_PATH.stat().st_size/1024:.1f} KB", flush=True)
    else:
        print("No baseline file found for comparison", flush=True)

    print("\nDone!", flush=True)


if __name__ == "__main__":
    main()

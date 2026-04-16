import os
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")

import torch
import numpy as np
import soundfile as sf
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

REPO_ID = "ai4bharat/IndicF5"
OUTPUT_PATH = "/workspace/dhvani/kannada_tts/outputs/baseline_kannada.wav"
TARGET_TEXT = "\u0c95\u0ca8\u0ccd\u0ca8\u0ca1 \u0ca8\u0cbe\u0ca1\u0cbf\u0ca8 \u0cb8\u0c82\u0cb8\u0ccd\u0c95\u0cc3\u0ca4\u0cbf \u0cac\u0cb9\u0cb3 \u0cb6\u0ccd\u0cb0\u0cc0\u0cae\u0c82\u0ca4\u0cb5\u0cbe\u0c97\u0cbf\u0ca6\u0cc6."
REF_TEXT = "\u0939\u0902\u092a\u0940 \u092e\u0927\u094d\u092f\u0947 \u0938\u094d\u092e\u093e\u0930\u0915\u0902\u091a\u0940 \u0935\u093e\u0938\u094d\u0924\u0942\u0936\u093f\u0932\u094d\u092a \u0915\u0932\u093e \u0917\u0941\u0902\u0924\u093e\u0917\u0941\u0902\u0924\u0940\u091a\u0940 \u0906\u0923\u093f \u0906\u0936\u094d\u091a\u0930\u094d\u092f\u0915\u093e\u0930\u0915 \u0906\u0939\u0947."

print(f"VRAM before loading: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

ref_audio_path = hf_hub_download(REPO_ID, "prompts/MAR_F_HAPPY_00001.wav")
vocab_path = hf_hub_download(REPO_ID, "checkpoints/vocab.txt")
safetensors_path = hf_hub_download(REPO_ID, "model.safetensors")

print("Loading vocoder...")
from f5_tts.infer.utils_infer import load_vocoder, preprocess_ref_audio_text, infer_process
from f5_tts.model import DiT

device = torch.device("cuda")

vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

print("Loading DiT model...")
from f5_tts.infer.utils_infer import load_model as f5_load_model
ema_model = f5_load_model(
    DiT,
    dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
    mel_spec_type="vocos",
    vocab_file=vocab_path,
    device=device,
)

print("Loading safetensors weights...")
full_state_dict = load_file(safetensors_path, device=str(device))

ema_keys = {k.replace("ema_model._orig_mod.", ""): v for k, v in full_state_dict.items() if k.startswith("ema_model._orig_mod.")}
vocoder_keys = {k.replace("vocoder._orig_mod.", ""): v for k, v in full_state_dict.items() if k.startswith("vocoder._orig_mod.")}

ema_load_result = ema_model.load_state_dict(ema_keys, strict=False)
print(f"EMA model - missing: {len(ema_load_result.missing_keys)}, unexpected: {len(ema_load_result.unexpected_keys)}")
if ema_load_result.missing_keys:
    print(f"  Missing: {ema_load_result.missing_keys[:5]}")
if ema_load_result.unexpected_keys:
    print(f"  Unexpected: {ema_load_result.unexpected_keys[:5]}")

vocoder_load_result = vocoder.load_state_dict(vocoder_keys, strict=False)
print(f"Vocoder - missing: {len(vocoder_load_result.missing_keys)}, unexpected: {len(vocoder_load_result.unexpected_keys)}")
if vocoder_load_result.missing_keys:
    print(f"  Missing: {vocoder_load_result.missing_keys[:5]}")
if vocoder_load_result.unexpected_keys:
    print(f"  Unexpected: {vocoder_load_result.unexpected_keys[:5]}")

del full_state_dict
torch.cuda.empty_cache()

print(f"VRAM after loading: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
print(f"VRAM reserved: {torch.cuda.memory_reserved()/1024**3:.2f} GB")

print("Preprocessing reference audio...")
ref_audio, ref_text_processed = preprocess_ref_audio_text(ref_audio_path, REF_TEXT)

print("Generating Kannada speech...")
with torch.inference_mode():
    audio, final_sample_rate, _ = infer_process(
        ref_audio,
        ref_text_processed,
        TARGET_TEXT,
        ema_model,
        vocoder,
        mel_spec_type="vocos",
        speed=1.0,
        device=device,
    )

print(f"Generated audio shape: {audio.shape}, sample rate: {final_sample_rate}")
print(f"VRAM peak: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

import io
from pydub import AudioSegment, silence

buffer = io.BytesIO()
sf.write(buffer, audio, samplerate=24000, format="WAV")
buffer.seek(0)
audio_segment = AudioSegment.from_file(buffer, format="wav")

non_silent_segs = silence.split_on_silence(
    audio_segment,
    min_silence_len=1000,
    silence_thresh=-50,
    keep_silence=500,
    seek_step=10,
)
if non_silent_segs:
    non_silent_wave = sum(non_silent_segs, AudioSegment.silent(duration=0))
    audio_segment = non_silent_wave

target_dBFS = -20.0
change_in_dBFS = target_dBFS - audio_segment.dBFS
audio_segment = audio_segment.apply_gain(change_in_dBFS)

final_audio = np.array(audio_segment.get_array_of_samples())
if final_audio.dtype == np.int16:
    final_audio = final_audio.astype(np.float32) / 32768.0

sf.write(OUTPUT_PATH, final_audio, samplerate=24000)
print(f"Saved baseline audio to {OUTPUT_PATH}")
print(f"Output duration: {len(final_audio)/24000:.2f}s")

vram_used = torch.cuda.max_memory_allocated() / 1024**3
print(f"\nFinal VRAM peak usage: {vram_used:.2f} GB")

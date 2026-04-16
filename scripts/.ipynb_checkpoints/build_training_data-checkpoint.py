import os
import json
import time
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")

DATA_ROOT = Path("/workspace/dhvani/kannada_tts/data")
AUDIO_DIR = DATA_ROOT / "audio"
REF_DIR = DATA_ROOT / "reference_clips"
METADATA_PATH = DATA_ROOT / "metadata.jsonl"
STATS_PATH = DATA_ROOT / "stats.json"

TARGET_SR = 24000
PEAK_AMPLITUDE = 0.95
MIN_DURATION = 3.0
MAX_DURATION = 15.0
MIN_SNR = 35.0
MIN_C50 = 35.0
MAX_CER = 0.15
MAX_CLIPS_PER_SPEAKER = 50
TARGET_TOTAL_CLIPS = 8000
MAX_RAW_SCANNED = 80000
DISK_BUDGET_BYTES = 15 * 1024 * 1024 * 1024

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(parents=True, exist_ok=True)


def parse_cer(cer_value):
    if cer_value is None:
        return None
    try:
        if hasattr(cer_value, 'item'):
            return float(cer_value.item())
        return float(cer_value)
    except (ValueError, TypeError):
        return None


def get_data_dir_size_mb():
    result = subprocess.run(
        ["du", "-sb", str(DATA_ROOT)],
        capture_output=True, text=True
    )
    return int(result.stdout.split()[0]) / (1024 * 1024)


def resample_and_normalize(audio_array, orig_sr):
    if len(audio_array.shape) > 1:
        audio_array = audio_array.mean(axis=1)
    audio_array = audio_array.astype(np.float32)

    if orig_sr != TARGET_SR:
        audio_array = librosa.resample(audio_array, orig_sr=orig_sr, target_sr=TARGET_SR)

    peak = np.abs(audio_array).max()
    if peak > 0:
        audio_array = audio_array * (PEAK_AMPLITUDE / peak)

    return audio_array


def passes_filter(sample):
    duration = sample.get("duration")
    if duration is None or not (MIN_DURATION <= duration <= MAX_DURATION):
        return False

    snr = sample.get("snr")
    if snr is None or snr < MIN_SNR:
        return False

    c50 = sample.get("c50")
    if c50 is None or c50 < MIN_C50:
        return False

    cer = parse_cer(sample.get("cer"))
    if cer is None or cer >= MAX_CER:
        return False

    normalized_text = sample.get("normalized", "")
    if not normalized_text or not normalized_text.strip():
        return False

    return True


def main():
    from datasets import load_dataset

    start_time = time.time()

    print("Starting streaming data pipeline...")
    print(f"Filters: duration=[{MIN_DURATION},{MAX_DURATION}]s, SNR>={MIN_SNR}, C50>={MIN_C50}, CER<{MAX_CER}")
    print(f"Limits: {TARGET_TOTAL_CLIPS} clips, {MAX_CLIPS_PER_SPEAKER}/speaker, scan up to {MAX_RAW_SCANNED} raw")

    ds = load_dataset(
        "ai4bharat/indicvoices_r",
        "Kannada",
        split="train",
        streaming=True,
        token=os.environ["HF_TOKEN"],
    )

    speaker_clip_counts = defaultdict(int)
    speaker_best_clip = {}
    clips_per_district = defaultdict(int)
    clips_per_gender = defaultdict(int)
    total_duration = 0.0
    clip_index = 0
    raw_scanned = 0
    filtered_out_reasons = defaultdict(int)

    metadata_file = open(METADATA_PATH, "w")

    for sample in ds:
        raw_scanned += 1

        if clip_index >= TARGET_TOTAL_CLIPS:
            print(f"Reached target of {TARGET_TOTAL_CLIPS} clips. Stopping.")
            break

        if raw_scanned >= MAX_RAW_SCANNED:
            print(f"Scanned {MAX_RAW_SCANNED} raw samples. Stopping.")
            break

        if not passes_filter(sample):
            continue

        speaker_id = sample.get("speaker_id", "unknown")
        if speaker_clip_counts[speaker_id] >= MAX_CLIPS_PER_SPEAKER:
            filtered_out_reasons["speaker_cap"] += 1
            continue

        audio_data = sample["audio"]["array"]
        orig_sr = sample["audio"]["sampling_rate"]
        processed_audio = resample_and_normalize(audio_data, orig_sr)
        actual_duration = len(processed_audio) / TARGET_SR

        wav_filename = f"{clip_index:06d}.wav"
        wav_path = AUDIO_DIR / wav_filename
        sf.write(str(wav_path), processed_audio, TARGET_SR, subtype="PCM_16")

        snr_val = sample.get("snr", 0)
        district = sample.get("district", "unknown")
        gender = sample.get("gender", "unknown")
        age_group = sample.get("age_group", "unknown")

        metadata_entry = {
            "file_path": f"audio/{wav_filename}",
            "text": sample["normalized"].strip(),
            "speaker_id": speaker_id,
            "district": district,
            "gender": gender,
            "age_group": age_group,
            "duration": round(actual_duration, 4),
            "original_snr": round(snr_val, 2),
            "original_c50": round(sample.get("c50", 0), 2),
        }
        metadata_file.write(json.dumps(metadata_entry, ensure_ascii=False) + "\n")

        speaker_clip_counts[speaker_id] += 1
        clips_per_district[district] += 1
        clips_per_gender[gender] += 1
        total_duration += actual_duration

        if speaker_id not in speaker_best_clip or snr_val > speaker_best_clip[speaker_id]["snr"]:
            speaker_best_clip[speaker_id] = {
                "snr": snr_val,
                "audio": processed_audio.copy(),
            }

        clip_index += 1

        if clip_index % 500 == 0:
            disk_mb = get_data_dir_size_mb()
            elapsed = time.time() - start_time
            print(
                f"[{clip_index:>5} clips | {raw_scanned:>6} scanned | "
                f"{len(speaker_clip_counts)} speakers | "
                f"{len(clips_per_district)} districts | "
                f"{total_duration/3600:.2f}h | "
                f"{disk_mb:.0f} MB | "
                f"{elapsed:.0f}s elapsed]"
            )

            if disk_mb * 1024 * 1024 > DISK_BUDGET_BYTES:
                print(f"DISK BUDGET EXCEEDED ({disk_mb:.0f} MB). Stopping.")
                break

    metadata_file.close()

    print(f"\nSaving {len(speaker_best_clip)} reference clips...")
    for spk_id, clip_data in speaker_best_clip.items():
        ref_path = REF_DIR / f"ref_{spk_id}.wav"
        sf.write(str(ref_path), clip_data["audio"], TARGET_SR, subtype="PCM_16")

    del speaker_best_clip

    stats = {
        "total_clips": clip_index,
        "total_duration_hours": round(total_duration / 3600, 2),
        "num_speakers": len(speaker_clip_counts),
        "raw_samples_scanned": raw_scanned,
        "clips_per_district": dict(clips_per_district),
        "clips_per_gender": dict(clips_per_gender),
        "avg_duration": round(total_duration / max(clip_index, 1), 2),
        "speaker_cap_skips": filtered_out_reasons.get("speaker_cap", 0),
    }

    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    elapsed_total = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"DATA PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"Total clips saved: {clip_index}")
    print(f"Total duration: {total_duration/3600:.2f} hours")
    print(f"Unique speakers: {len(speaker_clip_counts)}")
    print(f"Raw samples scanned: {raw_scanned}")
    print(f"Speaker cap skips: {filtered_out_reasons.get('speaker_cap', 0)}")
    print(f"Districts: {dict(clips_per_district)}")
    print(f"Genders: {dict(clips_per_gender)}")
    print(f"Avg duration: {total_duration/max(clip_index,1):.2f}s")
    print(f"Time elapsed: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)")
    print(f"Disk used: {get_data_dir_size_mb():.0f} MB")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

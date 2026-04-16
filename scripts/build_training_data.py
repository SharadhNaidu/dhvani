import os
import sys
import json
import time
import struct
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
import pyarrow.parquet as pq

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
DISK_BUDGET_MB = 15 * 1024
NUM_SHARDS = 61

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLUMNS = [
    "duration", "snr", "c50", "cer", "normalized", "speaker_id",
    "district", "gender", "age_group"
]


def parse_cer(cer_value):
    if cer_value is None:
        return None
    try:
        if hasattr(cer_value, 'item'):
            return float(cer_value.item())
        if isinstance(cer_value, str):
            cleaned = cer_value.strip()
            if cleaned.startswith("tensor(") and cleaned.endswith(")"):
                cleaned = cleaned[7:-1]
            return float(cleaned)
        result = float(cer_value)
        return None if result != result else result
    except (ValueError, TypeError):
        return None


def get_data_dir_size_mb():
    result = subprocess.run(["du", "-sm", str(DATA_ROOT)], capture_output=True, text=True)
    return int(result.stdout.split()[0])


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


def decode_audio_from_parquet_row(audio_cell):
    if isinstance(audio_cell, dict):
        audio_bytes = audio_cell.get("bytes")
        if audio_bytes is None:
            return None, None
        import io
        data, sr = sf.read(io.BytesIO(audio_bytes))
        return data, sr

    if isinstance(audio_cell, bytes):
        import io
        data, sr = sf.read(io.BytesIO(audio_cell))
        return data, sr

    return None, None


def main():
    from huggingface_hub import hf_hub_download

    start_time = time.time()

    print("=" * 60, flush=True)
    print("SHARD-BY-SHARD DATA PIPELINE", flush=True)
    print(f"Filters: dur=[{MIN_DURATION},{MAX_DURATION}]s SNR>={MIN_SNR} C50>={MIN_C50} CER<{MAX_CER}", flush=True)
    print(f"Targets: {TARGET_TOTAL_CLIPS} clips, {MAX_CLIPS_PER_SPEAKER}/speaker, scan<={MAX_RAW_SCANNED}", flush=True)
    print("=" * 60, flush=True)

    speaker_clip_counts = defaultdict(int)
    speaker_best_clip = {}
    clips_per_district = defaultdict(int)
    clips_per_gender = defaultdict(int)
    total_duration = 0.0
    clip_index = 0
    raw_scanned = 0

    metadata_file = open(METADATA_PATH, "w")

    for shard_idx in range(NUM_SHARDS):
        if clip_index >= TARGET_TOTAL_CLIPS:
            break
        if raw_scanned >= MAX_RAW_SCANNED:
            break

        shard_name = f"Kannada/train-{shard_idx:05d}-of-{NUM_SHARDS:05d}.parquet"
        print(f"\n--- Shard {shard_idx}/{NUM_SHARDS}: {shard_name} ---", flush=True)

        shard_path = hf_hub_download(
            "ai4bharat/indicvoices_r",
            shard_name,
            repo_type="dataset",
            token=os.environ["HF_TOKEN"],
        )

        table = pq.read_table(shard_path)
        shard_len = len(table)
        print(f"  Rows in shard: {shard_len}", flush=True)

        durations = table.column("duration").to_pylist()
        snrs = table.column("snr").to_pylist()
        c50s = table.column("c50").to_pylist()
        cers = table.column("cer").to_pylist()
        texts = table.column("normalized").to_pylist()
        speaker_ids = table.column("speaker_id").to_pylist()
        districts = table.column("district").to_pylist()
        genders = table.column("gender").to_pylist()
        age_groups = table.column("age_group").to_pylist()

        qualifying_indices = []
        for row_idx in range(shard_len):
            raw_scanned += 1
            if raw_scanned > MAX_RAW_SCANNED:
                break

            dur = durations[row_idx]
            if dur is None or not (MIN_DURATION <= dur <= MAX_DURATION):
                continue

            snr = snrs[row_idx]
            if snr is None or snr < MIN_SNR:
                continue

            c50 = c50s[row_idx]
            if c50 is None or c50 < MIN_C50:
                continue

            cer = parse_cer(cers[row_idx])
            if cer is None or cer >= MAX_CER:
                continue

            text = texts[row_idx]
            if not text or not text.strip():
                continue

            spk = speaker_ids[row_idx] or "unknown"
            if speaker_clip_counts[spk] >= MAX_CLIPS_PER_SPEAKER:
                continue

            qualifying_indices.append(row_idx)

        print(f"  Qualifying rows: {len(qualifying_indices)} / {min(shard_len, MAX_RAW_SCANNED - raw_scanned + shard_len)}", flush=True)

        if not qualifying_indices:
            del table
            continue

        audio_column = table.column("audio")

        shard_clips_saved = 0
        for row_idx in qualifying_indices:
            if clip_index >= TARGET_TOTAL_CLIPS:
                break

            audio_cell = audio_column[row_idx].as_py()
            audio_data, orig_sr = decode_audio_from_parquet_row(audio_cell)
            if audio_data is None:
                continue

            processed_audio = resample_and_normalize(audio_data, orig_sr)
            actual_duration = len(processed_audio) / TARGET_SR

            wav_filename = f"{clip_index:06d}.wav"
            wav_path = AUDIO_DIR / wav_filename
            sf.write(str(wav_path), processed_audio, TARGET_SR, subtype="PCM_16")

            spk = speaker_ids[row_idx] or "unknown"
            district = districts[row_idx] or "unknown"
            gender = genders[row_idx] or "unknown"
            age_group = age_groups[row_idx] or "unknown"
            snr_val = snrs[row_idx] or 0
            c50_val = c50s[row_idx] or 0

            metadata_entry = {
                "file_path": f"audio/{wav_filename}",
                "text": texts[row_idx].strip(),
                "speaker_id": spk,
                "district": district,
                "gender": gender,
                "age_group": age_group,
                "duration": round(actual_duration, 4),
                "original_snr": round(snr_val, 2),
                "original_c50": round(c50_val, 2),
            }
            metadata_file.write(json.dumps(metadata_entry, ensure_ascii=False) + "\n")

            speaker_clip_counts[spk] += 1
            clips_per_district[district] += 1
            clips_per_gender[gender] += 1
            total_duration += actual_duration

            if spk not in speaker_best_clip or snr_val > speaker_best_clip[spk]["snr"]:
                speaker_best_clip[spk] = {
                    "snr": snr_val,
                    "audio": processed_audio.copy(),
                }

            clip_index += 1
            shard_clips_saved += 1

        del table, audio_column

        disk_mb = get_data_dir_size_mb()
        elapsed = time.time() - start_time
        print(
            f"  Saved {shard_clips_saved} clips from this shard | "
            f"Total: {clip_index} clips, {len(speaker_clip_counts)} speakers, "
            f"{len(clips_per_district)} districts, {total_duration/3600:.2f}h, "
            f"{disk_mb} MB, {elapsed:.0f}s",
            flush=True,
        )

        if disk_mb > DISK_BUDGET_MB:
            print(f"DISK BUDGET EXCEEDED ({disk_mb} MB). Stopping.", flush=True)
            break

        cached_shard = Path(shard_path)
        if cached_shard.exists():
            cached_shard.unlink()
            print(f"  Deleted cached shard to free disk.", flush=True)

    metadata_file.close()

    print(f"\nSaving {len(speaker_best_clip)} reference clips...", flush=True)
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
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    elapsed_total = time.time() - start_time

    print(f"\n{'='*60}", flush=True)
    print(f"DATA PIPELINE COMPLETE", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"Total clips: {clip_index}", flush=True)
    print(f"Total duration: {total_duration/3600:.2f} hours", flush=True)
    print(f"Unique speakers: {len(speaker_clip_counts)}", flush=True)
    print(f"Raw scanned: {raw_scanned}", flush=True)
    print(f"Districts: {dict(clips_per_district)}", flush=True)
    print(f"Genders: {dict(clips_per_gender)}", flush=True)
    print(f"Avg duration: {total_duration/max(clip_index,1):.2f}s", flush=True)
    print(f"Time: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)", flush=True)
    print(f"Disk: {get_data_dir_size_mb()} MB", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()

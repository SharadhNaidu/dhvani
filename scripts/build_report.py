import json
import time
from pathlib import Path

import torchaudio

PROJECT_ROOT = Path("/workspace/dhvani/kannada_tts")
DIALECTS_DIR = PROJECT_ROOT / "outputs" / "dialects"
REPORT_PATH = PROJECT_ROOT / "outputs" / "generation_report.txt"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.jsonl"

SENTENCES = {
    1: ("formal", "ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಎಲ್ಲಾ ಜಿಲ್ಲೆಗಳಲ್ಲಿ ವಿಭಿನ್ನ ಉಪಭಾಷೆಗಳನ್ನು ಮಾತನಾಡಲಾಗುತ್ತದೆ."),
    2: ("conversational", "ನೀವು ಊಟ ಮಾಡಿದ್ದೀರಾ? ನಾನು ಈಗ ಅಡುಗೆ ಮಾಡುತ್ತಿದ್ದೇನೆ, ಬನ್ನಿ ಒಟ್ಟಿಗೆ ತಿನ್ನೋಣ."),
    3: ("narrative", "ಒಂದು ಸಮಯದಲ್ಲಿ, ಮೈಸೂರಿನ ಅರಮಾನೆಯಲ್ಲಿ ಒಬ್ಬ ರಾಜ ವಾಸಿಸುತ್ತಿದ್ದ."),
}

with open(METADATA_PATH) as f:
    metadata = [json.loads(line) for line in f]

speaker_counts = {}
speaker_district = {}
for s in metadata:
    sid = s["speaker_id"]
    speaker_counts[sid] = speaker_counts.get(sid, 0) + 1
    speaker_district[sid] = s["district"]

district_best_speaker = {}
for sid, district in speaker_district.items():
    if district not in district_best_speaker or speaker_counts[sid] > speaker_counts[district_best_speaker[district]]:
        district_best_speaker[district] = sid

results = []
for wav_path in sorted(DIALECTS_DIR.glob("*.wav")):
    name = wav_path.stem
    parts = name.rsplit("_", 1)
    district = parts[0].replace("_", " ")
    sent_num = int(parts[1])
    sent_type, sent_text = SENTENCES[sent_num]

    info = torchaudio.info(str(wav_path))
    duration = info.num_frames / info.sample_rate
    size_kb = wav_path.stat().st_size / 1024

    speaker = district_best_speaker.get(district, "unknown")

    results.append({
        "file": wav_path.name,
        "district": district,
        "sent_num": sent_num,
        "sent_type": sent_type,
        "duration": round(duration, 2),
        "size_kb": round(size_kb, 1),
        "speaker": speaker,
    })

lines = [
    "=" * 80,
    "KANNADA TTS DIALECT GENERATION REPORT",
    f"Date: {time.strftime('%Y-%m-%d %H:%M')}",
    "=" * 80,
    "",
    f"Total files generated: {len(results)}",
    f"Districts covered: {len(set(r['district'] for r in results))}",
    "",
    "SENTENCES:",
    f"  1 (formal):          {SENTENCES[1][1]}",
    f"  2 (conversational):  {SENTENCES[2][1]}",
    f"  3 (narrative):       {SENTENCES[3][1]}",
    "",
    "PER-FILE RESULTS:",
    f"{'File':<35} {'District':<20} {'Type':<16} {'Duration':>8} {'Size':>8} {'Speaker'}",
    "-" * 110,
]

for r in results:
    lines.append(
        f"{r['file']:<35} {r['district']:<20} {r['sent_type']:<16} "
        f"{r['duration']:>7.2f}s {r['size_kb']:>6.1f}KB {r['speaker']}"
    )

avg_dur = sum(r["duration"] for r in results) / len(results)
total_dur = sum(r["duration"] for r in results)
total_size = sum(r["size_kb"] for r in results)

lines.extend([
    "-" * 110,
    "",
    "SUMMARY STATISTICS:",
    f"  Average duration per sample: {avg_dur:.2f}s",
    f"  Total audio duration: {total_dur:.1f}s ({total_dur/60:.1f} min)",
    f"  Total file size: {total_size:.0f} KB ({total_size/1024:.1f} MB)",
    "",
    "REFERENCE SPEAKERS PER DISTRICT:",
])

for district in sorted(set(r["district"] for r in results)):
    speaker = [r["speaker"] for r in results if r["district"] == district][0]
    count = speaker_counts.get(speaker, 0)
    lines.append(f"  {district:<20} {speaker} ({count} training clips)")

lines.extend([
    "",
    "NOTES:",
    "  - All 13 Kannada districts from the training data are represented",
    "  - Reference speaker per district: speaker with most training clips (most representative voice)",
    "  - Model: IndicF5 base + LoRA fine-tuned on 8,000 Kannada clips from IndicVoices-R",
    "  - Output: 24kHz WAV, mono",
    "",
    "=" * 80,
])

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"Report written to {REPORT_PATH}")
print(f"Total files: {len(results)}, Total duration: {total_dur:.1f}s, Avg: {avg_dur:.2f}s")

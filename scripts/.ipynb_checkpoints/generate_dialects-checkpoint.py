import os
import sys
import json
import time
import argparse
from pathlib import Path

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")

sys.path.insert(0, str(Path(__file__).parent))
from infer import load_metadata, find_best_speaker_for_district, load_model, generate

import torch

PROJECT_ROOT = Path("/workspace/dhvani/kannada_tts")
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dialects"
REPORT_PATH = PROJECT_ROOT / "outputs" / "generation_report.txt"

SENTENCES = {
    1: "ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಎಲ್ಲಾ ಜಿಲ್ಲೆಗಳಲ್ಲಿ ವಿಭಿನ್ನ ಉಪಭಾಷೆಗಳನ್ನು ಮಾತನಾಡಲಾಗುತ್ತದೆ.",
    2: "ನೀವು ಊಟ ಮಾಡಿದ್ದೀರಾ? ನಾನು ಈಗ ಅಡುಗೆ ಮಾಡುತ್ತಿದ್ದೇನೆ, ಬನ್ನಿ ಒಟ್ಟಿಗೆ ತಿನ್ನೋಣ.",
    3: "ಒಂದು ಸಮಯದಲ್ಲಿ, ಮೈಸೂರಿನ ಅರಮಾನೆಯಲ್ಲಿ ಒಬ್ಬ ರಾಜ ವಾಸಿಸುತ್ತಿದ್ದ.",
}

SENTENCE_LABELS = {1: "formal", 2: "conversational", 3: "narrative"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--districts", type=str, default=None)
    parser.add_argument("--skip_load", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = load_metadata()

    all_districts = sorted(set(s["district"] for s in metadata))
    if args.districts:
        districts = [d.strip() for d in args.districts.split(",")]
    else:
        districts = all_districts

    print(f"Districts to generate: {districts}", flush=True)
    print(f"Sentences per district: {len(SENTENCES)}", flush=True)
    print(f"Total samples: {len(districts) * len(SENTENCES)}", flush=True)

    print("\nLoading model...", flush=True)
    cfm_model, vocoder = load_model(device)
    print(f"Model ready. VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB\n", flush=True)

    results = []
    total_start = time.time()

    for di, district in enumerate(districts):
        ref_audio, ref_text, speaker_id = find_best_speaker_for_district(metadata, district)
        if ref_audio is None:
            print(f"Skipping {district}: no reference found", flush=True)
            continue

        print(f"[{di+1}/{len(districts)}] {district} (speaker: {speaker_id})", flush=True)

        for sent_num, sent_text in SENTENCES.items():
            safe_district = district.replace(" ", "_")
            output_path = OUTPUT_DIR / f"{safe_district}_{sent_num}.wav"

            result = generate(cfm_model, vocoder, sent_text, ref_audio, ref_text, str(output_path), device)
            result["district"] = district
            result["speaker_id"] = speaker_id
            result["sentence_num"] = sent_num
            result["sentence_type"] = SENTENCE_LABELS[sent_num]
            results.append(result)

            print(f"  Sent {sent_num} ({SENTENCE_LABELS[sent_num]}): {result['duration']}s, RTF={result['rtf']}x, gen={result['gen_time']}s", flush=True)

    total_time = time.time() - total_start

    print(f"\n{'='*60}", flush=True)
    print(f"GENERATION COMPLETE", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"Total files: {len(results)}", flush=True)
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f}m)", flush=True)

    if results:
        avg_rtf = sum(r["rtf"] for r in results) / len(results)
        avg_duration = sum(r["duration"] for r in results) / len(results)
        print(f"Avg duration: {avg_duration:.2f}s", flush=True)
        print(f"Avg RTF: {avg_rtf:.2f}x", flush=True)

    report_lines = [
        "=" * 60,
        "DIALECT GENERATION REPORT",
        f"Date: {time.strftime('%Y-%m-%d %H:%M')}",
        "=" * 60,
        "",
        f"Total files generated: {len(results)}",
        f"Total generation time: {total_time:.0f}s ({total_time/60:.1f}m)",
        "",
        "SENTENCES:",
        f"  1 (formal): {SENTENCES[1]}",
        f"  2 (conversational): {SENTENCES[2]}",
        f"  3 (narrative): {SENTENCES[3]}",
        "",
        "PER-FILE RESULTS:",
        f"{'District':<20} {'Sent':>4} {'Type':<16} {'Duration':>8} {'GenTime':>8} {'RTF':>6} {'Speaker'}",
        "-" * 90,
    ]

    for r in results:
        report_lines.append(
            f"{r['district']:<20} {r['sentence_num']:>4} {r['sentence_type']:<16} "
            f"{r['duration']:>7.2f}s {r['gen_time']:>7.2f}s {r['rtf']:>5.2f}x {r['speaker_id']}"
        )

    if results:
        avg_rtf = sum(r["rtf"] for r in results) / len(results)
        avg_dur = sum(r["duration"] for r in results) / len(results)
        avg_gen = sum(r["gen_time"] for r in results) / len(results)
        report_lines.extend([
            "-" * 90,
            f"{'AVERAGE':<20} {'':>4} {'':>16} {avg_dur:>7.2f}s {avg_gen:>7.2f}s {avg_rtf:>5.2f}x",
        ])

    districts_covered = sorted(set(r["district"] for r in results))
    speakers_used = {r["district"]: r["speaker_id"] for r in results}
    report_lines.extend([
        "",
        f"DISTRICTS COVERED ({len(districts_covered)}):",
    ])
    for d in districts_covered:
        report_lines.append(f"  {d}: speaker {speakers_used[d]}")

    report_lines.extend(["", "=" * 60])

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"\nReport saved: {REPORT_PATH}", flush=True)

    results_json = PROJECT_ROOT / "outputs" / "generation_results.json"
    with open(results_json, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

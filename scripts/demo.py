import os
import sys
import json
import tempfile
from pathlib import Path

import gradio as gr
import torch

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")

sys.path.insert(0, str(Path(__file__).parent))
from infer import load_metadata, find_best_speaker_for_district, load_model, generate

PROJECT_ROOT = Path("/workspace/dhvani/kannada_tts")
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.jsonl"

metadata = load_metadata()
DISTRICTS = sorted(set(s["district"] for s in metadata))

print("Loading model (this takes ~30s)...", flush=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfm_model, vocoder = load_model(device)
print("Model ready!", flush=True)


def synthesize(text, district, custom_audio, custom_ref_text):
    if not text or not text.strip():
        return None

    if custom_audio is not None and custom_ref_text and custom_ref_text.strip():
        ref_audio = custom_audio
        ref_text = custom_ref_text.strip()
    elif district:
        ref_audio, ref_text, speaker_id = find_best_speaker_for_district(metadata, district)
        if ref_audio is None:
            return None
    else:
        return None

    output_path = tempfile.mktemp(suffix=".wav", dir=str(PROJECT_ROOT / "outputs"))

    result = generate(cfm_model, vocoder, text.strip(), ref_audio, ref_text, output_path, device)

    info = f"Duration: {result['duration']}s | Generation time: {result['gen_time']}s | RTF: {result['rtf']}x"

    return output_path, info


EXAMPLES = [
    ["ನಮಸ್ಕಾರ, ನಾನು ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡುತ್ತಿದ್ದೇನೆ.", "Mysore"],
    ["ನೀವು ಊಟ ಮಾಡಿದ್ದೀರಾ? ಬನ್ನಿ ಒಟ್ಟಿಗೆ ತಿನ್ನೋಣ.", "Bangalore Urban"],
    ["ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಎಲ್ಲಾ ಜಿಲ್ಲೆಗಳಲ್ಲಿ ವಿಭಿನ್ನ ಉಪಭಾಷೆಗಳನ್ನು ಮಾತನಾಡಲಾಗುತ್ತದೆ.", "Shimoga"],
]

with gr.Blocks(title="Dhvani — Kannada TTS with Dialect Cloning") as demo:
    gr.Markdown("# Dhvani — Kannada TTS with Dialect Cloning")
    gr.Markdown(
        "Generate Kannada speech in different regional dialects. "
        "Select a district to use its dialect, or upload your own reference voice."
    )

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Kannada Text",
                placeholder="ಕನ್ನಡದಲ್ಲಿ ಪಠ್ಯ ಬರೆಯಿರಿ...",
                lines=3,
            )
            district_dropdown = gr.Dropdown(
                choices=DISTRICTS,
                label="District / Dialect",
                value="Mysore",
            )

            gr.Markdown("**OR** upload a custom reference voice:")
            custom_audio = gr.Audio(
                label="Custom Reference Audio (WAV)",
                type="filepath",
            )
            custom_ref_text = gr.Textbox(
                label="Reference Audio Transcript (required if custom audio)",
                placeholder="Transcript of the reference audio...",
            )

            generate_btn = gr.Button("Generate Speech", variant="primary")

        with gr.Column():
            audio_output = gr.Audio(label="Generated Speech", type="filepath")
            info_output = gr.Textbox(label="Generation Info", interactive=False)

    generate_btn.click(
        fn=synthesize,
        inputs=[text_input, district_dropdown, custom_audio, custom_ref_text],
        outputs=[audio_output, info_output],
    )

    gr.Examples(
        examples=EXAMPLES,
        inputs=[text_input, district_dropdown],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

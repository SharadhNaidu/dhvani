import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset


MEL_N_FFT = 1024
MEL_HOP_LENGTH = 256
MEL_WIN_LENGTH = 1024
MEL_N_MELS = 100
MEL_SAMPLE_RATE = 24000


class KannadaTTSDataset(Dataset):
    def __init__(self, metadata_path, audio_root, max_mel_frames=1500):
        self.audio_root = Path(audio_root)
        self.max_mel_frames = max_mel_frames
        self.samples = []

        with open(metadata_path, "r") as f:
            for line in f:
                entry = json.loads(line)
                self.samples.append(entry)

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=MEL_SAMPLE_RATE,
            n_fft=MEL_N_FFT,
            win_length=MEL_WIN_LENGTH,
            hop_length=MEL_HOP_LENGTH,
            n_mels=MEL_N_MELS,
            power=1,
            center=True,
            normalized=False,
            norm=None,
        )

    def __len__(self):
        return len(self.samples)

    def get_frame_len(self, index):
        return self.samples[index]["duration"] * MEL_SAMPLE_RATE / MEL_HOP_LENGTH

    def __getitem__(self, index):
        entry = self.samples[index]
        wav_path = self.audio_root / entry["file_path"]

        audio, sr = torchaudio.load(str(wav_path))
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if sr != MEL_SAMPLE_RATE:
            audio = torchaudio.transforms.Resample(sr, MEL_SAMPLE_RATE)(audio)

        mel = self.mel_transform(audio)
        mel = mel.clamp(min=1e-5).log()
        mel = mel.squeeze(0)

        if mel.shape[-1] > self.max_mel_frames:
            mel = mel[:, :self.max_mel_frames]

        return {
            "mel_spec": mel,
            "text": entry["text"],
        }


def collate_fn(batch):
    mel_specs = [item["mel_spec"] for item in batch]
    mel_lengths = torch.LongTensor([spec.shape[-1] for spec in mel_specs])
    max_mel_length = mel_lengths.amax()

    padded_mel_specs = []
    for spec in mel_specs:
        padding = (0, max_mel_length - spec.size(-1))
        padded_mel_specs.append(F.pad(spec, padding, value=0))

    mel_specs = torch.stack(padded_mel_specs)
    text = [item["text"] for item in batch]
    text_lengths = torch.LongTensor([len(t) for t in text])

    return {
        "mel": mel_specs,
        "mel_lengths": mel_lengths,
        "text": text,
        "text_lengths": text_lengths,
    }


def create_train_val_split(metadata_path, val_fraction=0.1):
    with open(metadata_path, "r") as f:
        all_samples = [json.loads(line) for line in f]

    speakers = {}
    for entry in all_samples:
        spk = entry["speaker_id"]
        if spk not in speakers:
            speakers[spk] = []
        speakers[spk].append(entry)

    speaker_ids = sorted(speakers.keys())
    val_count = max(1, int(len(speaker_ids) * val_fraction))
    val_speaker_ids = set(speaker_ids[:val_count])

    train_samples = []
    val_samples = []
    for entry in all_samples:
        if entry["speaker_id"] in val_speaker_ids:
            val_samples.append(entry)
        else:
            train_samples.append(entry)

    return train_samples, val_samples

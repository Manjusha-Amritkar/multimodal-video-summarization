"""Extract 13-dimensional MFCC sequences from WAV files."""

import argparse
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16000
N_MFCC = 13
HOP_LENGTH = 512


def extract_mfcc(audio_path, sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC,
                 hop_length=HOP_LENGTH):
    """Load an audio file, compute MFCCs and apply the notebook's normalization."""
    waveform, sr = librosa.load(str(audio_path), sr=sample_rate)
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=n_mfcc,
        hop_length=hop_length,
    ).T.astype(np.float32)

    # Match the normalization used in share.ipynb.
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)
    return mfcc


def process_directory(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        p for p in input_dir.rglob('*')
        if p.suffix.lower() in {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    )
    if not audio_files:
        raise FileNotFoundError(f"No supported audio files found in {input_dir}")

    for audio_path in audio_files:
        features = extract_mfcc(audio_path)
        output_path = output_dir / f"{audio_path.stem}.npy"
        np.save(output_path, features)
        print(f"Saved {features.shape} -> {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, help='Folder containing audio files')
    parser.add_argument('--output-dir', required=True, help='Folder for MFCC .npy files')
    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir)

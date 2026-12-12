"""Train the audio BiLSTM-attention autoencoder on precomputed MFCC features."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

from audio_model import AudioBiLSTMAttention

SEQ_LEN = 200
STRIDE = 100
FEATURE_DIM = 13
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4


def load_audio_windows(feature_dir, seq_len=SEQ_LEN, stride=STRIDE):
    feature_dir = Path(feature_dir)
    files = sorted(feature_dir.glob('*.npy'))
    if not files:
        raise FileNotFoundError(f"No .npy MFCC feature files found in {feature_dir}")

    windows = []
    for feature_file in files:
        mfcc = np.load(feature_file).astype(np.float32)
        if mfcc.ndim != 2 or mfcc.shape[1] != FEATURE_DIM:
            raise ValueError(
                f"{feature_file} must have shape (frames, {FEATURE_DIM}); got {mfcc.shape}"
            )
        for start in range(0, mfcc.shape[0] - seq_len + 1, stride):
            windows.append(mfcc[start:start + seq_len])

    if not windows:
        raise ValueError(
            f"No {seq_len}-frame windows could be created from {feature_dir}. "
            "Check that each MFCC file contains at least 200 frames."
        )
    return np.stack(windows).astype(np.float32)


def train(feature_dir, model_path, history_path=None):
    tf.keras.utils.set_random_seed(42)
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    print(f"Loading MFCC features from: {feature_dir}")
    x_audio = load_audio_windows(feature_dir)
    print('Audio training windows:', x_audio.shape)

    model = AudioBiLSTMAttention(feature_dim=FEATURE_DIM, num_heads=2, lstm_units=64)
    model.build(input_shape=(None, SEQ_LEN, FEATURE_DIM))
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae'],
    )

    history = model.fit(
        x_audio,
        x_audio,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        shuffle=True,
    )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"Saved audio model: {model_path}")

    if history_path:
        history_path = Path(history_path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(history_path, history.history)
        print(f"Saved training history: {history_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feature-dir', default='data/audio_features')
    parser.add_argument('--model-path', default='results/models/audio_bilstm_attention.keras')
    parser.add_argument('--history-path', default='results/audio_train_history.npy')
    args = parser.parse_args()
    train(args.feature_dir, args.model_path, args.history_path)

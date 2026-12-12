"""Convert audio MFCC features into frame-level reconstruction importance."""

from collections import defaultdict

import numpy as np

SEQ_LEN = 200
STRIDE = 100
SAMPLE_RATE = 16000
HOP_LENGTH = 512
AUDIO_FRAME_SEC = HOP_LENGTH / SAMPLE_RATE


def reconstruct_audio_importance(audio_features, audio_model,
                                 seq_len=SEQ_LEN, stride=STRIDE,
                                 batch_size=16):
    """Return a dict mapping MFCC-frame indices to averaged reconstruction error."""
    features = np.asarray(audio_features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 13:
        raise ValueError(f"Expected MFCC array shape (frames, 13), got {features.shape}")
    if len(features) < seq_len:
        raise ValueError(
            f"Audio has {len(features)} MFCC frames; at least {seq_len} are required."
        )

    starts = list(range(0, len(features) - seq_len + 1, stride))
    windows = np.stack([features[s:s + seq_len] for s in starts])
    reconstructed = audio_model.predict(windows, batch_size=batch_size, verbose=0)
    window_errors = np.mean(np.abs(windows - reconstructed), axis=2)

    overlap_scores = defaultdict(list)
    for start, errors in zip(starts, window_errors):
        for offset, error in enumerate(errors):
            overlap_scores[start + offset].append(float(error))

    return {frame: float(np.mean(scores))
            for frame, scores in overlap_scores.items()}


def align_audio_to_video(audio_importance, num_video_frames,
                         video_duration=None):
    """Average MFCC-frame importance into video-feature frame intervals.

    If video_duration is omitted, duration is inferred from the covered MFCC
    frames, matching the duration-ratio alignment used in the notebook.
    Supplying the actual video duration is preferred when it is known.
    """
    if num_video_frames <= 0:
        raise ValueError('num_video_frames must be positive')
    if not audio_importance:
        return {i: 0.0 for i in range(num_video_frames)}

    audio_duration = (max(audio_importance) + 1) * AUDIO_FRAME_SEC
    duration = float(video_duration) if video_duration else audio_duration
    if duration <= 0:
        return {i: 0.0 for i in range(num_video_frames)}

    frame_duration = duration / num_video_frames
    aligned = {}
    for video_frame in range(num_video_frames):
        start_time = video_frame * frame_duration
        end_time = (video_frame + 1) * frame_duration
        scores = [score for frame, score in audio_importance.items()
                  if start_time <= frame * AUDIO_FRAME_SEC < end_time]
        aligned[video_frame] = float(np.mean(scores)) if scores else 0.0
    return aligned


def normalize_importance(scores):
    values = np.asarray(list(scores.values()), dtype=np.float32)
    if values.size == 0 or float(values.max() - values.min()) < 1e-6:
        return {key: 0.0 for key in scores}
    low, high = float(values.min()), float(values.max())
    return {key: float((value - low) / (high - low))
            for key, value in scores.items()}

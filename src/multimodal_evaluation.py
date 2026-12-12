"""Shared multimodal evaluation for SumMe and TVSum.

The scoring, fusion, KTS, knapsack, and annotation handling follow the
corresponding evaluation cells in share.ipynb. Dataset/model paths are supplied
by the two small command-line entry points.
"""

from __future__ import annotations

import gc
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import ruptures as rpt
import scipy.io
import tensorflow as tf

from audio_importance import (
    align_audio_to_video,
    normalize_importance,
    reconstruct_audio_importance,
)
from audio_model import AudioBiLSTMAttention
from config import CHUNK_SIZE, FPS, SUMMARY_RATIO, KTS_PENALTY
from model import BiLSTMAttentionModel
from utils import calculate_segment_f1, get_segments_from_indices

# These values match the main SumMe/TVSum multimodal evaluation cells in
# share.ipynb.
VIDEO_WEIGHT = 0.75
AUDIO_WEIGHT = 1.0 - VIDEO_WEIGHT
AUDIO_SEQ_LEN = 200
AUDIO_STRIDE = 100


def _load_video_model(model_path: str):
    with tf.keras.utils.custom_object_scope(
        {"BiLSTMAttentionModel": BiLSTMAttentionModel}
    ):
        return tf.keras.models.load_model(model_path)


def _load_audio_model(model_path: str, weights_only=False):
    if weights_only:
        model = AudioBiLSTMAttention()
        model.build((None, AUDIO_SEQ_LEN, 13))
        model.load_weights(model_path)
        return model

    with tf.keras.utils.custom_object_scope(
        {"AudioBiLSTMAttention": AudioBiLSTMAttention}
    ):
        return tf.keras.models.load_model(model_path)


def _video_importance(model, features: np.ndarray) -> dict[int, float]:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 2048:
        raise ValueError(
            f"Expected video features with shape (frames, 2048), got {features.shape}"
        )

    reconstructed = np.zeros_like(features)
    for start in range(0, len(features), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(features))
        batch = features[start:end][None, ...]
        reconstructed[start:end] = model.predict(batch, verbose=0)[0]

    errors = np.mean(np.abs(features - reconstructed), axis=1)
    return {i: float(score) for i, score in enumerate(errors)}


def _kts_segments(video_features: np.ndarray) -> list[tuple[int, int]]:
    change_points = rpt.KernelCPD(kernel="linear").fit(video_features).predict(
        pen=KTS_PENALTY
    )
    segments = []
    start = 0
    for point in change_points:
        if point > start:
            segments.append((start, point - 1))
            start = point
    if start < len(video_features):
        segments.append((start, len(video_features) - 1))
    return segments


def _knapsack_segments(segments, fused_scores, num_frames: int):
    """Notebook-style duration-budget selection over KTS segments."""
    segment_scores = [
        float(np.mean([fused_scores[t] for t in range(start, end + 1)]))
        for start, end in segments
    ]
    segment_durations = [
        (end - start + 1) / FPS for start, end in segments
    ]
    capacity = int(SUMMARY_RATIO * num_frames / FPS * 100)
    n_segments = len(segments)
    dp = [[0.0] * (capacity + 1) for _ in range(n_segments + 1)]

    for i in range(1, n_segments + 1):
        weight = int(segment_durations[i - 1] * 100)
        value = segment_scores[i - 1]
        for cap in range(capacity + 1):
            dp[i][cap] = dp[i - 1][cap]
            if weight <= cap:
                dp[i][cap] = max(
                    dp[i][cap], value + dp[i - 1][cap - weight]
                )

    selected = []
    cap = capacity
    for i in range(n_segments, 0, -1):
        if dp[i][cap] != dp[i - 1][cap]:
            selected.append(segments[i - 1])
            cap -= int(segment_durations[i - 1] * 100)
    return selected[::-1]


def _fuse_importance(video_scores, audio_scores):
    video_norm = normalize_importance(video_scores)
    audio_norm = normalize_importance(audio_scores)
    return {
        frame: VIDEO_WEIGHT * video_norm[frame]
        + AUDIO_WEIGHT * audio_norm.get(frame, 0.0)
        for frame in video_norm
    }


def _evaluate_one_video(video_model, audio_model, video_path: Path,
                        audio_path: Path | None, user_annotations,
                        dataset: str, video_name: str):
    video_features = np.load(video_path).astype(np.float32)
    num_frames = len(video_features)
    if num_frames == 0:
        raise ValueError(f"No video features in {video_path}")

    video_scores = _video_importance(video_model, video_features)
    audio_scores = {i: 0.0 for i in range(num_frames)}
    use_audio = bool(audio_path and audio_path.exists())

    if use_audio:
        audio_features = np.load(audio_path).astype(np.float32)
        audio_frame_scores = reconstruct_audio_importance(
            audio_features,
            audio_model,
            seq_len=AUDIO_SEQ_LEN,
            stride=AUDIO_STRIDE,
        )
        audio_scores = align_audio_to_video(audio_frame_scores, num_frames)

    fused_scores = _fuse_importance(video_scores, audio_scores)
    segments = _kts_segments(video_features)
    selected_segments = _knapsack_segments(segments, fused_scores, num_frames)

    rows = []
    f1_values, precision_values, recall_values = [], [], []

    if dataset == "summe":
        # SumMe .mat user_score has shape (frames, users), as in share.ipynb.
        user_scores = np.asarray(user_annotations)
        if user_scores.ndim == 1:
            user_scores = user_scores[:, None]
        for user_index in range(user_scores.shape[1]):
            user_frames = np.where(user_scores[:, user_index] > 0)[0]
            user_segments = get_segments_from_indices(user_frames.tolist())
            f1, precision, recall = calculate_segment_f1(
                user_segments, selected_segments
            )
            rows.append([video_name, user_index + 1, f1, precision, recall])
            f1_values.append(f1)
            precision_values.append(precision)
            recall_values.append(recall)
    else:
        # TVSum annotations are (users, frames); select each user's top 15%,
        # matching the TVSum evaluation cell in share.ipynb.
        user_scores = np.asarray(user_annotations)
        if user_scores.ndim == 1:
            user_scores = user_scores[None, :]
        for user_index, scores in enumerate(user_scores):
            k = max(1, int(np.floor(len(scores) * SUMMARY_RATIO)))
            top_indices = np.argsort(scores)[-k:]
            user_segments = get_segments_from_indices(top_indices.tolist())
            f1, precision, recall = calculate_segment_f1(
                user_segments, selected_segments
            )
            rows.append([video_name, user_index + 1, f1, precision, recall])
            f1_values.append(f1)
            precision_values.append(precision)
            recall_values.append(recall)

    result = {
        "Video": video_name,
        "KTS Segments": len(segments),
        "Selected": len(selected_segments),
        "Min F1": float(np.min(f1_values)) if f1_values else 0.0,
        "Avg F1": float(np.mean(f1_values)) if f1_values else 0.0,
        "Max F1": float(np.max(f1_values)) if f1_values else 0.0,
        "Min Precision": float(np.min(precision_values)) if precision_values else 0.0,
        "Avg Precision": float(np.mean(precision_values)) if precision_values else 0.0,
        "Max Precision": float(np.max(precision_values)) if precision_values else 0.0,
        "Min Recall": float(np.min(recall_values)) if recall_values else 0.0,
        "Avg Recall": float(np.mean(recall_values)) if recall_values else 0.0,
        "Max Recall": float(np.max(recall_values)) if recall_values else 0.0,
        "Avg Video Score": float(np.mean(list(video_scores.values()))),
        "Avg Audio Score": float(np.mean(list(audio_scores.values()))),
        "Avg Fused Score": float(np.mean(list(fused_scores.values()))),
        "Video Weight": VIDEO_WEIGHT,
        "Audio Weight": AUDIO_WEIGHT,
        "Mode": "multimodal" if use_audio else "video-only",
    }
    return rows, result


def evaluate_summe(video_feature_dir: str, audio_feature_dir: str,
                   annotation_dir: str, video_model_path: str,
                   audio_model_path: str, output_path: str):
    video_list = [
        "Jumps", "Base Jumping", "Air_Force_One", "Bearpark_climbing",
        "Bike Polo", "Bus_in_Rock_Tunnel", "car_over_camera",
        "Car_railcrossing", "Cockpit_Landing", "Cooking", "Eiffel Tower",
        "Excavators river crossing", "Fire Domino", "Kids_playing_in_leaves",
        "Notre_Dame", "Paintball", "paluma_jump", "playing_ball",
        "Playing_on_water_slide", "Saving dolphines", "Scuba",
        "St Maarten Landing", "Statue of Liberty", "Valparaiso_Downhill",
    ]
    video_feature_dir, audio_feature_dir = Path(video_feature_dir), Path(audio_feature_dir)
    annotation_dir, output_path = Path(annotation_dir), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    video_model = _load_video_model(video_model_path)
    audio_model = _load_audio_model(audio_model_path, weights_only=True)
    summary_rows = []

    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        for name in video_list:
            print(f"\nProcessing SumMe: {name}")
            video_path = video_feature_dir / f"{name}.npy"
            audio_path = audio_feature_dir / f"{name}.npy"
            mat_path = annotation_dir / f"{name}.mat"
            if not video_path.exists() or not mat_path.exists():
                print("Skipping: video features or annotation file missing")
                continue

            annotation = scipy.io.loadmat(mat_path).get("user_score")
            if annotation is None:
                print(f"Skipping {name}: 'user_score' not found in {mat_path}")
                continue
            rows, summary = _evaluate_one_video(
                video_model, audio_model, video_path, audio_path,
                annotation, "summe", name,
            )
            pd.DataFrame(
                rows, columns=["Video", "User", "F1", "Precision", "Recall"]
            ).to_excel(writer, sheet_name=name[:31], index=False)
            summary_rows.append(summary)
            gc.collect()

        pd.DataFrame(summary_rows).to_excel(
            writer, sheet_name="Summary", index=False
        )
    print(f"\nSumMe multimodal results saved to: {output_path}")


def _decode_hdf5_string(mat_file, ref):
    return "".join(map(chr, mat_file[ref][()].flatten())).replace("\x00", "")


def evaluate_tvsum(video_feature_dir: str, audio_feature_dir: str,
                   annotation_file: str, video_model_path: str,
                   audio_model_path: str, output_path: str):
    video_feature_dir, audio_feature_dir = Path(video_feature_dir), Path(audio_feature_dir)
    annotation_file, output_path = Path(annotation_file), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    video_model = _load_video_model(video_model_path)
    audio_model = _load_audio_model(audio_model_path)
    summary_rows = []

    with h5py.File(annotation_file, "r") as mat:
        tvsum = mat["tvsum50"]
        video_names = [
            _decode_hdf5_string(mat, ref) for ref in tvsum["video"][:, 0]
        ]
        user_annotations = [mat[ref][:] for ref in tvsum["user_anno"][:, 0]]

        with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
            for index, name in enumerate(video_names):
                print(f"\nProcessing TVSum: {name}")
                video_path = video_feature_dir / f"{name}.npy"
                audio_path = audio_feature_dir / f"{name}.npy"
                if not video_path.exists():
                    print("Skipping: video features missing")
                    continue

                rows, summary = _evaluate_one_video(
                    video_model, audio_model, video_path, audio_path,
                    user_annotations[index], "tvsum", name,
                )
                pd.DataFrame(
                    rows, columns=["Video", "User", "F1", "Precision", "Recall"]
                ).to_excel(writer, sheet_name=name[:31], index=False)
                summary_rows.append(summary)
                gc.collect()

            pd.DataFrame(summary_rows).to_excel(
                writer, sheet_name="Summary", index=False
            )
    print(f"\nTVSum multimodal results saved to: {output_path}")

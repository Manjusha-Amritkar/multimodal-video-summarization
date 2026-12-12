"""Run multimodal evaluation on TVSum features and annotations."""

import argparse

from multimodal_evaluation import evaluate_tvsum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-feature-dir", default="data/tvsum/video_features")
    parser.add_argument("--audio-feature-dir", default="data/tvsum/audio_features")
    parser.add_argument("--annotation-file", default="data/tvsum/ydata-tvsum50.mat")
    parser.add_argument("--video-model", default="results/models/video_summarization.keras")
    parser.add_argument("--audio-model", default="results/models/audio_bilstm_attention_tvsumme.keras")
    parser.add_argument("--output", default="results/tvsum_multimodal_results.xlsx")
    args = parser.parse_args()
    evaluate_tvsum(
        args.video_feature_dir, args.audio_feature_dir, args.annotation_file,
        args.video_model, args.audio_model, args.output,
    )


if __name__ == "__main__":
    main()

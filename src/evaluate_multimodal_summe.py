"""Run multimodal evaluation on SumMe features and annotations."""

import argparse

from multimodal_evaluation import evaluate_summe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-feature-dir", default="data/summe/video_features")
    parser.add_argument("--audio-feature-dir", default="data/summe/audio_features")
    parser.add_argument("--annotation-dir", default="data/summe/annotations")
    parser.add_argument("--video-model", default="results/models/video_summarization.keras")
    parser.add_argument("--audio-model", default="results/models/audio_bilstm_attention.keras")
    parser.add_argument("--output", default="results/summe_multimodal_results.xlsx")
    args = parser.parse_args()
    evaluate_summe(
        args.video_feature_dir, args.audio_feature_dir, args.annotation_dir,
        args.video_model, args.audio_model, args.output,
    )


if __name__ == "__main__":
    main()

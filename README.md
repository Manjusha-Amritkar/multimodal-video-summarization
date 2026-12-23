# Reconstruction-Guided Audio-Visual Fusion for Unsupervised Video Summarization

An unsupervised video summarization project that combines visual and audio information to identify important portions of a video and generate a shorter summary.

The project retains the original video-only summarization pipeline and adds an audio feature and reconstruction branch, followed by multimodal score fusion and summary selection.

## Overview

The system has three main stages:

1. **Video branch:** extracts or loads 2048-dimensional frame features and uses a BiLSTM with multi-head attention to reconstruct them.
2. **Audio branch:** converts audio into 13-dimensional MFCC feature sequences and uses a BiLSTM with multi-head attention to reconstruct them.
3. **Multimodal summarization:** calculates reconstruction-error importance scores, aligns audio scores with video frames, fuses the scores, and selects summary segments.

The implementation includes evaluation entry points for the SumMe and TVSum datasets.

## Datasets

The project uses video summarization benchmarks for evaluation and the ESC-50 environmental-sound collection as the documented source for audio data.

### Video datasets

#### SumMe

- **25 consumer videos** depicting real-life scenarios.
- Each video has multiple user-created ground-truth summaries.
- Average video duration is approximately **2 minutes**.
- Used to evaluate generated summaries against human annotations.
- The evaluation code reports precision, recall, and F1-score.

Dataset: [SumMe] (https://www.kaggle.com/datasets/python16/summe-videos-and-tvsum-videos))

#### TVSum

- **50 videos** spanning **10 semantic categories**, including topics such as sports, news, and cooking.
- Each video has importance annotations from **20 users**, using scores from **1 to 5**.
- The evaluation code reads the `ydata-tvsum50.mat` annotation file.

Dataset: [TVSum]((https://github.com/yalesong/tvsum))

### Audio dataset: ESC-50 (Kaggle version)

The audio dataset linked for this project is [Environmental Sound Classification 50 on Kaggle](https://www.kaggle.com/datasets/mmoreaux/environmental-sound-classification-50), which is a processed version of the **ESC-50** environmental sound dataset.

The Kaggle distribution differs in file organization from the original ESC-50 release:

- It contains **50 WAV files**, one file for each sound class.
- Each WAV file concatenates **40 sound recordings**, each **5 seconds** long.
- Therefore, each class-level WAV file is approximately **200 seconds (3 minutes 20 seconds)** long.
- The audio is sampled at **16 kHz**.
- The original recordings cover **50 environmental-sound classes**, grouped broadly into animals, natural soundscapes and water, human non-speech sounds, interior/domestic sounds, and exterior/urban noises.

The original ESC-50 release instead provides **2,000 individual 5-second recordings** in mono WAV format at **44.1 kHz**, with 40 recordings per class and five predefined folds. The Kaggle version concatenates those recordings by class and converts them to 16 kHz WAV files. See the [original ESC-50 repository](https://github.com/karolpiczak/ESC-50) for the dataset description and citation.

**License:** The Kaggle listing identifies the dataset as **CC BY-NC-SA 4.0**. Check the dataset's current license and attribution requirements before redistributing any audio or derived data.

---

## Methodology

### Video feature processing

- Video frames are represented by 2048-dimensional CNN features.
- users must obtain or generate the 2048-dimensional ResNet-50 features before running the video-model training and evaluation scripts
- The existing video model is a BiLSTM with multi-head self-attention.
- The model is trained as a reconstruction model using mean squared error (MSE).
- Video frame importance is calculated from reconstruction error.

The original video training configuration in `src/config.py` includes:

| Parameter | Value |
|---|---:|
| Feature dimension | 2048 |
| Sequence length | 150 |
| Sliding-window stride | 125 |
| Epochs | 50 |
| Batch size | 1 |
| Learning rate | 0.00001 |

### Audio feature processing

- Audio is loaded and resampled to 16 kHz.
- 13 MFCC coefficients are extracted with a hop length of 512.
- MFCC features are normalized per audio file and saved as NumPy arrays.
- Audio training uses overlapping windows of 200 MFCC frames with a stride of 100.

The audio reconstruction model uses:

| Parameter | Value |
|---|---:|
| MFCC feature dimension | 13 |
| BiLSTM units | 64 |
| Attention heads | 2 |
| Window length | 200 |
| Window stride | 100 |
| Epochs | 50 |
| Batch size | 32 |
| Learning rate | 0.0001 |
| Loss | Mean squared error |

Audio importance is calculated from the absolute reconstruction error. Errors from overlapping windows are averaged to obtain frame-level audio importance scores.

### Multimodal fusion and summary selection

The multimodal evaluation implementation:

1. Calculates video reconstruction-error scores.
2. Calculates audio reconstruction-error scores.
3. Aligns audio importance scores to the video-feature timeline.
4. Normalizes the two importance sequences.
5. Combines the normalized importance scores using a weighted late-fusion strategy. The visual and audio weights are configurable and sum to 1.0. In the reported experiments, multiple visual-weight settings (0.50, 0.60, 0.65, 0.70, 0.75, and 0.80) were evaluated, with the best-performing configuration using a visual weight of 0.80 and an audio weight of 0.20.
6. Applies Kernel Temporal Segmentation (KTS).
7. Selects segments using a knapsack-based duration budget.

The current experiment configuration uses a summary-duration ratio of 15% and a KTS penalty of 500. These are experiment settings and may need adjustment for other datasets or protocols.

## Repository Structure

```text
multimodal-video-summarization/
├── data/
│   ├── summe/
│   │   ├── video_features/
│   │   ├── audio_features/
│   │   └── annotations/
│   └── tvsum/
│       ├── video_features/
│       ├── audio_features/
│       └── ydata-tvsum50.mat
├── results/
│   └── models/
├── src/
│   ├── config.py
│   ├── model.py
│   ├── feature_extraction.py
│   ├── train.py
│   ├── evaluate_summe.py
│   ├── evaluate_tvsum.py
│   ├── audio_feature_extraction.py
│   ├── audio_model.py
│   ├── train_audio.py
│   ├── audio_importance.py
│   ├── multimodal_evaluation.py
│   ├── evaluate_multimodal_summe.py
│   ├── evaluate_multimodal_tvsum.py
│   └── utils.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

Dataset files, extracted features, trained model checkpoints, and generated evaluation results are not included in the repository.

### Description of Main Source Files

| File | Description |
|---|---|
| `config.py` | Defines model and video-training configuration parameters. |
| `model.py` | Implements the visual BiLSTM reconstruction model with multi-head attention. |
| `feature_extraction.py` | Prepares sliding-window sequences from precomputed visual feature arrays. |
| `train.py` | Trains the visual reconstruction model. |
| `audio_feature_extraction.py` | Extracts MFCC features from audio files. |
| `audio_model.py` | Implements the audio BiLSTM reconstruction model with multi-head attention. |
| `train_audio.py` | Trains the audio reconstruction model. |
| `audio_importance.py` | Estimates audio importance scores from reconstruction errors. |
| `multimodal_evaluation.py` | Implements multimodal importance fusion and summary evaluation. |
| `evaluate_multimodal_summe.py` | Evaluates the multimodal framework on SumMe. |
| `evaluate_multimodal_tvsum.py` | Evaluates the multimodal framework on TVSum. |
| `utils.py` | Contains supporting evaluation and summary-generation functions.


## Installation

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows CMD:

```cmd
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

TensorFlow GPU acceleration depends on the TensorFlow, CUDA, cuDNN, and NVIDIA driver versions installed on the machine. CPU execution may also be used.

## Experimental Environment

The framework was implemented using Python 3.10 and TensorFlow/Keras 2.10. The experiments were conducted on a system equipped with an AMD Ryzen 7 processor, 24 GB RAM, a 500 GB NVMe SSD, and an NVIDIA GeForce RTX 4050 GPU with 6 GB VRAM. The operating system used was Windows 11.

For reproducibility, the software versions, hardware configuration, and relevant training parameters should be recorded when running the experiments. GPU execution depends on the installed TensorFlow, CUDA, cuDNN, and NVIDIA driver versions.

## Preparing Features

### Video features

The video training and evaluation scripts expect precomputed NumPy feature files. Each video feature file should contain a two-dimensional array with shape:

```text
(number_of_frames, 2048)
```

Use the feature extraction and data preparation workflow appropriate to the dataset. The original repository's `src/feature_extraction.py` creates sliding windows from already-extracted feature arrays; it does not extract CNN features from raw video files.

### Audio features

Place the source audio files in a directory and run:

```bash
python src/audio_feature_extraction.py \
    --input-dir path/to/audio_files \
    --output-dir data/audio_features
```

Windows CMD example:

```cmd
python src/audio_feature_extraction.py --input-dir path\to\audio_files --output-dir data\audio_features
```

Each audio file produces a `.npy` file containing MFCC features with shape:

```text
(number_of_mfcc_frames, 13)
```

Ensure that feature filenames correspond to the video names used by the evaluation scripts.

## Training

### Train the video model

Configure the feature directories and training settings in `src/config.py`, then run:

```bash
python src/train.py
```

The default video model output path is configured by `MODEL_SAVE_PATH` in `src/config.py`.

### Train the audio model

Prepare MFCC `.npy` files, then run:

```bash
python src/train_audio.py \
    --feature-dir data/audio_features \
    --model-path results/models/audio_bilstm_attention.keras \
    --history-path results/audio_train_history.npy
```

The audio training script trains on sliding windows generated from the MFCC files in the specified directory. It saves the trained Keras model and training history.

## Evaluation

### Video-only evaluation

The original video-only evaluation scripts are retained:

```bash
python src/evaluate_summe.py
python src/evaluate_tvsum.py
```

Review the dataset and model paths in the corresponding scripts and configuration before running them.

### Multimodal SumMe evaluation

```bash
python src/evaluate_multimodal_summe.py \
    --video-feature-dir data/summe/video_features \
    --audio-feature-dir data/summe/audio_features \
    --annotation-dir data/summe/annotations \
    --video-model results/models/video_summarization.keras \
    --audio-model results/models/audio_bilstm_attention.keras \
    --output results/summe_multimodal_results.xlsx
```

### Multimodal TVSum evaluation

```bash
python src/evaluate_multimodal_tvsum.py \
    --video-feature-dir data/tvsum/video_features \
    --audio-feature-dir data/tvsum/audio_features \
    --annotation-file data/tvsum/ydata-tvsum50.mat \
    --video-model results/models/video_summarization.keras \
    --audio-model results/models/audio_bilstm_attention_tvsumme.keras \
    --output results/tvsum_multimodal_results.xlsx
```

The command-line paths are examples and should be changed to match the files available locally. Evaluation requires the corresponding feature arrays, annotation files, and compatible trained model checkpoints.

## Expected Outputs

The training scripts save the trained reconstruction models and training-history information to the configured output directories. The evaluation scripts generate Excel workbooks containing per-video and per-user precision, recall, and F1-score results.

The output locations and filenames can be modified through the command-line arguments or configuration settings. Users should ensure that the required datasets, feature arrays, annotations, and compatible model checkpoints are available before running the evaluation scripts.

## Results and Evaluation Notes

The evaluation scripts export per-video and per-user precision, recall, and F1 values to Excel workbooks.

The multimodal evaluation code uses a segment-overlap precision/recall/F1 calculation implemented in `src/utils.py`. This is the metric implemented by this repository; it should not automatically be described as identical to every standard SumMe or TVSum benchmark evaluation protocol.

## Reproducibility

To reproduce the experiments reported in the associated research article, use the dataset versions, preprocessing settings, model configurations, and evaluation procedures described in the manuscript.

The following experimental settings should be kept consistent:

- Visual feature dimension: 2048.
- Audio feature dimension: 13 MFCC coefficients.
- Audio sampling rate: 16 kHz.
- Audio window length and stride: 200 and 100 MFCC frames, respectively.
- Visual model sequence length and stride: 150 and 125 frames, respectively.
- Audio model: BiLSTM with 64 units and 2 attention heads.
- Audio model training: 50 epochs, batch size 32, learning rate 0.0001, and mean squared error loss.
- Fusion weights: evaluate the configurations specified in the research article.
- Summary duration: 15% of the original video duration.
- KTS penalty: 500.

The visual reconstruction model is reused from the previously trained visual-only framework. The corresponding trained visual-model checkpoint must therefore be provided or generated before multimodal evaluation.

For exact reproduction, users should also use the same dataset annotations, audio/video feature alignment, model checkpoints, and segment-overlap evaluation procedure described in the manuscript.

## Limitations

- Datasets, raw media, extracted features, and trained checkpoints are not distributed in this repository.
- Audio/video alignment uses the feature timeline and duration-based mapping implemented in the source code. Alignment quality depends on the correspondence between the audio and video files.
- Evaluation requires model checkpoints compatible with the model-loading method used by the selected evaluation script.
- The source code and documented commands should be validated in the target environment with the required datasets and checkpoints before reporting experimental results.

## Dataset references

## References

1. SumMe dataset: Gygli et al., "Creating Summaries from User Videos," ECCV, 2014. Dataset record: https://doi.org/10.5281/zenodo.4884870.

2. TVSum dataset: Song et al., "TVSum: Summarizing Web Videos Using Titles," IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2015. Original dataset repository: https://github.com/yalesong/tvsum.

3. ESC-50 dataset: Piczak, K. J. (2015). "ESC: Dataset for Environmental Sound Classification." Proceedings of the 23rd ACM International Conference on Multimedia, pp. 1015–1018. https://doi.org/10.1145/2733373.2806390.

4. AV-ReTAS implementation: https://github.com/Manjusha-Amritkar/multimodal-video-summarization.


## License

See the `LICENSE` file for license information.

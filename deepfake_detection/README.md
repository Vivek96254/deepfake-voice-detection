# Deepfake Voice Detection — Comparative Study

> **"Comparative Analysis of Classical, Spectrogram-Based, and Self-Supervised Models for Deepfake Voice Detection"**

A research-grade PyTorch project that benchmarks three model families on the **ASVspoof 2019 Logical Access** dataset, evaluating each on Accuracy, ROC-AUC, EER, min-DCF, per-attack breakdown, training time, and model size.

---

## Models Compared

| # | Model | Feature | Backbone |
|---|---|---|---|
| 1 | **MFCC + SVM** | 40 MFCC + delta + delta-delta -> mean+var pooling (240-dim) | RBF SVM (`sklearn`, balanced class weighting) |
| 2 | **CNN on Mel Spectrogram** | 128-band normalised log-Mel (1024 FFT, 256 hop) | N x ConvBlock + SpatialDropout + GAP |
| 3 | **Wav2Vec2 Fine-tune** | Raw waveform (length-aware normalisation + attention mask) | `facebook/wav2vec2-base` + LLRD + classification head |

---

## Dataset

**ASVspoof 2019 — Logical Access (LA)**

Downloaded via [kagglehub](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset):

```python
import kagglehub
path = kagglehub.dataset_download("awsaf49/asvpoof-2019-dataset")
```

### Split Sizes

| Split | Bonafide | Spoof | Total | Role |
|---|---|---|---|---|
| train | 2,580 | 22,800 | 25,380 | Training |
| dev | 2,548 | 22,296 | 24,844 | Validation / Early stopping / SVM grid search |
| **eval** | **7,355** | **63,882** | **71,237** | **Test (reported metrics)** |

- All audio resampled to **16 kHz** (resamplers are cached per sample-rate pair)
- Clips padded / truncated to **4 seconds**
- Labels: `bonafide -> 0`, `spoof -> 1`
- Class imbalance (~1:9) handled via `pos_weight` (CNN, Wav2Vec2) and `class_weight='balanced'` (SVM)

---

## Project Structure

```
deepfake_detection/
│
├── data/
│   ├── __init__.py
│   └── dataset.py              # Protocol parser, Dataset classes, factory
│                                # (supports return_length for attention masks)
│
├── configs/
│   ├── svm_config.yaml         # MFCC + SVM hyperparameters + grid search
│   ├── cnn_config.yaml         # CNN architecture + training settings
│   └── wav2vec_config.yaml     # Wav2Vec2 backbone + LLRD + grad accumulation
│
├── models/
│   ├── __init__.py
│   ├── mfcc_svm.py             # StandardScaler -> SVC pipeline (class_weight='balanced')
│   ├── cnn_model.py            # N x ConvBlock + SpatialDropout2d + GAP + FC
│   └── wav2vec_model.py        # Wav2Vec2Model + masked mean-pool + classification head
│
├── utils/
│   ├── __init__.py
│   ├── audio_processing.py     # load_audio (cached resampler), pad_or_truncate,
│   │                           # load_and_preprocess, load_and_preprocess_with_length
│   ├── feature_extraction.py   # MFCCExtractor (delta + delta-delta),
│   │                           # MelSpectrogramExtractor (per-sample normalisation),
│   │                           # Wav2Vec2FeatureProcessor
│   ├── metrics.py              # compute_eer (interpolated), compute_min_dcf,
│   │                           # compute_metrics, compute_metrics_per_attack
│   ├── training.py             # set_seed, get_worker_init_fn, EarlyStopping,
│   │                           # train_one_epoch, evaluate (with AMP support)
│   └── visualization.py        # ROC, DET, confusion matrix, per-attack EER bar chart,
│                                # training curves, comparison table
│
├── experiments/
│   ├── __init__.py
│   ├── train_svm.py            # SVM runner + grid search + feature caching
│   ├── train_cnn.py            # CNN runner + optional AMP
│   └── train_wav2vec.py        # Wav2Vec2 runner + LLRD + gradient accumulation
│                                # + length-aware collate + attention masks
│
├── results/                    # Auto-created — JSON results, model checkpoints
│   ├── cache/                  # Auto-created — cached MFCC feature matrices
│   └── plots/                  # Auto-created — all PNG figures
│
├── main.py                     # Master orchestrator — runs all 3 models
├── full_pipeline.ipynb         # Single notebook with entire project (all code + configs)
└── requirements.txt            # Pinned with compatible-release (~=) versions
```

---

## Installation

```bash
pip install -r requirements.txt
```

**Key dependencies:**

| Package | Purpose |
|---|---|
| `torch`, `torchaudio` | Deep learning, audio transforms |
| `transformers`, `accelerate` | Wav2Vec2 backbone |
| `scikit-learn`, `joblib` | SVM, metrics, model persistence |
| `librosa` | MFCC + delta extraction |
| `scipy` | DET curve (normal deviate scale) |
| `matplotlib`, `seaborn` | Visualisation |
| `kagglehub` | Dataset download |
| `pyyaml` | Config loading |

All versions are pinned with compatible-release operators (`~=`) in `requirements.txt` for reproducibility.

---

## Usage

### Option 1: Jupyter Notebook (all-in-one)

A single notebook **`full_pipeline.ipynb`** contains the entire project: data loading, all three models, training, evaluation, and visualization. No need to run separate scripts — just run the cells in order.

1. Open `deepfake_detection/full_pipeline.ipynb` in Jupyter or VS Code.
2. In the first code cell, set `KAGGLE_PATH` to your ASVspoof 2019 dataset path (or leave `None` to auto-download via `kagglehub`).
3. Run all cells from top to bottom. The last cell runs all three models (SVM, CNN, Wav2Vec2) and writes results to `results/`.
4. To run only specific models, set `MODELS_TO_RUN = ["svm", "cnn"]` or `["wav2vec"]` in the final cell before running it.

Run the notebook from the `deepfake_detection/` directory (or from the repo root; the notebook will detect it).

### Option 2: Command line (main.py)

### Run All Three Models

```bash
cd deepfake_detection
python main.py --kaggle_path /path/to/asvpoof-2019-dataset
```

### Run Selectively

**Notebook:** In `full_pipeline.ipynb`, set `MODELS_TO_RUN = ["svm", "cnn"]` or `["wav2vec"]` in the last cell.

**CLI:**

```bash
# Only SVM and CNN
python main.py --kaggle_path /path/to/dataset --models svm cnn

# Only Wav2Vec2
python main.py --kaggle_path /path/to/dataset --models wav2vec
```

### Auto-download Dataset

```bash
python main.py --download
```

### Run Individual Experiments

```bash
python experiments/train_svm.py \
    --kaggle_path /path/to/dataset \
    --config configs/svm_config.yaml

python experiments/train_cnn.py \
    --kaggle_path /path/to/dataset \
    --config configs/cnn_config.yaml

python experiments/train_wav2vec.py \
    --kaggle_path /path/to/dataset \
    --config configs/wav2vec_config.yaml
```

### Logging Verbosity

```bash
python main.py --kaggle_path /path --log_level DEBUG
```

---

## Configuration

All hyperparameters live in `configs/` — edit YAML files without touching code.

### `svm_config.yaml` — key fields

```yaml
audio:
  n_mfcc: 40
mfcc:
  n_fft: 2048
  hop_length: 512
  n_mels: 128
  use_delta: true             # first-order delta MFCCs
  use_delta_delta: true       # second-order delta MFCCs
feature_pooling: "mean_var"   # produces 240-dim vector (40 x 3 coeff x 2 stats)
svm:
  kernel: "rbf"
  C: 1.0
  gamma: "scale"
  class_weight: "balanced"    # handle ~1:9 class imbalance
  grid_search: true           # tune C & gamma on dev set
  grid_search_C: [0.1, 1.0, 10.0]
  grid_search_gamma: ["scale", "auto"]
```

### `cnn_config.yaml` — key fields

```yaml
mel:
  n_mels: 128
  n_fft: 1024
  hop_length: 256
  normalize: true             # per-sample mean/std normalisation
architecture:
  conv_channels: [32, 64, 128, 256]
  dropout: 0.3
  spatial_dropout: 0.1        # Dropout2d between conv blocks
training:
  learning_rate: 0.0001
  batch_size: 32
  epochs: 40
  use_fp16: false             # optional mixed-precision
```

### `wav2vec_config.yaml` — key fields

```yaml
backbone:
  name: "facebook/wav2vec2-base"
  freeze_feature_extractor: true
  freeze_transformer_layers: 0
training:
  learning_rate: 1.0e-5
  batch_size: 8
  epochs: 15
  gradient_accumulation_steps: 4   # effective batch size = 32
  llrd_decay: 0.95                 # layer-wise learning rate decay
use_fp16: true
```

---

## Metrics

All metrics are computed on the **eval (test) split only**. Early stopping and grid search use only the **dev split**.

| Metric | Description |
|---|---|
| **Accuracy** | Hard-label accuracy at 0.5 threshold |
| **Accuracy @ EER** | Accuracy at the EER decision threshold |
| **Balanced Accuracy** | Mean per-class recall at the EER threshold |
| **ROC-AUC** | Area under the ROC curve |
| **EER** | Equal Error Rate — interpolated threshold where FPR = FNR |
| **min-DCF** | Normalised minimum Detection Cost Function (p_target=0.05) |
| **Per-attack EER** | EER computed per spoofing algorithm (A07–A19) |
| **Training Time** | Wall-clock seconds from first batch to last |
| **Model Size** | Dtype-aware parameter size in MB |
| **# Parameters** | Trainable parameter count (SVM: SV-based estimate) |

EER is computed via **linear interpolation** at the FPR=FNR crossing point:

```python
fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
fnr = 1.0 - tpr
diff = fpr - fnr
sign_changes = np.where(np.diff(np.sign(diff)))[0]
idx = sign_changes[0]
alpha = diff[idx] / (diff[idx] - diff[idx + 1])
eer = fpr[idx] + alpha * (fpr[idx + 1] - fpr[idx])
```

---

## Outputs

After a full run, `results/` contains:

```
results/
├── mfcc_svm_model.joblib           # Fitted SVM pipeline
├── cnn_melspec_model.pt            # Best CNN checkpoint
├── wav2vec2_model.pt               # Best Wav2Vec2 checkpoint
│
├── mfcc_svm_results.json           # Per-model metrics + per-attack EER
├── cnn_melspec_results.json
├── wav2vec2_results.json
├── all_results.json                # Combined comparison
│
├── experiment.log                  # Full run log (with library versions)
│
├── cache/                          # Cached MFCC feature matrices (.npz)
│   ├── mfcc_train_<hash>.npz
│   ├── mfcc_dev_<hash>.npz
│   └── mfcc_eval_<hash>.npz
│
└── plots/
    ├── svm_roc_curve.png
    ├── svm_det_curve.png
    ├── svm_confusion_matrix.png
    ├── svm_per_attack_eer.png
    ├── cnn_roc_curve.png
    ├── cnn_det_curve.png
    ├── cnn_confusion_matrix.png
    ├── cnn_per_attack_eer.png
    ├── cnn_training_curves.png
    ├── wav2vec_roc_curve.png
    ├── wav2vec_det_curve.png
    ├── wav2vec_confusion_matrix.png
    ├── wav2vec_per_attack_eer.png
    ├── wav2vec_training_curves.png
    └── comparison_table.png
```

### Example `all_results.json`

```json
[
  {
    "model": "mfcc_svm",
    "accuracy": 0.8912,
    "accuracy_at_eer": 0.9284,
    "balanced_accuracy": 0.9280,
    "auc": 0.9340,
    "eer": 0.0721,
    "eer_threshold": 0.4831,
    "min_dcf": 0.1923,
    "training_time_seconds": 142.3,
    "model_size_mb": 18.4,
    "n_params": 95041,
    "per_attack_eer": { "A07": {"eer": 0.0012}, "..." : "..." }
  }
]
```

---

## CNN Architecture

```
Input (B, 1, 128, 251)  — normalised log-Mel spectrogram
  │
  ├─ ConvBlock(1  -> 32)    Conv3x3 -> BN -> ReLU -> MaxPool2x2
  ├─ SpatialDropout2d(0.1)
  ├─ ConvBlock(32 -> 64)    Conv3x3 -> BN -> ReLU -> MaxPool2x2
  ├─ SpatialDropout2d(0.1)
  ├─ ConvBlock(64 -> 128)   Conv3x3 -> BN -> ReLU -> MaxPool2x2
  ├─ SpatialDropout2d(0.1)
  ├─ ConvBlock(128-> 256)   Conv3x3 -> BN -> ReLU -> MaxPool2x2
  ├─ SpatialDropout2d(0.1)
  │
  ├─ GlobalAveragePool      (B, 256, H, W) -> (B, 256)
  ├─ Dropout(0.3)
  └─ Linear(256 -> 1)       raw logit -> BCEWithLogitsLoss
```

## Wav2Vec2 Architecture

```
Input (B, T)  raw waveform + attention_mask (B, T)
  │
  ├─ Length-aware normalisation    (per-utterance, padding excluded)
  ├─ CNN Feature Extractor         (frozen)   -> (B, 499, 512)
  ├─ Transformer Encoder x12       (LLRD)     -> (B, 499, 768)
  ├─ Masked Temporal Mean Pool     (ignores padded positions) -> (B, 768)
  ├─ Linear(768 -> 256) -> ReLU -> Dropout
  └─ Linear(256 -> 1)   raw logit -> BCEWithLogitsLoss
```

---

## Key Design Decisions

### Class Imbalance Handling

The dataset has a ~1:9 bonafide:spoof ratio. This is handled per model:
- **SVM**: `class_weight='balanced'` in sklearn SVC
- **CNN / Wav2Vec2**: `pos_weight` in `BCEWithLogitsLoss` (inverse frequency ratio)

### Wav2Vec2 Padding Strategy

Audio clips shorter than 4 seconds are zero-padded. To prevent padded silence from corrupting learned representations:
1. Normalisation is computed **only over the valid (non-padded) region**
2. An `attention_mask` is passed to the Wav2Vec2 encoder
3. The classification head uses **masked mean pooling**, excluding padded timesteps

### SVM Hyperparameter Selection

The dev set is used for grid search over `C` and `gamma`. The best configuration (lowest dev EER) is selected, then the final model is retrained on the training set and evaluated on the eval set.

### Feature Caching

MFCC features are cached to `results/cache/` as `.npz` files keyed by a hash of the extraction config. Subsequent runs skip extraction entirely.

---

## Reproducibility

- Global seed (`seed: 42`) set for Python `random`, NumPy, PyTorch, and CUDA
- `torch.backends.cudnn.deterministic = True`, `benchmark = False`
- `PYTHONHASHSEED` fixed via environment variable
- DataLoader workers seeded deterministically via `worker_init_fn`
- Official fixed train/dev/eval splits — no random splitting
- Hardware + library versions (torch, torchaudio, transformers, sklearn, librosa) logged at experiment start
- All results serialised to JSON with full hyperparameter records
- Dependencies pinned with compatible-release (`~=`) operators in `requirements.txt`

---

## Hardware

- GPU is auto-detected; falls back to CPU gracefully
- Wav2Vec2 training supports **mixed-precision (FP16)** via `use_fp16: true`
- CNN training optionally supports FP16 via `training.use_fp16: true`
- Gradient accumulation (Wav2Vec2) simulates larger batch sizes on limited VRAM
- Recommended: GPU with >= 8 GB VRAM for Wav2Vec2; CNN runs fine on 4 GB

---

## Citation

```bibtex
@inproceedings{wang2020asvspoof,
  title     = {ASVspoof 2019: A large-scale public database of
               synthesized, converted and replayed speech},
  author    = {Wang, Xin and others},
  booktitle = {Computer Speech \& Language},
  year      = {2020}
}
```

# ByteTrack-DMA-LTC Motion Tracker

A multi-object tracking (MOT) framework built on **YOLOX** and **ByteTrack**, extending standard Kalman + IoU association with **Dynamic Motion-Appearance Fusion (DMA)**, **continuous-time LTC/CfC non-linear motion residual refinement**, dual ReID backends (**torchreid/OSNet** and **FastReID** in FP16), and integrated **TrackEval** HOTA benchmarking.

<p align="center">
  <img src="assets/architecture.png" alt="ByteTrack-DMA-LTC Motion Tracker Architecture" width="100%"/>
</p>

## Key Contributions

- **Dynamic Motion-Appearance Fusion (DMA)** (`yolox/DMA/`, `tools/track_dma.py`): Replaces fixed motion/appearance blending with a learned per-pair dynamic weight $w_{ij} \in (0, 1)$ computed from 6 curated motion, uncertainty, appearance, and tracklet features (`motion_cost`, `mahalanobis_norm`, `cov_trace_log`, `cosine_dist`, `bbox_area_log`, `tracklet_len_norm`). Supports LightGBM (recommended), PyTorch MLP (`DynamicWeightNet`), XGBoost, Random Forest, and Logistic Regression.
- **LTC / CfC Motion Residual Predictor** (`yolox/tracker/ltc_motion.py`, `yolox/tracker/byte_tracker_ltc.py`): A lightweight Closed-form Continuous-time (CfC) / Liquid Time-Constant network with native frame-delta ($\Delta t$) gating over a 16-frame history that refines the Kalman Filter state prior $(\hat{x}_t, P_t)$ with a non-linear bounding-box residual $\Delta x_t$ and calibrated uncertainty inflation.
- **Dual FP16 ReID Backends** (`yolox/tracker/reid.py`): Vectorized batch feature extraction supporting both **torchreid (OSNet)** and **FastReID** (`fast-reid/`) with consolidated GPU-to-CPU synchronization for faster inference.
- **Unified Evaluation & Ablation Suite** (`tools/track_dma.py`, `tools/eval_hota.py`, `Makefile`): Evaluates CLEAR MOT (MOTA, IDF1, IDs) and HOTA (HOTA, DetA, AssA) via bundled `TrackEval/`, plus automated ablation scripts for ML families and DMA feature subsets (`sweep_gbm/`).

For the mathematical formulation of the baseline tracker and the LTC extension, see [`bytetrack_math.pdf`](bytetrack_math.pdf) (source: [`bytetrack_math.tex`](bytetrack_math.tex)).

---

## Architecture Overview

The tracking pipeline operates in three stages per video frame:

1. **Detection & Confidence Split**
   Each frame is processed by the detector (e.g., YOLOX-s / YOLOX-x in FP16, or Ultralytics YOLO via `--yolo-weights`) and split by confidence threshold $\tau$ (`--track_thresh`) into **High-Score** and **Low-Score** detections.

2. **Stage 1 — High-Score Association (DMA Dynamic Fusion)**
   - Extracts appearance embeddings (OSNet via `torchreid` or FastReID) and pairwise motion/uncertainty cues (IoU, Mahalanobis distance, $\log \mathrm{tr}(P)$) for active/lost tracks and high-score detections.
   - Feeds the 6-D pairwise feature vector into the DMA model (e.g., LightGBM or `DynamicWeightNet`) to predict $w_{ij} \in (0, 1)$ and form the adaptive pairwise cost matrix:
     $$C_{ij} = w_{ij} C_m(i, j) + (1 - w_{ij}) C_r(i, j)$$
   - Solves assignment with Hungarian matching into matched tracks ($T_{\text{match}}$), unmatched detections ($D_{\text{remain}} \rightarrow$ new tracks), and unmatched tracks ($T_{\text{remain}}$).

3. **Stage 2 — Low-Score IoU Recovery**
   - Applies ByteTrack's second-stage IoU matching between $T_{\text{remain}}$ and low-score detections to recover occluded or blurred objects.
   - Unmatched tracks are retained in the lost pool for up to `--track_buffer` frames (default `30`) before deletion.

4. **Stage 3 — Temporal Prediction Loop (LTC/CfC Motion Refinement)**
   - Active and retained lost tracks in track memory advance through the linear Kalman Filter prior $(\hat{x}_t, P_t)$.
   - When a track has accumulated sufficient motion history (`--ltc_min_history`, up to 16 frames), the **LTC/CfC predictor** outputs a non-linear state residual $\Delta x_t$ and variance correction to produce refined track predictions for frame $t + 1$.

---

## Benchmark & Ablation Results

Results below summarize module and fusion-model ablations recorded in [`MOT.md`](MOT.md).

### 1. Module Ablation on MOT17

| Method | HOTA | DetA | AssA | MOTA | IDF1 | FPS | Params | FLOPs (G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (ByteTrack) | 77.63 | **79.32** | 76.48 | 90.18 | 86.22 | **16.19** | 99.00M | 793.21 |
| + ReID | 78.10 | 79.11 | 77.57 | 90.26 | 87.16 | 7.87 | 124.37M | 800.21 |
| + LTC | 77.92 | 78.99 | 77.19 | 90.40 | 87.35 | 6.54 | 99.40M | 793.22 |
| + DMA | **78.40** | 79.13 | **78.12** | 90.22 | **88.08** | 3.85 | 124.37M | 800.21 |
| + LTC + DMA | 78.01 | 79.23 | 77.12 | **90.55** | 87.68 | 2.06 | 124.76M | 800.21 |

### 2. Module Ablation on SportsMOT

| Method | HOTA | DetA | AssA | MOTA | IDF1 | FPS | Latency | Params | FLOPs (G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (ByteTrack) | 68.92 | 80.62 | 58.95 | 97.46 | 77.82 | **16.93** | **59.06 ms** | 99.00M | 793.21 |
| + ReID | 72.34 | 80.77 | 64.82 | 96.99 | **83.68** | 11.69 | 85.57 ms | 124.37M | 800.21 |
| + LTC | 74.28 | 87.68 | 62.96 | 97.71 | 76.90 | 15.42 | 64.87 ms | 99.40M | 793.22 |
| + DMA | 71.71 | 80.96 | 63.55 | 97.56 | 82.30 | 8.71 | 114.82 ms | 124.37M | 800.21 |
| **+ LTC + DMA** | **78.15** | **88.16** | **69.30** | **98.19** | 82.78 | 8.32 | 120.19 ms | 124.76M | 800.21 |

> On **SportsMOT**, combining **LTC + DMA** improves **HOTA by +9.23** (`68.92 → 78.15`) and **AssA by +10.35** (`58.95 → 69.30`) over the ByteTrack baseline.

### 3. DMA Fusion Model Family Comparison (MOT17)

| DMA Predictor | HOTA | DetA | AssA | MOTA | IDF1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost | 73.23 | 77.87 | 69.45 | 88.60 | 79.30 |
| Logistic Regression | 76.99 | 78.86 | 75.66 | 90.00 | 86.20 |
| MLP (`DynamicWeightNet`) | 77.89 | 79.12 | 77.14 | **90.30** | 86.90 |
| Random Forest | 77.97 | 79.07 | **77.34** | 90.20 | **87.50** |
| **LightGBM** | **78.42** | **79.16** | 77.14 | **90.30** | 86.90 |

For inference profiling and optimization notes across FastReID, torchreid/OSNet, DMA feature extraction, and LTC, see [`optimize.md`](optimize.md). Feature selection sweep results are stored in [`sweep_gbm/`](sweep_gbm/).

---

## Repository Structure

```text
.
├── assets/                     # Architecture diagram
├── bytetrack_math.pdf / .tex   # Mathematical documentation for ByteTrack & LTC
├── datasets/                   # Dataset path helpers (place MOT17 / SportsMOT / DanceTrack here)
├── deep-person-reid/           # Vendored torchreid (OSNet ReID backend)
├── docs/                       # Additional technical docs (xLSTM motion Kalman notes)
├── exps/
│   ├── default/                # Standard YOLOX detector configs
│   └── example/                # MOT17, MOT20, SportsMOT, DanceTrack & MuseumVisitors configs
├── fast-reid/                  # Vendored FastReID (optional ReID backend)
├── sweep_gbm/                  # LightGBM feature ablation JSON results (MOT17 & SportsMOT)
├── tools/                      # Training, tracking, dataset conversion, HOTA eval & demo scripts
├── TrackEval/                  # Vendored TrackEval for HOTA / DetA / AssA evaluation
├── yolox/
│   ├── core/ data/ evaluators/ exp/ layers/ models/ utils/   # YOLOX detector
│   ├── DMA/                    # Dynamic Motion-Appearance fusion (data gen, LightGBM/MLP/XGB/sklearn)
│   ├── tracker/                # ByteTrack + KalmanFilter + LTC/CfC + xLSTM + ReID extractors
│   ├── tracker_reid/           # Standalone ReID-fused tracker variant
│   ├── xlstm/                  # Experimental sLSTM/xLSTM trajectory predictor
│   ├── deepsort_tracker/ | sort_tracker/ | motdt_tracker/    # Baseline comparison trackers
│   └── tracking_utils/
├── Makefile                    # Quick tracking & tuning shortcuts
├── MOT.md                      # Ablation metrics log
├── idea_DMA.md                 # DMA design notes
├── KAGGLE.md                   # Kaggle setup & MOT17 walkthrough
├── LTC_MOTION_KAGGLE.md        # LTC training & evaluation walkthrough
├── optimize.md                 # Inference profiling & optimization log
└── requirements.txt
```

---

## Installation

Python >= 3.10 with CUDA-enabled PyTorch is recommended.

```bash
git clone https://github.com/potatips/ByteTrack-DMA-LTC-Motion-Tracker.git
cd ByteTrack-DMA-LTC-Motion-Tracker

pip install -r requirements.txt
python setup.py develop
```

Notes:
- `requirements.txt` pins `numpy<2` for compatibility with `motmetrics` and includes `lightgbm` and `xgboost` for DMA fusion.
- Both `deep-person-reid/` (OSNet) and `fast-reid/`, as well as `TrackEval/`, are vendored directly in this repository.
- If you run Optuna hyperparameter tuning (`yolox/DMA/tune_gbm.py`, `tune_xgb.py`, `tune_sklearn.py`), install `optuna` (`pip install optuna`).
- For Kaggle environments, see [`KAGGLE.md`](KAGGLE.md) and `requirements-kaggle.txt`.

---

## Data Preparation

Place datasets under `datasets/` (e.g., `datasets/mot`, `datasets/sportmot`, `datasets/dancetrack`, `datasets/MuseumVisitors`) and convert annotations to COCO format as needed:

```bash
# MOT17 / MOT20 / CrowdHuman / Cityperson / ETHZ
python tools/convert_mot17_to_coco.py
python tools/convert_mot20_to_coco.py
python tools/convert_crowdhuman_to_coco.py
python tools/convert_cityperson_to_coco.py
python tools/convert_ethz_to_coco.py

# SportsMOT / DanceTrack / MuseumVisitors
python tools/convert_sportsmot_to_coco.py
python tools/convert_dance_to_coco.py
python tools/prepare_museum_mot.py
```

Pretrained ByteTrack detector checkpoints can be downloaded to `pretrained/` via:

```bash
python tools/download_bytetrack_weights.py --name ablation --output-dir pretrained
# Supported --name choices: ablation, mot17_x, mot17_m
```

---

## Training

### 1. YOLOX Detector

```bash
# Example: train YOLOX-s on SportsMOT
python tools/train.py -f exps/example/mot/yolox_s_sportsmot.py -d 1 -b 16 --fp16 -o -c pretrained/yolox_s.pth

# Example: train YOLOX-s on MOT17 train_half
python tools/train.py -f exps/example/mot/yolox_s_mot17_half.py -d 1 -b 16 --fp16 -o -c pretrained/yolox_s.pth
```

### 2. LTC / CfC Motion Residual Model

Trains a 2-layer CfC/LTC residual model from ground-truth track histories (`datasets/mot/train` or `datasets/sportmot/train`):

```bash
python tools/train_ltc_motion.py \
  --data-root datasets/mot/train \
  --output pretrained/ltc_motion_mot17.pth \
  --epochs 30 \
  --batch-size 512 \
  --hidden-size 128 \
  --num-layers 2 \
  --target-normalization standard \
  --split-mode half
```

See [`LTC_MOTION_KAGGLE.md`](LTC_MOTION_KAGGLE.md) for additional training flags and multi-GPU (`--data-parallel`) options.

### 3. DMA Fusion Model

Generate pairwise training features from ground-truth sequences, then train or tune LightGBM (or MLP / XGBoost / sklearn):

```bash
# 1) Generate pairwise (track, detection) features
python -m yolox.DMA.generate_data \
  --seq-dirs datasets/mot/train/MOT17-02-FRCNN datasets/mot/train/MOT17-04-FRCNN \
  --out-dir datasets/mot17_dma_train \
  --fast-reid-config fast-reid/configs/MOT17/sbs_S50.yml \
  --reid-weights reid_weights/mot17_sbs_S50.pth

# 2) Train LightGBM DMA model (or tune with Optuna via tune_gbm.py / `make tune`)
python -m yolox.DMA.train_gbm \
  --data-dir datasets/mot17_dma_train \
  --out-dir dma_weights/gbm_mot17

# Optional: Optuna hyperparameter search
python -m yolox.DMA.tune_gbm \
  --data-dir datasets/mot17_dma_train \
  --out-dir dma_weights/gbm_mot17 \
  --n-trials 500 --device cuda

# Optional: train PyTorch MLP DynamicWeightNet
python -m yolox.DMA.train \
  --data-dir datasets/mot17_dma_train \
  --out-dir dma_weights/mlp_mot17
```

Automated ablation runners are also available in [`tools/run_dma_ml_ablation.sh`](tools/run_dma_ml_ablation.sh) and [`tools/run_dma_gbm_ablation.sh`](tools/run_dma_gbm_ablation.sh).

---

## Tracking, Evaluation & Demo

### Quick Evaluation with `Makefile`

The [`Makefile`](Makefile) wraps [`tools/track_dma.py`](tools/track_dma.py) with ready-to-run MOT17 and SportsMOT presets (default targets use **FastReID**; `-torch` targets use **torchreid/OSNet**):

```bash
make help

# MOT17 presets
make track-mot17               # Baseline ByteTrack
make track-mot17-dma           # + ReID (FastReID) + DMA (LightGBM)
make track-mot17-full          # + ReID (FastReID) + DMA (LightGBM) + LTC
make track-mot17-full-torch    # + ReID (OSNet) + DMA (LightGBM) + LTC

# SportsMOT presets
make track-sportsmot
make track-sportsmot-full
make track-sportsmot-full-torch
```

You can override experiment names or append custom flags via `EXPN=<name> ARGS="..."`.

### Direct CLI (`tools/track_dma.py`)

```bash
# Baseline ByteTrack
python tools/track_dma.py \
  -f exps/example/mot/yolox_x_mot17_half.py \
  -c pretrained/bytetrack_x_mot17.pth.tar \
  -b 1 -d 1 --fp16 --fuse

# Full pipeline: YOLOX + OSNet ReID + LightGBM DMA + LTC motion refinement
python tools/track_dma.py \
  -f exps/example/sportmot/yolox_x_sportsmot.py \
  -c pretrained/yolox_x_sports_mix.pth.tar \
  -b 1 -d 1 --fp16 --fuse \
  --with-reid --reid-model osnet_x1_0 --reid-model-path reid_weights/osnet/osnet_x1_0_msmt17_combineall.pth \
  --ml gbm --ml-weights dma_weights/gbm_sportmot/val/dma_gbm_tuned.gbm \
  --ltc-motion-ckpt ltc_weights/ltc_motion_sportsmot.pth
```

To use FastReID instead of OSNet, replace `--reid-model ... --reid-model-path ...` with `--fast-reid --fast-reid-config <cfg.yml> --fast-reid-weights <model.pth>`.

### Standalone HOTA & Pipeline Benchmarking

```bash
# Compute HOTA / DetA / AssA on saved tracking outputs
python tools/eval_hota.py \
  --gt-root datasets/sportmot/val \
  --results-folder YOLOX_outputs/eval_sportsmot_full/track_results

# Benchmark FPS, Latency, FLOPs, and Params across Baseline / +ReID / +DMA / +LTC / +LTC+DMA
python tools/benchmark_pipeline_table.py --dataset sportmot
```

### Video Demo

```bash
python tools/demo_track.py video \
  -f exps/example/mot/yolox_x_mix_det.py \
  -c pretrained/bytetrack_x_mot17.pth.tar \
  --path path/to/video.mp4 \
  --ltc_motion_ckpt pretrained/ltc_motion_mot17.pth \
  --fp16 --fuse --save_result
```

---

## Additional Documentation

- [`bytetrack_math.pdf`](bytetrack_math.pdf) ([`.tex`](bytetrack_math.tex)) — Mathematical specification of ByteTrack and continuous-time LTC motion refinement
- [`LTC_MOTION_KAGGLE.md`](LTC_MOTION_KAGGLE.md) — LTC/CfC motion residual training & inference guide
- [`KAGGLE.md`](KAGGLE.md) — Kaggle notebook setup for MOT17 tracking
- [`optimize.md`](optimize.md) — Detailed profiling and latency optimizations (FastReID, OSNet FP16, DMA vectorization, LTC kernel caching)
- [`docs/xlstm_motion_kalman.md`](docs/xlstm_motion_kalman.md) — Experimental xLSTM motion residual notes

---

## Acknowledgements & Citation

This repository builds upon the following open-source projects and research works:

- **[ByteTrack](https://github.com/ifzhang/ByteTrack)** (Zhang et al., ECCV 2022)
- **[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)** for object detection
- **[Liquid Time-Constant / CfC Networks](https://github.com/raminmh/CfC)** (Hasani et al., *Nature Machine Intelligence*, 2022)
- **[torchreid](https://github.com/KaiyangZhou/deep-person-reid)** and **[FastReID](https://github.com/JDAI-CV/fast-reid)** for ReID embeddings
- **[TrackEval](https://github.com/JonathonLuiten/TrackEval)** for HOTA evaluation

```bibtex
@inproceedings{zhang2022bytetrack,
  title={ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author={Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and Wang, Xinggang},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  year={2022}
}
```

Released under the [MIT License](LICENSE).

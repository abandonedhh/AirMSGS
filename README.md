# AirMSGS

<p align="center">
  <strong>A Multi-Scale Gated Spatiotemporal Framework for Air Quality Prediction</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-1.11.0-ee4c2c">
  <img alt="Task" src="https://img.shields.io/badge/Task-Air%20Quality%20Prediction-green">
  <img alt="Status" src="https://img.shields.io/badge/Paper-Under%20Review-orange">
</p>

This repository provides the PyTorch implementation and visualization code for **AirMSGS**, a multi-scale gated spatiotemporal framework for multi-site air quality prediction.

AirMSGS is designed to model air-quality sequences with complex short-term fluctuations, long-term trends, dynamic spatial correlations, and heterogeneous temporal patterns. It combines multi-scale temporal construction, gated temporal and spatial attention, gated spatiotemporal fusion, and dynamic scale fusion in a unified forecasting framework.

> **Paper:** *AirMSGS: A Multi-Scale Gated Spatiotemporal Framework for Air Quality Prediction*  
> **Current status:** Manuscript under review.

---

## Overview

Air pollution evolves at multiple temporal and spatial scales. Sudden emissions and meteorological disturbances may cause short-term concentration changes, whereas regional transport, seasonal variation, and persistent pollution processes produce longer-term patterns. Meanwhile, dependencies among monitoring stations or cities may change across time and pollution conditions.

AirMSGS addresses these challenges through the following components:

- **Multi-scale temporal construction:** non-overlapping average pooling is applied at multiple temporal scales, followed by linear interpolation to align all scale-specific sequences.
- **Gated temporal attention:** temporal dependencies are modeled while less informative attention responses are adaptively suppressed.
- **Gated spatial attention:** dynamic relationships among monitoring stations or cities are learned at each time step.
- **Spatiotemporal fusion gate:** temporal and spatial representations are adaptively combined rather than simply added or concatenated.
- **Dynamic multi-scale fusion:** sample-dependent weights determine the contribution of each temporal scale.
- **Task-oriented prediction head:** the representation at the latest time step is mapped to the future prediction horizon.

The current implementation uses the tensor convention:

```text
Input:  X     ∈ R^(B × T × N × C)
Output: Y_hat ∈ R^(B × P × N × C_out)
```

where `B` is the batch size, `T` is the historical input length, `N` is the number of monitoring sites or cities, `C` is the number of input variables, and `P` is the prediction length.

---

## Model Architecture

```mermaid
flowchart LR
    A[Air-quality sequence<br/>B × T × N × C] --> B[Input embedding]
    B --> C[Multi-scale temporal construction]

    C --> C1[Scale 1]
    C --> C2[Scale 3]
    C --> C3[Scale 6]
    C --> C4[Scale 12]
    C --> C5[Scale 24]

    C1 --> D1[GSTB]
    C2 --> D2[GSTB]
    C3 --> D3[GSTB]
    C4 --> D4[GSTB]
    C5 --> D5[GSTB]

    D1 --> E[Dynamic multi-scale fusion]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E

    E --> F[Latest-time-step representation]
    F --> G[Linear prediction head]
    G --> H[Future air-quality sequence<br/>B × P × N × C_out]

    subgraph GSTB[Gate-enhanced Spatiotemporal Block]
        T1[Temporal multi-head attention] --> T2[Temporal gate]
        S1[Spatial multi-head attention] --> S2[Spatial gate]
        T2 --> ST[Spatiotemporal fusion gate]
        S2 --> ST
        ST --> FFN[Feed-forward network<br/>with residual connection and normalization]
    end
```

The implementation class is currently named `MultiScaleGSTN` in `model.py` for compatibility with the experimental code.

---

## Repository Structure

```text
AirMSGS/
├── model.py
│   └── Core AirMSGS architecture
├── data_loader.py
│   └── CSV/ZIP loading, preprocessing, normalization, windowing,
│       and chronological or cross-year dataset splitting
├── train_H137A.py
│   └── Training, early stopping, checkpoint saving, and evaluation
├── Fig3_4_6_refined.py
│   └── Dynamic scale-weight analysis and spatial visualization
├── Visualization_predict_100.py
├── Visualization_predict_100_China1.py
├── Visualization_predict_100_China2.py
│   └── Temporal prediction and residual visualization
├── Visualization_spatial_35.py
├── Visualization_spatial_China1_531_v4.py
├── Visualization_spatial_China2_531_v4.py
│   └── Spatial ground-truth, prediction, and residual visualization
├── Fig.1/
│   └── Multi-scale sequence illustration code
├── Fig.2/
│   └── Station-level visualization code
├── Fig.4 Hyperparameter analysis/
│   └── Hyperparameter analysis plotting code
└── visualization_outputs/
    └── Additional figure-generation scripts
```

---

## Requirements

The reference experimental environment used for the study was:

- Python 3.9
- PyTorch 1.11.0

Core dependencies:

```bash
pip install torch numpy pandas tqdm matplotlib
```

Additional packages are required by some spatial and publication-quality visualization scripts:

```bash
pip install rasterio cmcrameri openpyxl
```

The correct PyTorch installation command may depend on the operating system, CUDA version, and GPU. Consult the official PyTorch installation instructions when GPU acceleration is required.

---

## Installation

```bash
git clone https://github.com/abandonedhh/AirMSGS.git
cd AirMSGS
```

Creating an isolated Python environment is recommended:

```bash
python -m venv .venv
```

Activate the environment and install the dependencies.

Linux/macOS:

```bash
source .venv/bin/activate
pip install torch numpy pandas tqdm matplotlib
```

Windows:

```bash
.venv\Scripts\activate
pip install torch numpy pandas tqdm matplotlib
```

---

## Data Preparation

Raw datasets are not included in this repository. The training script accepts either:

1. a single CSV file; or  
2. a directory containing one or more ZIP files, where each ZIP archive contains CSV files.

### CSV Format

Each CSV file must contain the following columns:

- `date`
- `hour`
- `type`
- one column for each monitoring station or city

Example:

```csv
date,hour,type,station_1,station_2,station_3
20220101,0,PM2.5,35.0,42.0,38.0
20220101,1,PM2.5,36.0,40.0,37.0
20220101,2,PM2.5,34.0,39.0,36.0
```

For multivariable prediction, different pollutant or index types should be stored as separate rows sharing the same `date` and `hour`, for example:

```csv
date,hour,type,station_1,station_2
20220101,0,PM2.5,35.0,42.0
20220101,0,PM10,62.0,71.0
20220101,0,AQI,58.0,66.0
```

### ZIP Directory Example

```text
data/
└── Beijing35/
    ├── 2022.zip
    ├── 2023.zip
    ├── 2024.zip
    └── 2025.zip
```

The data loader:

- reads CSV files from the ZIP archives;
- aligns station columns to a consistent order;
- constructs a continuous hourly time index;
- fills missing values using linear interpolation, forward filling, and backward filling;
- normalizes the data using statistics fitted only on the training period;
- creates sliding input-output windows.

### Variable Selection

The current public version defaults to univariate PM2.5 prediction:

```python
USED_TYPES = ["PM2.5"]
```

This setting is located near the top of `data_loader.py`.

For joint PM2.5–PM10–AQI prediction, change it to:

```python
USED_TYPES = ["PM2.5", "PM10", "AQI"]
```

The model input and output dimensions are automatically determined from the variables returned by the data loader.

---

## Training and Evaluation

The default data path in `train_H137A.py` is a local Windows path. Override it through `--data_path` when running the script.

### Cross-Year Evaluation

The following command trains on 2022–2023, validates on 2024, and tests on 2025:

```bash
python train_H137A.py \
  --data_path /path/to/Beijing35 \
  --split_mode year \
  --train_years 2022,2023 \
  --val_years 2024 \
  --test_years 2025 \
  --input_len 72 \
  --pred_len 168 \
  --scales 1,3,6,12,24 \
  --save_path best_multiscale_gstn.pt
```

Windows PowerShell users can run the same command on one line:

```powershell
python train_H137A.py --data_path "D:\path\to\Beijing35" --split_mode year --train_years 2022,2023 --val_years 2024 --test_years 2025 --input_len 72 --pred_len 168 --scales 1,3,6,12,24 --save_path best_multiscale_gstn.pt
```

### Chronological Ratio Split

For a chronological 60%/20%/20% train-validation-test split:

```bash
python train_H137A.py \
  --data_path /path/to/Beijing35 \
  --split_mode ratio \
  --train_ratio 0.6 \
  --val_ratio 0.2 \
  --input_len 72 \
  --pred_len 168 \
  --scales 1,3,6,12,24
```

### Main Arguments

| Argument | Description | Default |
|---|---|---:|
| `--data_path` | CSV file or directory containing ZIP archives | local path in script |
| `--batch_size` | Batch size | `16` |
| `--input_len` | Historical input length | `72` |
| `--pred_len` | Prediction length | `168` |
| `--split_mode` | `ratio` or `year` | `year` |
| `--train_ratio` | Training ratio for ratio-based splitting | `0.7` |
| `--val_ratio` | Validation ratio for ratio-based splitting | `0.1` |
| `--train_years` | Training years | `2022,2023` |
| `--val_years` | Validation years | `2024` |
| `--test_years` | Test years | `2025` |
| `--d_model` | Hidden feature dimension | `16` |
| `--num_heads` | Number of attention heads | `1` |
| `--d_ff` | Feed-forward hidden dimension | `64` |
| `--dropout` | Dropout rate | `0.3` |
| `--scales` | Temporal scales | `1,3,6,12,24` |
| `--epochs` | Maximum training epochs | `30` |
| `--lr` | Learning rate | `1e-3` |
| `--weight_decay` | Adam weight decay | `1e-5` |
| `--patience` | Early-stopping patience | `8` |
| `--device` | Training device | CUDA if available |
| `--save_path` | Best-checkpoint path | `best_multiscale_gstn.pt` |

The best checkpoint is selected according to validation MAE.

When `pred_len >= 168`, the script reports:

- Day 1 metrics;
- Day 3 metrics;
- Day 7 metrics;
- average metrics over the prediction horizon.

The implemented metrics are MAE, RMSE, and masked MAPE. MAPE is calculated only where the absolute ground-truth value is greater than `10`, preventing very small denominators from dominating the percentage error.

---

## Minimal Model Example

```python
import torch
from model import MultiScaleGSTN

model = MultiScaleGSTN(
    c_in=1,
    c_out=1,
    input_len=72,
    pred_len=168,
    d_model=16,
    num_heads=1,
    d_ff=64,
    dropout=0.3,
    scales=(1, 3, 6, 12, 24),
)

x = torch.randn(8, 72, 35, 1)
prediction, scale_weights = model(x)

print(prediction.shape)    # (8, 168, 35, 1)
print(scale_weights.shape) # (8, 5)
```

`scale_weights` contains the sample-dependent contribution assigned to each temporal scale and can be used for interpretability analysis.

---

## Visualization

The repository includes scripts for:

- 100-day ground-truth, prediction, and residual curves;
- station-level or city-level spatial prediction maps;
- dynamic scale-weight analysis under different pollution conditions;
- model-related figures and hyperparameter analysis.

Several visualization scripts contain local absolute paths for:

- datasets;
- trained checkpoints;
- station-coordinate files;
- GeoJSON boundaries;
- DEM raster data;
- output directories.

Update the path constants at the beginning of each script before execution.

For example, `Fig3_4_6_refined.py` requires a trained checkpoint and additional geospatial resources, including station metadata, a Beijing boundary GeoJSON file, and a DEM raster.

---

## Datasets and Experimental Scope

The associated study evaluates AirMSGS on three real-world air-quality datasets in China at different spatial scales:

- **Beijing35:** urban monitoring-station data from Beijing;
- **China1:** nationwide station-level observations;
- **China2:** nationwide city-level air-quality records.

The manuscript includes experiments on:

- PM2.5 univariate prediction;
- PM10 and AQI prediction;
- joint multivariable prediction;
- multiple forecasting horizons;
- cross-year generalization;
- component replacement experiments;
- ablation studies;
- temporal-scale analysis;
- dynamic scale-weight interpretability.

The current public loader is configured for PM2.5 by default. Reproducing every experiment in the manuscript may require changing the selected variables, dataset paths, split settings, visualization resources, and model hyperparameters.

---

## Reported Results

According to the submitted manuscript, AirMSGS was compared with twelve representative baseline models across three real-world datasets. In the PM2.5 univariate forecasting task, it achieved an **11.0% reduction in average MAE** relative to the strongest baseline. Experiments on AQI, PM10, cross-year generalization, component replacement, and ablation settings further evaluated the robustness and contribution of the proposed modules.

Complete experimental tables, detailed settings, and statistical results are provided in the associated manuscript.

---

## Reproducibility Notes

- Set random seeds explicitly when comparing repeated runs.
- Keep the station ordering consistent across all CSV files.
- Ensure that each selected year contains enough observations for the requested `input_len` and `pred_len`.
- Use the same variable selection, temporal split, and preprocessing settings when comparing models.
- Checkpoint and visualization scripts must use the same model configuration as the training run.
- Some scripts were developed for publication figure generation and may require path adaptation before they can be run on another machine.

---

## Citation

The manuscript is currently under review. The final bibliographic information and BibTeX entry will be added after publication.

```text
AirMSGS: A Multi-Scale Gated Spatiotemporal Framework for Air Quality Prediction
```

---

## License

A license file is not currently included in this repository. Unless a license is added, the source code remains subject to the default copyright restrictions. Please contact the authors before redistributing or using the code beyond research evaluation.

---

## Contact

For questions about the paper or code, please open a GitHub issue or contact:

**Jie Wang**  
School of Safety Science and Engineering  
Anhui University of Science and Technology  
Email: `2024095@aust.edu.cn`

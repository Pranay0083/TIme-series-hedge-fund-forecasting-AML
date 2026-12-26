# Time-Series Hedge Fund Forecasting

**Predicts the returns of anonymous financial instruments 1, 3, 10 and 25 steps ahead, using gradient-boosted trees (LightGBM) and a recurrent neural network (GRU).** A two-person course project built on a Kaggle forecasting competition.

**Live results site:** https://t-ime-series-hedge-fund-forecasting.vercel.app

![Tour of the results site: EDA charts, feature selection, IC analysis, model comparison and the GRU architecture](docs/media/demo.gif)

## Quick start

```bash
git clone https://github.com/Pranay0083/TIme-series-hedge-fund-forecasting-AML.git
cd TIme-series-hedge-fund-forecasting-AML
./run_all.sh          # builds the env with uv, checks the data, runs the pipelines in order
```

`run_all.sh` needs [uv](https://docs.astral.sh/uv/) (it fetches Python 3.11 itself). It stops with download instructions if the data is missing. Use `./run_all.sh check` to only set up and verify, or `lgbm` / `dl` to run one part. The GRU step needs a CUDA GPU and is skipped otherwise. Full runs take hours on a laptop.

### Getting the data

The data is the Kaggle competition **`ts-forecasting`** (about 920 MB). Accept the competition rules on Kaggle, put your API token in `~/.kaggle/kaggle.json`, then:

```bash
mkdir -p data/raw/combined
uvx kaggle competitions download ts-forecasting -p data/raw/combined
unzip data/raw/combined/ts-forecasting.zip -d data/raw/combined && rm data/raw/combined/ts-forecasting.zip
```

This gives `data/raw/combined/train.parquet` and `data/raw/combined/test.parquet` (git-ignored). Scores land in `outputs/*_results.txt`; see [docs/running-submissions.md](docs/running-submissions.md) for every script and its outputs.

---

> **Phase 1 Project Report**  
> **Course:** Advanced Machine Learning & Deep Learning (SEM -6)  
> **Institution:** Rishihood University  
> **Team:** Bias and Variance  

## Authors
- **Vishesh Rao** ([vishesh.23csai@gmail.com](mailto:vishesh.23csai@nst.rishihood.edu.in))
- **Pranay Vishwakarma** ([pranay.v23csai@nst.rishihood.edu.in](mailto:pranay.v23csai@nst.rishihood.edu.in))

---

## 📌 Project Overview
This project focuses on predicting synthetic financial instrument returns across multiple prediction horizons ($h \in \{1, 3, 10, 25\}$) based on the **Kaggle: Hedge Fund — Time Series Forecasting** competition. The dataset is thoroughly anonymized, involving an expanding universe of assets, temporal non-stationarity, and severe noise-to-signal ratios typical of quantitative finance. 

Our goal is to create a structured, production-ready time series forecasting solution. This repository encapsulates **Phase 1** of our research, primarily covering:
1. Deep Exploratory Data Analysis (EDA).
2. Theoretical and Mathematical foundation for model selection.
3. Creation of a robust preprocessing pipeline mitigating leakage and structural concept drift.

---

## 🎯 Problem Statement

Predict future values for time series data across multiple forecast horizons (1, 3, 10, 25). Models are evaluated on out-of-sample weighted RMSE score.

**Scoring Formula:**

$$Score = \sqrt{1 - \min\left(\max\left(\frac{\sum w_i(y_i - \hat{y}_i)^2}{\sum w_i y_i^2}, 0\right), 1\right)}$$

### Dataset

| Column | Description |
|--------|-------------|
| `id` | Unique key: `code__sub_code__sub_category__horizon__ts_index` |
| `horizon` | Forecast horizon: 1, 3, 10, 25 |
| `weight` | Row weight for loss (**DO NOT USE AS FEATURE**) |
| `feature_a` to `feature_ch` | 86 anonymized features |

### 📊 Data Horizons

| Horizon | Description | Rows |
|---------|-------------|------|
| 1 | Short-term | ~1.4M |
| 3 | Medium-short | ~1.4M |
| 10 | Medium-long | ~1.3M |
| 25 | Long-term | ~1.2M |

### Tips

- Focus on recent periods (recency weighting)
- Low signal-to-noise ratio is a key challenge
- Process is non-stationary over time
- External data is forbidden

---

## 🏗️ Architecture & Codebase Structure
The repository is segmented into modular environments enabling structured scientific exploration and reproducible model pipelines.

```text
├── client/                   # React + Vite results site (deployed on Vercel)
├── docs/                     # Script reference, demo GIF, social preview
├── literature_review/        # Literature review PDF
├── notebooks/
│   ├── 01-EDA.ipynb          # Baseline target & distribution analysis
│   ├── 02-Advanced-EDA.ipynb # Feature interactions, drift, & redundancy
│   ├── 03-Preprocessing.ipynb# Pipeline prototyping
│   ├── 04-timeseries-split.ipynb
│   └── 05-Feature-Engineering/ # tsfresh extraction and filtering
├── pipeline/
│   ├── preprocess.py         # Leakage-proof data transformations
│   ├── preprocess_config.json# Dimension pruning & configuration rules
│   ├── timeseries_split.py   # Expanding window GroupTimeSeries validation
│   ├── lgbm/                 # Shared LightGBM modules + submissions/09-14 experiments
│   └── deeplearning/         # Feature engineering, GRU model + submissions/09, 19
├── Report/Phase_1.pdf        # Phase 1 report
├── run_all.sh                # One-command setup + pipeline run
└── requirements.txt          # Python dependencies
```

## 🧠 Key Phase 1 Insights

### 1. The Financial Data Problem
The task is a sequence-to-scalar cross-sectional prediction. We identified severe violations of classical I.I.D. statistical models due to an expanding entity universe and drifting feature covariance matrices. 

### 2. Signal vs. Noise
- **Fat Tails:** The target variable exhibits extreme leptokurtosis (kurtosis ~290), rendering standard Mean Squared Error (MSE) heavily biased toward outliers. Robust loss functions (Huber/MAE) are mapped securely.
- **Injected Noise:** Out of 85+ features, variables `feature_b` to `feature_g` behave identically but carry zero predictive correlation with the target. 
- **Horizon Normalization:** The target variance scales with prediction horizons ($\sqrt{h}$). The pipeline corrects this by standardizing cross-sectional variances per horizon. 

### 3. Proposed Engineering Pipeline
To ensure mathematical rigor, our preprocessing module (`preprocess.py`) performs:
1. Explicit **dimensional pruning** via hierarchical clustering.
2. Handling sparse categorical entities (`sub_code`) natively using **grouped median imputation** while preserving missing values as Boolean vectors (`_is_missing`).
3. Implementation of **Time-Aware validation** (`GroupTimeSeriesSplit` based on `ts_index`) to eliminate temporal peeking.

## 🚀 Next Steps (Phase 2)
Moving forward, `Team Bias and Variance` will dive into heavy modeling:
- Deep hyperparameter optimization using **Optuna** on localized cuts (e.g., specific horizons per category).
- Weight decay implementations to balance extreme financial sample weights.
- Sequence-to-Sequence models (LSTMs/Transformers) to map auto-correlative temporal momentum.

---

## 📁 Documentation

| Document | Description |
|----------|-------------|
| [Running the pipelines](docs/running-submissions.md) | Every script, its arguments and where it writes results |
| [Phase 1 report](Report/Phase_1.pdf) | Written Phase 1 report |

---

*For the theoretical background, see [`literature_review/`](literature_review/).*

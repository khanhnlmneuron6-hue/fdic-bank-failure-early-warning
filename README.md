# A Reproducible Big-Data Pipeline for Bank Failure Early Warning (FDIC Call Reports)

<p align="center"><a href="FDIC_report.pdf"><img src="docs/banner.png" width="100%" alt="Bank Failure Early Warning: FDIC Call Reports pipeline"></a></p>

<p align="center">
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-1D3557" alt="Python 3.11"></a>
<a href="https://pola.rs/"><img src="https://img.shields.io/badge/Polars-2.1-287D8E" alt="Polars 2.1"></a>
<a href="https://spark.apache.org/docs/latest/api/python/"><img src="https://img.shields.io/badge/PySpark-4.3-287D8E" alt="PySpark 4.3"></a>
<a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-1.7-287D8E" alt="scikit-learn 1.7"></a>
<a href="https://xgboost.ai/"><img src="https://img.shields.io/badge/XGBoost-3.2-287D8E" alt="XGBoost 3.2"></a>
<a href="FDIC_report.pdf"><img src="https://img.shields.io/badge/report-PDF-1D3557" alt="Report PDF"></a>
</p>


Replication package for the final individual report of *BFT65B Big Data Analytics in Finance*, National Economics University, 2026.
Author: Nguyễn Lê Nam Khánh (11230976). Repository: https://github.com/khanhnlmneuron6-hue/fdic-bank-failure-early-warning · Report: [`FDIC_report.pdf`](FDIC_report.pdf) · Cite: [`CITATION.cff`](CITATION.cff)

**Contents:** [Pipeline](#pipeline-at-a-glance) · [Data](#data-availability-and-provenance) · [Requirements](#computational-requirements) · [Code](#code) · [Replication](#instructions-to-replicators) · [Results](#main-results) · [Leakage safeguards](#leakage-safeguards) · [Sources](#sources-and-ai-assistance)

## Overview

The pipeline downloads four decades of FDIC Call Report data (1984Q1–2026Q2, 1,682,616 bank-quarter records), stores them in a verified raw/typed layout, cleans them with accounting rules, builds a point-in-time bank-quarter panel with a one-quarter reporting lag, and ranks US banks by their risk of failing within the next four quarters. One notebook, `FDIC_final_pipeline.ipynb`, runs every stage in the order of the assignment (Part 1 → 6), with automated safety gates after each layer and a reproduction check at the end. The report is `FDIC_report.pdf`.

This is an academic data-engineering project: most of the work concerns acquisition, data quality, point-in-time construction and processing benchmarks; the models are evaluated with a time-based split and a single pass on the test period.

## Pipeline at a glance

```mermaid
flowchart LR
    subgraph L1["1 · Acquisition & storage"]
        direction TB
        A["<b>FDIC BankFind API</b><br/>Financials · Failures · Institutions<br/>1984Q1–2026Q2, 1.68M records"] --> B["<b>Raw layer</b><br/>verbatim JSON gzip<br/>manifest + SHA-256 per quarter"]
        B --> C["<b>Typed layer</b><br/>Parquet Zstd, one file per quarter<br/>514 MB vs 1,146 MB as CSV"]
        C -.- G1["<b>Gate 1</b><br/>data complete and resumable<br/>hash and tamper checks"]
    end
    subgraph L2["2 · Data quality, panel & features"]
        direction TB
        D["<b>Quality report & EDA</b><br/>accounting rules · YTD to quarterly<br/>negative balances · form changes"] --> E["<b>Point-in-time panel</b><br/>one-quarter reporting lag<br/>exit-aware four-quarter labels"]
        E --> F["<b>Feature table</b><br/>63 candidates: levels · dynamics · peers<br/>fitted on training rows only"]
        F -.- G2["<b>Gates 2–4</b><br/>no look-ahead · engine parity<br/>train-only preprocessing"]
    end
    subgraph L3["3 · Models & evaluation"]
        direction TB
        H["<b>Forward folds 2008H1–2009H2</b><br/>6 models × 9 feature sets<br/>Caruana ensemble · config locked"] --> I["<b>Single test pass</b><br/>2013Q1–2025Q2 · 78 failed banks<br/>AP 0.296 vs 0.181 (CAMELS)"]
        I --> J["<b>Outputs</b><br/>quarterly top-1% alert lists (64/78)<br/>cost thresholds · SHAP explanations"]
        J -.- G3["<b>Gates 5–10</b><br/>config lock · splits · MLlib · costs<br/>capital stress · reproduction"]
    end
    L1 ==> L2
    L2 ==> L3
    classDef stage fill:#FFFFFF,stroke:#111111,stroke-width:1px,color:#111111
    classDef output fill:#111111,stroke:#111111,color:#FFFFFF
    classDef gate fill:#FFFFFF,stroke:#555555,stroke-dasharray:4 3,color:#333333
    class A,B,C,D,E,F,H,I stage
    class J output
    class G1,G2,G3 gate
    style L1 fill:#F5F5F5,stroke:#BBBBBB,color:#111111
    style L2 fill:#F5F5F5,stroke:#BBBBBB,color:#111111
    style L3 fill:#F5F5F5,stroke:#BBBBBB,color:#111111
    linkStyle default stroke:#333333
```

<p align="center">
  <img src="report/figures/eda_events.png" width="49%" alt="Failures by year and exits by reason">
  <img src="report/figures/fig12_model_grid.png" width="49%" alt="Mean fold AP of 54 model x feature-set combinations">
</p>
<p align="center"><sub>Left: failures by year coloured by their role in the split, and why banks leave the panel. Right: mean AP over four internal folds for six models × nine feature sets (boxes: the locked M1 components).</sub></p>

## Data availability and provenance

All data come from the public FDIC BankFind Suite API (`https://api.fdic.gov/banks/`), which requires no registration. The data used here were downloaded on 06/11/2026. Raw and processed data are **not** included in the repository (about 2 GB); the notebook downloads them again with `RUN_DOWNLOAD = True`. Every quarter is stored with a manifest (row total reported by the API, field list, SHA-256 of the raw and typed files), so an incomplete or altered file is detected and downloaded again.

The FDIC publishes the current, possibly revised value of each item, not the vintage originally filed. A new download can therefore differ from the 06/11/2026 copy in revised values; the reproduction gate then reports which digest changed.

| Dataset | API endpoint | Scope | Records | Stored as |
|---|---|---|---|---|
| Financials (Call Reports) | `/financials` | 1984Q1–2026Q2, 170 quarters, 95 fields | 1,682,616 | `data/raw/financials/` (JSON gzip) → `data/interim/financials/` (Parquet Zstd, one file per quarter) and `data/supplement/` (second request per quarter) |
| Failures | `/failures` | all events | 4,117 | `data/raw/failures.jsonl.gz` → `data/interim/failures.parquet` |
| Institutions | `/institutions` | snapshot at download date | 27,835 | `data/raw/institutions.jsonl.gz` → `data/interim/institutions.parquet` |

The download procedure adapts the course starter script `fdic_download_starter.py` (BFT65B, Dr. Nguyễn Tuấn Long): pagination, retry with back-off and per-quarter manifests.

## Computational requirements

- **Software.** Python 3.11; packages pinned in `requirements.txt` (Polars 2.1.0, pandas 2.3.3, PyArrow 26.0.1, PySpark 4.3.0, scikit-learn 1.7.2, XGBoost 3.2.0, plus imodels 3.0.4 installed without dependencies). PySpark needs Java 17 or later (`JAVA_HOME`). Building the PDF needs `pdflatex` and `bibtex`.
- **Hardware.** Developed and run on a 16 GB laptop (10 CPU cores). No GPU or cluster is needed; Spark runs in `local[*]` mode.
- **Runtime.** Download about one hour (first run only). Full notebook about two and a half hours; `RUN_APPENDIX = False` skips the annual refits (about 40 minutes). The model × feature-set grid is read from `outputs/model_grid.csv` unless `RUN_MODEL_GRID = True` (about one more hour).
- **Randomness.** All seeds are fixed at 42. Model fits use single-threaded BLAS (`threadpoolctl`) so that results are deterministic.

## Code

| Path | Content |
|---|---|
| `FDIC_final_pipeline.ipynb` | Main notebook: the full pipeline with outputs, gates and appendix |
| `config.yaml` | Download configuration: fields, API settings, paths, seed |
| `config/models.json` | Locked model configuration written before the test pass: feature sets, parameters, ensemble weights, alert thresholds |
| `reference/results.json` | Digests of the panel, Validation 2011 predictions, test scores and appendix refits; the final gate checks that a rerun reproduces them |
| `src/` | Pipeline code, one module per stage (below) |
| `outputs/` | Result tables (CSV/JSON) and quality figures written by the notebook |
| `report/` | LaTeX source of the report; `build_figures.py` draws every figure from `outputs/`, `build_report.py` builds the PDF |

| Module | Stage |
|---|---|
| `acquire.py` | Part 1: resumable download, raw and typed layers, manifests, completeness and tamper tests |
| `storage.py` | Part 1: benchmark of six storage layouts (CSV, gzip, Parquet variants) |
| `quality.py`, `eda.py` | Part 2: automated data-quality report, initial EDA figures, before/after profiles |
| `panel.py`, `accounting.py`, `features.py` | Part 2/4: point-in-time panel, exit classification and labels, accounting cleaning, features |
| `dataset.py` | Part 4: model rows, labels and the train / validation / test splits |
| `processing.py` | Part 3: Polars vs pandas vs PySpark, parity checks, execution plans, Polars eager/lazy ablation, per-stage benchmark |
| `models.py` | Part 4/5: train-only preprocessing, feature selection, forward folds, model × feature-set grid, ensemble experiments, the configuration lock |
| `evaluate.py`, `benchmark.py` | Part 5: single test pass and metrics; benchmark M0 and the Spark MLlib demo |
| `cost.py`, `temporal.py`, `xai.py` | Part 5: cost-based alert thresholds, robustness over time, SHAP and partial dependence |
| `appendix.py` | Appendix: annual refit (H1) and percentile funding cost (H2), exploratory |
| `gates.py` | The ten safety gates and the truncation-invariance check |

## Instructions to replicators

```bash
conda create -n bft65b python=3.11 && conda activate bft65b
pip install -r requirements.txt
pip install --no-deps imodels==3.0.4
```

1. Open `FDIC_final_pipeline.ipynb`. On the first run set `RUN_DOWNLOAD = True` in the first code cell; afterwards the acquisition step only verifies SHA-256.
2. Run all cells (or `jupyter nbconvert --to notebook --execute --inplace FDIC_final_pipeline.ipynb`). The notebook stops at the first gate that fails, so an error is located at the layer where it occurs.
3. The last cell runs all ten gates again; gate 10 compares the panel, validation predictions, test scores and appendix refits with `reference/results.json`.
4. Optional: rebuild the figures and the report with `python report/build_figures.py && python report/build_report.py`.

## Main results

Time split: train = forecast quarters 2002Q2–2009Q4 (labels matured by 31/12/2010) · gap 2010 · Validation 2011 · gap 2012 · test 2013Q1–2025Q2 (78 failed banks), scored once with the configuration locked in `config/models.json`.

| Model | Test AP | ROC-AUC | Failed banks in quarterly top 1% | Top 5% |
|---|---:|---:|---:|---:|
| M0: logistic on seven CAMELS ratios (benchmark) | 0.181 | 0.920 | 50/78 | 64/78 |
| M1: iRF 0.26 + logistic 0.58 + XGBoost 0.16 (main) | 0.296 | 0.927 | 64/78 | 69/78 |
| M2: tuned components, equal weights (control) | 0.288 | 0.929 | 64/78 | 68/78 |

<p align="center"><img src="report/figures/fig5_oot.png" width="80%" alt="Test precision-recall curves and AP by forecast year"></p>

The 1% / 5% alert groups are drawn each quarter from every scorable bank, including banks whose outcome is later unobserved; AP, ROC-AUC and Brier use labelled rows only. M1 identifies its caught failures a median of about nine months in advance. Performance falls after 2020 (AP 0.157, 6/14 failures in the top 1%), mainly because the 2023 deposit-run failures did not show the capital and asset-quality deterioration the model relies on.

| Report element | Source in `outputs/` |
|---|---|
| Storage benchmark | `storage/benchmark.csv` |
| Processing benchmark, parity, Polars ablation, per-stage times | `processing/benchmark.csv`, `parity.csv`, `scaling.csv`, `memory.csv`, `ablation.csv`, `pipeline_stages.csv` |
| Data-quality issues and profiles | `quality/issue_summary.csv`, `quality/missing_by_period.csv`, `quality/field_before_after.csv`, `feature_before_after.csv` |
| Model × feature-set grid, ensemble experiments, OOB/OOT | `model_grid.csv`, `ensemble_trials.csv`, `oob.json` |
| Validation and test metrics | `validation_metrics.csv`, `test_summary.csv`, `benchmark/metrics.csv`, `benchmark/m0_operational.csv` |
| Robustness over time, cost thresholds, explanations | `temporal/`, `cost/`, `xai/` |
| Gates and leakage checks | `gates.csv`, `truncation_invariance.json` |

## Leakage safeguards

- Forecast date = report quarter end + one quarter; all report data are joined on the report date. This is a point-in-time approximation: the data are the revised FDIC values, not original filings.
- Labels need an observed four-quarter outcome; banks that merge or stop reporting within the horizon are unlabelled. Training labels mature before the first validation forecast.
- Every data-learned rule (caps, winsor limits, scaler, KNN donors, feature selection) is fitted on training rows only, and again within each forward fold; KNN donors are always earlier than the row they fill.
- Feature sets, parameters and ensemble weights are chosen on forward folds inside the training window; Validation 2011 only checks the configuration and sets alert thresholds. The model × feature-set grid was run on training data only and did not change the locked configuration.
- Gates run right after the step they protect; a truncation check rebuilds the panel and all features from reports up to 30/9/2011 and confirms they match the full-history build.

## Sources and AI assistance

Every paper, official document and software package is cited in the report's references. Main software: Polars, pandas, PyArrow, PySpark, scikit-learn, XGBoost and imodels (iterative random forest; Basu et al., 2018). Tree SHAP follows Lundberg et al. (2018); ensemble selection follows Caruana et al. (2004). The report layout follows `pmichaillat/latex-paper` (MIT licence, commit `f8afa108`). This README follows the structure of the Social Science Data Editors replication template and the Papers with Code guidelines for releasing research code.

The code was written with help from AI assistants: Codex (OpenAI) and Claude (Anthropic). Claude also audited the code, ran the checks and drafted the report text. The author reviewed and approved the methodological decisions.

# Software Defect Prediction and Analysis Using Machine Learning

Reproducible, leakage-safe machine learning project predicting defective software modules from static code metrics using the public **NASA PROMISE JM1** dataset.

Developed as a GSFC University internship project (submission deadline: **December 31, 2026**).

## Key Highlights

- **Verified data provenance:** Original `jm1.arff` from OpenML ID `1053` (file ID `53936`, MD5 `0c19aefce52ccb955d0de57e4c0fe8bf`) is excluded from Git tracking for licensing clarity and automatically downloaded and MD5-verified by `src/data_loader.py` on first run; its checksum record is tracked in `data/raw/jm1.arff.md5`.
- **Empirical data-quality audit:** Caught inverted class counts in OpenML's prose metadata (actual: `8,779` non-defective / `80.65%`, `2,106` defective / `19.35%`), `5` rows with missing `?` values, `2` dummy sentinel rows, `1,332` raw (`971` deduplicated) all-zero Halstead rows, `1,973` exact duplicate rows, `88` conflicting-label feature-vector groups, and `31` highly correlated feature pairs (`|r|` or `|ρ| ≥ 0.95`).
- **Leakage-safe evaluation:** Primary dataset (`8,905` rows, `8,817` unique feature-vector groups) removes exact duplicates while retaining all `88` conflicting-label groups, using `StratifiedGroupKFold` grouped by exact 21-feature vectors so **zero identical metric vectors cross between train and test**.
- **Sensitivity analysis:** Compares `primary`, `no_dedup`, `conflict_free`, `naive_split`, and `primary_no_zero_halstead`.
- **Automated testing:** `pytest` suite checks raw checksum, cleaning invariants, zero train/test group overlap, and generated artifacts.

## Repository Structure

```text
software-defect-prediction-ml/
├── app/
│   ├── __init__.py
│   ├── core.py               # Model loading, strict 21-feature validation & inference
│   ├── pdf_reports.py        # In-memory ReportLab PDF generators (Full & Batch)
│   ├── streamlit_app.py      # Multi-page Streamlit UI (4 sections + PDF export)
│   └── theme.py              # Teal light/dark design system & Altair chart theming
├── .streamlit/
│   └── config.toml           # Default teal light theme & privacy defaults
├── data/
│   ├── raw/                  # Tracked jm1.arff.md5; jm1.arff auto-downloaded & gitignored
│   └── processed/            # Regenerable jm1_cleaned_primary.csv (gitignored)
├── docs/
│   ├── DATASET_VALIDATION.md # Stage 1 provenance, audit, and strategy
│   ├── INTERNSHIP_REPORT.md  # Complete GSFC University report-ready draft
│   └── PROGRESS.md           # Schedule, completed tasks, and blockers
├── outputs/
│   ├── figures/              # 13 saved PNG visualizations
│   ├── metrics/              # CSV/JSON experimental results & audit logs
│   └── models/               # Local generated joblib/npz artifacts (gitignored)
├── src/
│   ├── data_loader.py        # MD5 check, ARFF parser, cleaning, group splitter
│   ├── eda.py                # Stats, Mann-Whitney U tests, EDA plots (01–06)
│   ├── train_evaluate.py     # Pipelines, CV, tuning, ablations, plots (07–11)
│   ├── interpret.py          # LR coefficients & RF permutation importance (12–13)
│   └── run_all.py            # Single-command end-to-end runner
├── tests/
│   ├── test_app_core.py      # App validation, column-order & inference tests
│   ├── test_pdf_reports.py   # Full/Batch PDF content, pagination & theme tests
│   └── test_pipeline.py      # Integrity, leakage, and artifact checks
├── requirements.txt          # Minimal pinned Python 3.14-compatible ML deps
├── requirements-app.txt      # Streamlit + ReportLab + pypdf app dependencies
└── README.md
```

## Setup & Reproduction

Tested on **Python 3.14.7** (Windows 64-bit, native binary wheels available for all dependencies):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run complete pipeline (auto-downloads & MD5-verifies jm1.arff if absent,
# then runs cleaning, EDA, training, ablations, and interpretation)
.\.venv\Scripts\python.exe -m src.run_all

# Run automated verification tests (after running the pipeline at least once)
.\.venv\Scripts\python.exe -m pytest -v
```

## Software Quality Analytics & Defect Prediction Platform (Streamlit App)

An interactive Streamlit application wraps the frozen ML pipeline without modifying `src/train_evaluate.py`. It uses a teal-and-white visual identity (`#005961` / `#168C89` / `#F3F8F7` / `#D9EFEC` / `#243B3D`) with a **Light / Dark mode toggle** (charts always retain crisp light backgrounds), text-only sidebar navigation, a single continuous 21-metric prediction form, explicit **200 MB CSV upload limit**, and in-memory **ReportLab PDF exports**:

- **Download Full Analysis Report (PDF):** 17-section analytical report (cover page, methodology, metrics, all 13 embedded figures, sensitivity/ablations, limitations, and references). Separate from the GSFC University internship report.
- **Download Batch Prediction Report (PDF):** Current batch metadata, prediction distribution charts, **all** valid-row predictions (never scores invalid rows), **all** invalid-row error explanations, zero-Halstead warnings, and multi-page pagination (with pre-generation warning for batches above 2,500 records).

It serves the two persisted, audited models (`rf_tuned_balanced.joblib` and `lr_balanced.joblib`) across four pages: **Overview & Analytics**, **Individual Prediction**, **Batch CSV Prediction**, and **Model Intelligence**.

```powershell
# Install web app & PDF dependencies (keeps ML requirements.txt untouched)
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt

# Launch the application locally
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

*Note:* The **Analytics Dashboard** and **Model Intelligence** pages work immediately from tracked `outputs/metrics/` and `outputs/figures/`. Prediction pages require running `python -m src.run_all` once locally to generate the gitignored `.joblib` models. Predictions are probabilistic risk estimates, not bug guarantees.

*Note:* If you prefer to download the dataset manually before running the pipeline:

```powershell
# PowerShell manual download (optional — src.run_all does this automatically)
Invoke-WebRequest -Uri "https://openml.org/data/v1/download/53936/jm1.arff" -OutFile "data/raw/jm1.arff"
Get-FileHash -Algorithm MD5 "data/raw/jm1.arff"   # Expect: 0C19AEFCE52CCB955D0DE57E4C0FE8BF
```

During `RandomForestClassifier` execution under scikit-learn `1.10`, joblib emits harmless internal `UserWarning: sklearn.utils.parallel.delayed` messages; these do not affect results. Models use `n_jobs=-1` to utilize available CPU cores. Full dataset validation details and cleaning trade-offs are documented in [docs/DATASET_VALIDATION.md](docs/DATASET_VALIDATION.md).

## Licensing & Dataset Attribution

Because OpenML tags dataset `1053` (`jm1`) as `"Public"` without a formal SPDX license (and NASA MDP contact Mike Chapman was affiliated with Galaxy Global Corporation), **`data/raw/jm1.arff` and the regenerable `data/processed/jm1_cleaned_primary.csv` are excluded from Git tracking** while `data/raw/jm1.arff.md5` is preserved for integrity verification. The `jm1.arff` header requests following PROMISE repository acknowledgment guidelines. See [docs/INTERNSHIP_REPORT.md](docs/INTERNSHIP_REPORT.md) Section 2.1 for full provenance and attribution details.

## Summary of Actual Results (Primary Group-Aware Benchmark)

- **Primary dataset:** `8,905` rows (`6,902` non-defective / `77.51%`, `2,003` defective / `22.49%`; imbalance `3.45 : 1`)
- **Holdout split (`StratifiedGroupKFold`, 0 overlapping groups):** `7,123` train / `1,782` test (`401` defective)

| Model | Threshold | Holdout Acc. | Prec. | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | 0.50 | 0.7750 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2250 |
| LR (Unweighted) | 0.50 | 0.7817 | 0.5682 | 0.1247 | 0.2045 | 0.6831 | 0.4061 |
| LR (Balanced) | 0.50 | 0.6588 | 0.3458 | 0.5786 | 0.4328 | 0.6831 | 0.4059 |
| RF (Unweighted) | 0.50 | 0.7811 | 0.5514 | 0.1471 | 0.2323 | 0.6975 | 0.4249 |
| RF (Tuned, Balanced) | 0.50 | 0.6841 | 0.3676 | 0.5611 | 0.4442 | 0.6846 | 0.4163 |
| **RF (Unweighted, OOF-tuned)** | **0.25** | 0.7020 | 0.3883 | 0.5636 | **0.4598** | **0.6975** | **0.4249** |

On 5-fold group-aware CV (`n = 7,123` train):
- `LR (Balanced)`: ROC-AUC **`0.7027 ± 0.0118`**, PR-AUC `0.4292 ± 0.0228`, F1 `0.4501`
- `RF (Tuned, Balanced)`: ROC-AUC **`0.7054 ± 0.0117`**, PR-AUC `0.4330 ± 0.0272`, F1 `0.4571`

See [docs/INTERNSHIP_REPORT.md](docs/INTERNSHIP_REPORT.md) for full methodology, statistical tests, sensitivity comparisons, feature-importance interpretation, limitations, and references.

## Citation

Sayyad Shirabad, J., & Menzies, T. J. (2005). *The PROMISE Repository of Software Engineering Databases*. School of Information Technology and Engineering, University of Ottawa. (`https://www.openml.org/d/1053`)

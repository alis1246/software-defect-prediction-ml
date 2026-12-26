# Project Progress Tracker

**Project:** Software Defect Prediction and Analysis Using Machine Learning  
**Dataset:** NASA PROMISE JM1 (OpenML ID `1053`, MD5 `0c19aefce52ccb955d0de57e4c0fe8bf`)  
**Institution / Purpose:** GSFC University Internship Project  
**Submission Deadline:** **December 31, 2026**  
**Last Updated:** December 25, 2026

## Revised Hard Schedule

| Window | Milestone | Status |
|---|---|---|
| **Dec 25–28, 2026** | Complete implementation, EDA, experiments, evaluation, feature importance, and automated tests | **Complete** |
| **Dec 29, 2026** | Complete all technical documentation and produce the first complete internship report draft | **Complete (4 days ahead of target!)** |
| **Dec 30, 2026** | Troubleshooting, bug fixes, rerunning experiments, verifying all numbers, correcting docs & formatting | Ready / Reserved |
| **Dec 31, 2026** | Submission buffer only (no planned development or major documentation work) | Reserved |

## Completed Tasks

- [x] Inspected GitHub repository structure and verified clean working tree on `main`.
- [x] Verified authoritative NASA PROMISE JM1 source (OpenML ID `1053`, file ID `53936`, MD5 `0c19aefce52ccb955d0de57e4c0fe8bf`).
- [x] Completed Stage 1 raw data audit (dimensions, exact schema, inverted metadata counts, 5 missing rows, 2 sentinel rows, 1,332 raw zero-Halstead rows, duplicates, 88 conflicting-label groups, multicollinearity).
- [x] Confirmed Python `3.14.7` native binary wheels for all dependencies (`numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `pytest 9.2.0`) and pinned `requirements.txt`.
- [x] Preserved untouched `data/raw/jm1.arff` with `data/raw/jm1.arff.md5`.
- [x] Implemented `src/data_loader.py` (exact dedup, retains all 88 conflicting-label groups, deterministic `feature_group_id`, `StratifiedGroupKFold` splitter, 4 sensitivity dataset variants).
- [x] Implemented and executed `src/eda.py` (descriptive stats, Mann-Whitney U + Benjamini-Hochberg FDR tests, Spearman correlation matrix, figures `01`–`06`).
- [x] Implemented and executed `src/train_evaluate.py` (Dummy, LR, RF, class weighting, tuning, OOF threshold tuning, feature ablations, 5-variant sensitivity analysis, figures `07`–`11`).
- [x] Implemented and executed `src/interpret.py` (LR standardized coefficients & permutation importance, RF permutation vs. Gini impurity importance, figures `12`–`13`).
- [x] Created `src/run_all.py` for single-command full reproduction.
- [x] Wrote `tests/test_pipeline.py` — all `5/5` tests passed.
- [x] Visually inspected generated PNG charts and caught two polish fixes (legend placement on `11_sensitivity_comparison.png`, making `09_confusion_matrices.png` panels distinct, and replacing deprecated `C` with `alpha` in `LogisticRegression` for scikit-learn `1.10`).
- [x] Completed full technical documentation: `docs/DATASET_VALIDATION.md`, `docs/INTERNSHIP_REPORT.md` (first complete GSFC University report draft), and `README.md`.

- [x] Re-ran `src.train_evaluate` cleanly with `alpha=1/C` (zero `FutureWarning`s), regenerated polished figures `09`, `10`, and `11`, and visually confirmed zero overlap/duplication.

- [x] Final `pytest` verification passed (`5/5` tests) and `git status` confirmed clean project layout with no commits or pushes.
- [x] Completed Verification & Documentation Review Phase (Dec 25, 2026):
  - Verified zero holdout test-set leakage across `holdout_split.npz`, `StratifiedGroupKFold`, `GridSearchCV`, and preprocessing pipelines; documented minor non-nested CV reuse caveat for tuned models inside the training set.
  - Independently recomputed and confirmed the `0.25` RF (Unweighted) threshold came exclusively from training OOF probabilities (OOF F1 = `0.4523`, flat plateau across `0.22–0.25`).
  - Verified **0 mismatches** between `INTERNSHIP_REPORT.md` / `README.md` and saved CSV/JSON outputs; tightened rounding precision (`1.8×–1.9×` PR-AUC ratio, `0.006–0.021` CV-to-holdout drop, `300` vs. `400` trees note).
  - Added explicit callout distinguishing statistical significance (`FDR q < 0.05`) from practical effect size and multivariate predictive importance.
  - Audited dataset redistribution terms (OpenML `"Public"` label + PROMISE acknowledgment + contractor nuance) and checked all repository file sizes; added `outputs/models/` (~8.9 MB `rf_tuned_balanced.joblib`) to `.gitignore`.
- [x] Completed Independent Technical Audit (Dec 25, 2026 — university report work paused until Dec 29):
  - Audited dataset downloading/checksum/ARFF parsing, cleaning/conflicts, preprocessing, train/test separation & group leakage, CV/tuning, threshold selection, metrics/stats, feature importance, test coverage, fresh-clone reproducibility, and doc/metric consistency.
  - Fixed atomic temp-file download + MD5-before-replace + timeout in `src/data_loader.py` (prevents corrupt partial downloads from wedging future runs).
  - Fixed explicit ragged-row validation in `load_raw_arff()` and index-safe `ValueError` sentinel checks in `prepare_base_clean()` (survives `python -O` and non-default DataFrame indices).
  - Added exact CV fold-coverage assertion (`seen_counts == 1`) in `evaluate_cv()` (`src/train_evaluate.py`).
  - Fixed `lr_permutation_importance.csv` in `src/interpret.py` to evaluate the 19-feature non-redundant model (matching `lr_coefficients.csv`) instead of the collinear 21-feature model where `t = e/18` produced a spurious `#1 t = 0.14604` vs `e = 0.01279` artifact; also added clear missing-model error message if run standalone.
  - Expanded `tests/test_pipeline.py` from `5` to `10` tests (MD5 record consistency, corrupt MD5 rejection, ragged ARFF rejection, non-default index cleaning safety, non-negativity/finiteness across all variants, table row counts & non-redundant LR permutation columns).
  - Visually inspected the remaining 3 figures (`03`, `04`, `06`) — all 13/13 figures verified.
  - Re-ran `src.interpret` cleanly and confirmed `git status` / `git check-ignore` exclude raw/processed datasets and `.joblib` models.

- [x] Built **Software Quality Analytics & Defect Prediction Platform** (Streamlit app, Dec 26, 2026) while keeping `src/`, `requirements.txt`, `outputs/metrics/`, `outputs/figures/`, and `tests/test_pipeline.py` completely frozen:
  - Added `requirements-app.txt` (`streamlit==1.69.0`, native Python 3.14 Windows wheels), `.streamlit/config.toml`, `app/__init__.py`, `app/core.py` (strict 21-feature validation, fuzzy typo/case mismatch hints like `lOCodeAndComment` → `locCodeAndComment`, duplicate-header rejection, row-level invalid-row reporting, ID preservation, exact `FEATURE_COLS` ordering), and `app/streamlit_app.py` (4 polished pages: Analytics Dashboard, Individual Prediction, Batch CSV Prediction, Model Intelligence).
  - Serves only the two existing persisted models (`rf_tuned_balanced.joblib` and `lr_balanced.joblib`) with documented thresholds (`0.50`, plus `0.52` for LR Balanced).
  - Added `tests/test_app_core.py` (7 new tests); full suite passed **`17/17` in `6.66s`** (all 10 frozen pipeline tests intact).
  - Live end-to-end browser QA on `http://localhost:8501` passed **all 4 pages** (including uploading a reversed-column mixed batch CSV with valid, zero-Halstead, and invalid rows) with 0 console errors and 0 Streamlit exceptions.
  - Updated `README.md` with app architecture and launch commands.

## In Progress

- None — technical ML pipeline and Streamlit application are complete and verified.

## Remaining Tasks

- [ ] User commits & pushes the new application files via GitHub Desktop (datasets and `.joblib` models remain gitignored).
- [ ] **Dec 29:** Resume GSFC University internship report preparation (paused per instruction).
- [ ] **Dec 30:** QA, report formatting, and verification buffer.
- [ ] **Dec 31:** Submission buffer only.

## Blockers / Risks

- **No active technical blockers.**
- One transient Windows Application Control DLL error occurred on `sklearn.utils.arrayfuncs` immediately after `pip install`; cleared immediately on retry and did not recur.
- **GitHub restriction:** No commits or pushes have been made; awaiting explicit user permission.

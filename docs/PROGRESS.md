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
- [x] Completed Final Repository-Packaging Stage (Dec 25, 2026):
  - Updated `load_raw_arff()` default to `download_if_missing=True` so fresh clones auto-download and MD5-verify `jm1.arff` automatically.
  - Added `data/raw/jm1.arff` and `data/processed/*.csv` to `.gitignore` while keeping `data/raw/jm1.arff.md5` tracked (local datasets preserved untouched).
  - Updated `README.md`, `docs/DATASET_VALIDATION.md`, and `docs/INTERNSHIP_REPORT.md` with dataset exclusion policy, attribution, and manual/auto download steps.
  - Verified automatic download + MD5 verification + parsing (`10,885` rows) into a temporary directory when the raw file was absent.
  - Confirmed `pytest -v` (`5/5 passed` in `5.41s`) and inspected the full `40`-file commit list via `git status --untracked-files=all --short`.

## In Progress

- None — ready for the user's first GitHub commit via GitHub Desktop.

## Remaining Tasks (Dec 30 QA & Formatting Buffer)

- [ ] User commits & pushes the staged repository via GitHub Desktop.
- [ ] User review of `docs/INTERNSHIP_REPORT.md` and adaptation into GSFC University's official Word/PDF report template (inserting university administrative pages, guide/company details, certificates).
- [ ] Final submission packaging before December 31, 2026.

## Blockers / Risks

- **No active technical blockers.**
- One transient Windows Application Control DLL error occurred on `sklearn.utils.arrayfuncs` immediately after `pip install`; cleared immediately on retry and did not recur.
- **GitHub restriction:** No commits or pushes have been made; awaiting explicit user permission.

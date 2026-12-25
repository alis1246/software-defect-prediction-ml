# Software Defect Prediction and Analysis Using Machine Learning

**Report Draft Type:** Technical Internship Report Material (adaptable to GSFC University official report template)  
**Institution:** GSFC University  
**Submission Deadline:** December 31, 2026  
**Draft Status:** Complete First Draft (Generated December 25, 2026 — ahead of December 29 target)  
**Repository:** `software-defect-prediction-ml`  

> **Note on academic integrity:** All dataset counts, statistical test values, model metrics, confusion matrices, and feature-importance figures in this draft were generated directly from executed Python scripts stored in this repository. No fabricated results, screenshots, external approvals, certificates, or unverified claims are included. University-specific administrative pages (certificate, declaration, acknowledgement, company letter, guide signature) should be inserted from GSFC University's official template without altering the empirical findings.

---

## Abstract

Software defect prediction aims to identify defect-prone modules early in the development lifecycle so quality-assurance teams can prioritize code reviews and testing effort. This project implements a complete, reproducible, leakage-safe machine learning pipeline on the public **NASA PROMISE JM1** software defect dataset (`10,885` C-language modules, `21` static code metrics, binary target `defects`).

A rigorous data-quality audit uncovered several issues that contradict or complicate the dataset's published metadata: inverted class counts in the OpenML prose description (actual data has `8,779` non-defective / `80.65%` and `2,106` defective / `19.35%`), `5` rows containing missing (`?`) values despite metadata claiming none, `2` dummy sentinel rows at the top of the file, `1,332` rows (`12.24%`) whose entire 16-column Halstead/line-count block is simultaneously zero, `1,973` exact duplicate rows, `88` conflicting-label feature-vector groups, and `31` highly correlated feature pairs (`|r|` or `|ρ| ≥ 0.95`).

After removing the `2` sentinel rows, `5` missing rows, and `1,973` exact full-row duplicates while **retaining all 88 conflicting-label groups** (`8,905` rows, `8,817` unique feature-vector groups, `22.49%` defective), models were evaluated using **group-aware splitting (`StratifiedGroupKFold`)** grouped by exact 21-feature vectors so zero identical metric vectors crossed between training and testing. On the 5-fold group-aware cross-validation (CV) training set (`7,123` rows), Logistic Regression (Balanced) achieved mean ROC-AUC **`0.7027 ± 0.0118`** and F1 **`0.4501`**, while Tuned Balanced Random Forest achieved mean ROC-AUC **`0.7054 ± 0.0117`**, PR-AUC **`0.4330 ± 0.0272`**, and F1 **`0.4571`**. On the untouched group-aware holdout test set (`1,782` rows, `401` defective), unweighted models maximized accuracy (`0.7817` / `0.7811`) only barely above a majority-class dummy baseline (`0.7750`) while missing `85%–88%` of defective modules; applying `class_weight="balanced"` or training-derived threshold tuning lifted recall to **`0.5162–0.5786`** and F1 to **`0.4328–0.4598`**, with PR-AUC **`0.4059–0.4249`** (nearly **1.8×–1.9×** the `0.2250` no-skill baseline). Sensitivity experiments quantify how duplicate retention (`+0.027` to `+0.030` ROC-AUC), conflicting-label removal (`+0.015` ROC-AUC), and zero-Halstead exclusion shift measured performance. Permutation importance shows module size (`loc`) and blank lines (`lOBlank`) dominate Random Forest generalization, while correlated Halstead metrics distort raw Gini impurity and linear regression coefficients.

---

## 1. Introduction and Objectives

### 1.1 Background

Manual testing and peer inspection of every module in large software systems are expensive and time-consuming. Historical static code metrics—such as lines of code, McCabe cyclomatic complexity, and Halstead complexity measures—allow teams to build binary classifiers that rank modules by defect risk.

However, empirical software engineering research (notably Menzies et al., 2004, and Shepperd et al., 2013) cautions that classic public defect datasets suffer from class imbalance, duplicate records, conflicting labels, and misleading accuracy metrics. Therefore, building a trustworthy defect predictor requires **data validation, leakage prevention, and honest evaluation** just as much as model fitting.

### 1.2 Project Objectives

1. Acquire and integrity-verify the authoritative public **NASA PROMISE JM1** dataset.
2. Perform a thorough data-quality audit checking schema, missingness, anomalies, duplicates, conflicting labels, and multicollinearity.
3. Conduct exploratory and non-parametric statistical analysis to characterize defective vs. non-defective modules.
4. Build reproducible, leak-free scikit-learn pipelines comparing a trivial baseline, **Logistic Regression**, and **Random Forest Classifier**.
5. Address class imbalance transparently using `class_weight="balanced"` and training-derived decision-threshold tuning.
6. Evaluate models with **Precision, Recall, F1-score, ROC-AUC, PR-AUC (Average Precision), Confusion Matrix**, and Accuracy (contextualized against the baseline).
7. Quantify how cleaning and splitting decisions affect results via a controlled **sensitivity analysis**.
8. Interpret model behavior using standardized Logistic Regression coefficients and Random Forest permutation vs. Gini impurity importance.
9. Produce clean code, automated verification tests, visualizations, and technical documentation suitable for academic submission.

### 1.3 Project Scope and Constraints

To keep the project reliable, reproducible, and academically defensible within the internship timeline, scope was intentionally restricted to classical tabular ML using **Python 3.14.7**, **Pandas**, **NumPy**, **SciPy**, **Matplotlib**, **Seaborn**, and **Scikit-learn**. Deep learning, web applications, APIs, databases, and cloud deployments were excluded by design.

---

## 2. Dataset Source, Description, and Validation

### 2.1 Provenance and Integrity Check

| Attribute | Verified Value |
|---|---|
| Dataset | NASA PROMISE `JM1` (OpenML ID `1053`, version `1`) |
| File ID & Format | `53936` / `ARFF` (`861,589` bytes) |
| Download URL | `https://openml.org/data/v1/download/53936/jm1.arff` |
| MD5 Checksum | `0c19aefce52ccb955d0de57e4c0fe8bf` (verified against OpenML metadata) |
| Original Source | NASA Metrics Data Program (MDP) — C-language real-time predictive ground system |
| Archive / Donor | PROMISE Repository (`promise.site.uottawa.ca`), donated by Tim Menzies (Dec 2, 2004) |
| License / Redistribution | OpenML lists `"Public"`; PROMISE header requests following repository acknowledgment guidelines (no formal SPDX license; see note below) |
| Citation | Sayyad Shirabad, J., & Menzies, T. J. (2005). *The PROMISE Repository of Software Engineering Databases*. University of Ottawa. |

Locally, the downloaded file sits unmodified at `data/raw/jm1.arff` with its checksum documented in `data/raw/jm1.arff.md5`. **Redistribution policy:** The `jm1.arff` header states it is made publicly available for repeatable software engineering research and asks users to follow PROMISE acknowledgment guidelines. Although U.S. government works are generally public domain, NASA MDP contact Mike Chapman was affiliated with Galaxy Global Corporation (a contractor), and OpenML uses an informal `"Public"` label rather than a formal SPDX license (e.g., `CC0-1.0`). Therefore, **`data/raw/jm1.arff` and the regenerable `data/processed/jm1_cleaned_primary.csv` are excluded from public Git tracking**, while `data/raw/jm1.arff.md5` is committed. On a fresh clone, running `python -m src.run_all` automatically downloads `jm1.arff` from OpenML and verifies its MD5 checksum before processing.

### 2.2 Schema and Target Variable

- **Raw dimensions:** `10,885` rows × `22` columns (`21` numeric static code metrics + `1` binary target).
- **Target column:** `defects` (`false` → `0` non-defective; `true` → `1` defective).
- **Exact naming note:** Column 16 in the ARFF header is `locCodeAndComment` (lowercase `oc`), whereas OpenML's prose description writes `lOCodeAndComment`.

The 21 predictor attributes group into:
- **McCabe / Size (4):** `loc`, `v(g)`, `ev(g)`, `iv(g)`
- **Halstead derived & length (8):** `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`
- **Line counts (4):** `lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment`
- **Halstead base counts (4):** `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`
- **Control-flow (1):** `branchCount`

### 2.3 Key Data-Quality Findings (Actual Inspection)

1. **Inverted class counts in OpenML prose metadata:** The text description states `false: 2,106 (19.35%)` and `true: 8,779 (80.65%)`. Direct parsing of `jm1.arff` proves the reverse: **`false` = `8,779` (`80.65%`)** and **`true` = `2,106` (`19.35%`)**, a **`4.17 : 1`** imbalance ratio.
2. **Undocumented missing values:** Although metadata claims `Missing attributes: None`, **`5` rows** (0-based raw indices `143, 358, 1598, 4214, 8279`; `2` non-defective, `3` defective) contain `?` across `5` columns (`uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`), totaling **`25` missing cells** (`0.046%` of rows).
3. **Two dummy/sentinel rows at the top of the file:**
   - Raw row `0`: fractional counts in integer-count fields (`loc=1.1, v(g)=1.4, ev(g)=1.4, iv(g)=1.4, n=1.3, lOCode=2, lOComment=2, lOBlank=2, locCodeAndComment=2, defects=false`).
   - Raw row `1`: all 21 numeric features identically equal to `1` (`defects=true`), violating Halstead/McCabe definitions.
4. **All-zero Halstead extraction block:** **`1,332` rows** in base-clean data (`12.24%`; **`971` rows** after exact deduplication) have all 16 Halstead and line-count columns simultaneously equal to `0` while `loc` ranges from `4` to `1,129` and McCabe metrics are positive. In the primary dataset, their defective rate is **`31.10%`** vs. **`21.44%`** for non-zero Halstead modules, strongly suggesting an extractor failure rather than true zero-token functions.
5. **Exact duplicates and conflicting labels:** After removing the `2` sentinel rows and `5` missing rows (`10,878` base-clean rows), **`1,973` exact full-row duplicates** exist. Moreover, **`88` unique feature vectors** (`889` base-clean rows, `8.17%`) carry **both** `false` and `true` labels. The largest conflicting group (`feature_group_id=15`) has `172` non-defective and `1` defective instance (original defect rate `0.58%`).
6. **Severe skewness and multicollinearity:** Features are heavily right-skewed (e.g., `e` skewness `41.848`, median `3,424.18` vs. max `31,079,782.27`; `locCodeAndComment` is `85.85%` zeros; `lOComment` is `61.02%` zeros in primary data). **`31` feature pairs** exhibit `|Pearson r| ≥ 0.95` or `|Spearman ρ| ≥ 0.95` (including `e`–`t`: `r = 1.00000`, `ρ = 1.00000`; `v`–`b`: `r = 0.99999`, `ρ = 0.99951`).

*(Visual evidence: `outputs/figures/01_class_distribution.png`, `outputs/figures/02_data_quality_audit.png`)*

---

## 3. Methodology

### 3.1 Approved Cleaning and Dataset Variants

Rather than discarding ambiguous real-world software modules, the **approved primary cleaning pipeline** (`src/data_loader.py`) executes:
1. Verify MD5 digest of `data/raw/jm1.arff`.
2. Remove the `2` dummy sentinel rows (raw indices `0, 1`).
3. Remove the `5` rows with missing `?` values (`0.046%`).
4. Remove **`1,973` exact duplicate rows** (identical across all 21 features + `defects`).
5. **Retain all `88` conflicting-label groups** (`176` rows, `1.98%` of primary dataset).
6. Assign deterministic `feature_group_id` from exact 21-metric tuples so no identical feature vector can appear in both training and testing.

| Dataset Variant | Rows | Unique Feature Groups | Conflicting Groups | Non-defective (`0`) | Defective (`1`) | Imbalance (`0:1`) |
|---|---:|---:|---:|---:|---:|---:|
| Raw ARFF | 10,885 | — | — | 8,779 (80.65%) | 2,106 (19.35%) | 4.17 : 1 |
| `no_dedup` (Base clean, keep multiplicity) | 10,878 | 8,817 | 88 (889 rows) | 8,776 (80.68%) | 2,102 (19.32%) | 4.18 : 1 |
| **`primary` (Exact dedup, retain conflicts)** | **8,905** | **8,817** | **88 (176 rows)** | **6,902 (77.51%)** | **2,003 (22.49%)** | **3.45 : 1** |
| `conflict_free` (Drop 88 conflicting groups) | 8,729 | 8,729 | 0 | 6,814 (78.06%) | 1,915 (21.94%) | 3.56 : 1 |
| `primary_no_zero_halstead` | 7,934 | 7,885 | 49 (98 rows) | 6,233 (78.56%) | 1,701 (21.44%) | 3.66 : 1 |

### 3.2 Methodological Implication of Conflicting-Label Groups

Retaining conflicting-label groups after exact full-row deduplication collapses each conflicting group to **exactly one `false` row and one `true` row**, regardless of original multiplicity. For instance:

| Group Rank | Raw Total Rows | Raw `false` | Raw `true` | Raw Defect Rate | Share After Exact Dedup |
|---:|---:|---:|---:|---:|---:|
| G1 (`id=15`) | 173 | 172 | 1 | 0.58% | 50.00% (1 `false`, 1 `true`) |
| G2 (`id=19`) | 125 | 122 | 3 | 2.40% | 50.00% (1 `false`, 1 `true`) |
| G3 (`id=30`) | 102 | 91 | 11 | 10.78% | 50.00% (1 `false`, 1 `true`) |
| G4 (`id=25`) | 34 | 33 | 1 | 2.94% | 50.00% (1 `false`, 1 `true`) |
| G5 (`id=200`) | 31 | 30 | 1 | 3.23% | 50.00% (1 `false`, 1 `true`) |

Across all 88 conflicting groups, the unweighted mean original defect rate is `35.01%` (`132` true vs. `757` false raw rows). Collapsing duplicates prevents frequent tiny modules from dominating model loss and metrics, while also imposing an irreducible error floor on those `176` conflicting rows (`50%` maximum per-pair accuracy). Therefore, sensitivity variants (`no_dedup` and `conflict_free`) are reported alongside the primary benchmark.

### 3.3 Leakage-Safe Splitting and Cross-Validation

- **Holdout Split:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, fold `0` as untouched test set:
  - Training set: **`7,123` rows** (`7,053` groups, `1,602` defective = `22.49%`)
  - Holdout test set: **`1,782` rows** (`1,764` groups, `401` defective = `22.50%`)
  - **Overlapping feature-vector groups: `0`** (verified programmatically and by `pytest`).
- **Model Selection & CV:** `5-fold StratifiedGroupKFold` strictly inside the training set. All preprocessing steps (`log1p`, `StandardScaler`), hyperparameter tuning (`GridSearchCV`), and decision-threshold selection (`oof_max_f1`) were fit strictly on training folds without touching the holdout test set.

### 3.4 Models and Preprocessing Pipelines

1. **Dummy Classifier (`strategy="most_frequent"`):** Non-informative baseline demonstrating why Accuracy alone fails under class imbalance.
2. **Logistic Regression:** `FunctionTransformer(np.log1p)` → `StandardScaler()` → L2-regularized `LogisticRegression(max_iter=2000, random_state=42)`. Compared unweighted vs. `class_weight="balanced"`; tuned regularization strength over `alpha ∈ {0.1, 1.0, 10.0, 100.0}` (`alpha = 1.0`, equivalent to `C = 1.0`, achieved best CV ROC-AUC `0.7027`).
3. **Random Forest Classifier:** Scaling omitted (tree splits are monotone-invariant). Compared default (`n_estimators=300, max_depth=12, min_samples_leaf=5`) unweighted vs. `class_weight="balanced"`, plus a tuned balanced model (`GridSearchCV` with `n_estimators=300` over `max_depth ∈ {8, 12, 20, None}`, `min_samples_leaf ∈ {2, 5, 10}` → best `max_depth=8, min_samples_leaf=10`, CV ROC-AUC `0.7055`; refit and evaluated with `n_estimators=400`, CV ROC-AUC `0.7054`). Because tuned hyperparameters were evaluated on the same 5-fold CV splits of the training set (not nested CV), CV scores for tuned configurations carry a minor risk of optimistic bias; final generalization claims therefore rely on the untouched holdout test set.

### 3.5 Evaluation Metrics

- **Precision, Recall, F1-score** (positive class = `defects = 1`)
- **ROC-AUC** (ranking ability across thresholds)
- **PR-AUC / Average Precision** (informative for imbalanced binary tasks; no-skill baseline equals positive prevalence `0.225`)
- **False Alarm Rate (`PF = FP / (FP + TN)`)** (classic NASA PROMISE defect-detection metric)
- **Confusion Matrix** (`TN, FP, FN, TP`)
- **Accuracy** (reported only alongside the `0.7750` dummy baseline)

---

## 4. Exploratory Data Analysis and Statistical Findings

Running `src/eda.py` on the primary dataset (`8,905` rows) produced `eda_descriptive_stats.csv`, `eda_mann_whitney_tests.csv`, and figures `01`–`06`.

Because metrics are strongly skewed and non-normal, two-sided **Mann-Whitney U tests** with **Benjamini-Hochberg FDR adjustment** (`α = 0.05`) were used to compare defective vs. non-defective distributions, paired with **rank-biserial correlation `r`** as a non-parametric effect size (`r > 0` means defective modules tend to have larger values).

**All 21 of 21 metrics** show statistically significant differences (`FDR q < 0.05`). The top 10 features by `|r|` are:

| Rank | Feature | Median (Non-def.) | Median (Def.) | Rank-Biserial `r` | FDR `q`-value |
|---:|---|---:|---:|---:|---:|
| 1 | `loc` | 24.0 | 47.0 | +0.3686 | `2.31 × 10⁻¹³⁸` |
| 2 | `iv(g)` | 2.0 | 4.0 | +0.2892 | `7.25 × 10⁻⁸⁹` |
| 3 | `v(g)` | 4.0 | 6.0 | +0.2795 | `2.67 × 10⁻⁸¹` |
| 4 | `branchCount` | 7.0 | 11.0 | +0.2794 | `2.67 × 10⁻⁸¹` |
| 5 | `l` | 0.07 | 0.04 | −0.2533 | `1.36 × 10⁻⁶⁶` |
| 6 | `lOBlank` | 3.0 | 5.0 | +0.2337 | `1.31 × 10⁻⁵⁷` |
| 7 | `lOCode` | 15.0 | 25.0 | +0.2087 | `1.31 × 10⁻⁴⁵` |
| 8 | `uniq_Opnd` | 12.0 | 19.0 | +0.2040 | `1.04 × 10⁻⁴³` |
| 9 | `b` | 0.09 | 0.18 | +0.2004 | `2.71 × 10⁻⁴²` |
| 10 | `v` | 266.58 | 528.81 | +0.1999 | `4.13 × 10⁻⁴²` |

> **Statistical significance vs. practical importance:** With a large sample (`n = 8,905`), even small distributional differences produce extremely small `p`-values (`q` from `10⁻²⁴` to `10⁻¹³⁸`). **Statistical significance (`FDR q < 0.05`) does not imply large practical effect size or strong multivariate predictive importance.** For example, `locCodeAndComment` (`q = 1.68 × 10⁻³²`) has a small effect size (`r = +0.1055`) and minimal Random Forest permutation impact (`0.00147`); `ev(g)` (`q = 2.28 × 10⁻⁴⁰`, `r = +0.1685`) drops only `0.00127` in holdout ROC-AUC when permuted; and `t` (`q = 4.14 × 10⁻³⁷`, `r = +0.1866`) shows slightly negative permutation impact (`−0.00149`) due to exact redundancy with `e`. Practical importance is therefore evaluated in Section 6 using out-of-sample **permutation importance**.

Key EDA observations:
- **Size and control-flow complexity** separate classes most strongly: defective modules have nearly double the median lines of code (`47` vs. `24`) and double the median design complexity (`iv(g)`: `4` vs. `2`).
- **Halstead program level (`l`)** is the only negatively associated metric (`r = −0.2533`): lower values indicate less concise/harder-to-read modules, which correlate with more defects.
- **Substantial distributional overlap** remains across every metric (`outputs/figures/03_feature_distributions.png`, `04_metric_boxplots.png`), foreshadowing moderate rather than near-perfect classification ceilings.
- **Extreme redundancy** among Halstead/LOC metrics (`outputs/figures/05_correlation_heatmap.png`): `31` pairs reach `|r|` or `|ρ| ≥ 0.95`.

---

## 5. Experimental Results

### 5.1 Primary 5-Fold Group-Aware Cross-Validation (Training Set, `n = 7,123`)

| Model | Accuracy (Mean ± SD) | Precision | Recall | F1-Score | ROC-AUC (Mean ± SD) | PR-AUC (Mean ± SD) | False Alarm `PF` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | 0.7751 ± 0.0003 | 0.0000 | 0.0000 | 0.0000 | 0.5000 ± 0.0000 | 0.2249 ± 0.0003 | 0.0000 |
| Logistic Regression (Unweighted) | 0.7858 ± 0.0052 | 0.6003 | 0.1461 | 0.2346 | 0.7024 ± 0.0117 | 0.4304 ± 0.0228 | 0.0286 |
| Logistic Regression (Balanced) | 0.6751 ± 0.0088 | 0.3634 | **0.5911** | 0.4501 | 0.7027 ± 0.0118 | 0.4292 ± 0.0228 | 0.3005 |
| Random Forest (Unweighted) | 0.7854 ± 0.0068 | 0.5857 | 0.1530 | 0.2423 | 0.7032 ± 0.0120 | 0.4314 ± 0.0262 | 0.0312 |
| Random Forest (Balanced) | 0.7107 ± 0.0089 | 0.3935 | 0.5281 | 0.4508 | 0.7021 ± 0.0122 | 0.4292 ± 0.0259 | 0.2364 |
| **Random Forest (Tuned, Balanced)** | 0.6960 ± 0.0102 | 0.3821 | 0.5693 | **0.4571** | **0.7054 ± 0.0117** | **0.4330 ± 0.0272** | 0.2672 |

### 5.2 Holdout Test Set Results (`n = 1,782`, `401` Defective, `0` Group Overlap)

| Model | Threshold Mode | Thr. | Acc. | Prec. | Recall | F1 | ROC-AUC | PR-AUC | `PF` | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | `default` | 0.50 | 0.7750 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2250 | 0.0000 | 1381 | 0 | 401 | 0 |
| LR (Unweighted) | `default` | 0.50 | **0.7817** | **0.5682** | 0.1247 | 0.2045 | 0.6831 | 0.4061 | 0.0275 | 1343 | 38 | 351 | 50 |
| LR (Balanced) | `default` | 0.50 | 0.6588 | 0.3458 | **0.5786** | 0.4328 | 0.6831 | 0.4059 | 0.3179 | 942 | 439 | 169 | 232 |
| RF (Unweighted) | `default` | 0.50 | 0.7811 | 0.5514 | 0.1471 | 0.2323 | **0.6975** | **0.4249** | 0.0348 | 1333 | 48 | 342 | 59 |
| RF (Balanced) | `default` | 0.50 | 0.7065 | 0.3862 | 0.5162 | 0.4418 | 0.6888 | 0.4169 | 0.2382 | 1052 | 329 | 194 | 207 |
| RF (Tuned, Balanced) | `default` | 0.50 | 0.6841 | 0.3676 | 0.5611 | 0.4442 | 0.6846 | 0.4163 | 0.2802 | 994 | 387 | 176 | 225 |
| LR (Unweighted) | `oof_max_f1` | 0.24 | 0.6852 | 0.3625 | 0.5262 | 0.4293 | 0.6831 | 0.4061 | 0.2686 | 1010 | 371 | 190 | 211 |
| LR (Balanced) | `oof_max_f1` | 0.52 | 0.6863 | 0.3666 | 0.5411 | 0.4371 | 0.6831 | 0.4059 | 0.2715 | 1006 | 375 | 184 | 217 |
| **RF (Unweighted)** | **`oof_max_f1`** | **0.25** | 0.7020 | 0.3883 | 0.5636 | **0.4598** | **0.6975** | **0.4249** | 0.2578 | 1025 | 356 | 175 | 226 |
| RF (Tuned, Balanced) | `oof_max_f1` | 0.50 | 0.6841 | 0.3676 | 0.5611 | 0.4442 | 0.6846 | 0.4163 | 0.2802 | 994 | 387 | 176 | 225 |

*(Visual evidence: `outputs/figures/07_roc_curves.png`, `08_pr_curves.png`, `09_confusion_matrices.png`, `10_threshold_tradeoff_rf.png`)*

### 5.3 Key Comparative Observations

1. **Why accuracy is misleading:** Unweighted LR (`78.17%`) and RF (`78.11%`) beat the trivial majority-class dummy (`77.50%`) by less than `0.7` percentage points while detecting only `50` and `59` of `401` defective modules (`12.5%` and `14.7%` recall).
2. **Value of imbalance handling:** Using `class_weight="balanced"` (or training-OOF threshold tuning) jumps recall from `~0.12–0.15` to **`0.52–0.58`** and roughly doubles F1-score (`0.20–0.23` → **`0.43–0.46`**), at the realistic cost of raising false alarms (`PF ≈ 0.24–0.32`).
3. **Model capacity vs. data ceiling:** Logistic Regression and Random Forest perform **very closely** on both CV (ROC-AUC `0.7027` vs. `0.7054`) and holdout (`0.6831` vs. `0.6975`). Notably, **unweighted Random Forest with an OOF-tuned threshold (`0.25`)** produced the best overall holdout F1 (`0.4598`), ROC-AUC (`0.6975`), and PR-AUC (`0.4249`), showing that ranking quality + post-hoc threshold calibration can outperform class reweighting alone.
4. **CV-to-holdout gap:** Holdout ROC-AUC is **`0.006–0.021`** lower than the 5-fold CV mean across the five non-dummy models (`~0.5–1.8` CV standard deviations, consistent with normal single-split variance across `1,782` samples and the minor non-nested tuning note in Section 3.4).

### 5.4 Feature Ablations (5-Fold Group-Aware CV on Full Primary Dataset)

| Ablation | Recall | F1-Score | ROC-AUC (Mean ± SD) | PR-AUC (Mean ± SD) |
|---|---:|---:|---:|---:|
| LR (Balanced), all 21 features | 0.5961 | 0.4488 | 0.6989 ± 0.0156 | 0.4254 ± 0.0219 |
| LR (Balanced), drop `t` & `b` | 0.5951 | 0.4490 | 0.6992 ± 0.0155 | 0.4262 ± 0.0216 |
| LR (Balanced) + `halstead_all_zero` flag | 0.5951 | 0.4477 | 0.6988 ± 0.0156 | 0.4253 ± 0.0217 |
| RF (Balanced), all 21 features | 0.5337 | 0.4556 | 0.7052 ± 0.0159 | 0.4376 ± 0.0160 |
| RF (Balanced) + `halstead_all_zero` flag | 0.5337 | 0.4556 | 0.7045 ± 0.0150 | 0.4362 ± 0.0151 |

Neither dropping algebraically redundant `t`/`b` nor adding the explicit `halstead_all_zero` flag materially altered discrimination, indicating models already detect the all-zero block directly from existing metric values (and L2 regularization absorbs `t`/`b` redundancy).

### 5.5 Sensitivity Analysis: Cleaning & Split Strategy (5-Fold CV on Full Variant)

| Variant | Rows | Group CV? | LR ROC-AUC | LR PR-AUC | RF ROC-AUC | RF PR-AUC |
|---|---:|:---:|---:|---:|---:|---:|
| **Primary (exact dedup, retain conflicts)** | 8,905 | Yes | 0.6989 ± 0.0156 | 0.4254 ± 0.0219 | 0.7052 ± 0.0159 | 0.4376 ± 0.0160 |
| `no_dedup` (keep duplicate multiplicity) | 10,878 | Yes | **0.7256 ± 0.0073** | 0.4120 ± 0.0185 | **0.7352 ± 0.0082** | 0.4249 ± 0.0135 |
| `conflict_free` (drop 88 groups) | 8,729 | Yes | 0.7137 ± 0.0240 | 0.4298 ± 0.0325 | 0.7201 ± 0.0234 | **0.4442 ± 0.0280** |
| `naive_split` (primary, NO grouping) | 8,905 | **No** | 0.6981 ± 0.0043 | 0.4256 ± 0.0158 | 0.6997 ± 0.0083 | 0.4308 ± 0.0159 |
| `primary_no_zero_halstead` | 7,934 | Yes | 0.6954 ± 0.0127 | 0.4082 ± 0.0153 | 0.7037 ± 0.0113 | 0.4218 ± 0.0173 |

*(Visual evidence: `outputs/figures/11_sensitivity_comparison.png`)*

**Crucial insights from the sensitivity study:**
1. **Duplicate multiplicity inflates ROC-AUC (`+0.027` LR, `+0.030` RF):** Retaining repeated easy non-defective modules makes ranking look artificially easier, even with group-aware CV. Conversely, PR-AUC is slightly *lower* under `no_dedup` because baseline defect prevalence drops from `22.49%` to `19.32%`.
2. **Conflicting labels impose a measurable ceiling (`+0.015` ROC-AUC when removed):** Removing the `88` ambiguous feature-vector groups raises RF ROC-AUC from `0.7052` to `0.7201` (and PR-AUC to `0.4442`), confirming their real noise cost.
3. **Ungrouped CV *after* exact deduplication did not inflate ROC-AUC:** Because exact deduplication already eliminated same-label duplicates, the only vectors crossing folds in `naive_split` are the `88` conflicting `(false, true)` pairs — which slightly *hurt* RF CV ROC-AUC (`0.6997` vs. `0.7052`) rather than inflating it. Group-aware splitting remains best practice to guarantee strict feature independence.
4. **Zero-Halstead rows carry signal:** Dropping the `971` zero-Halstead rows lowers LR/RF PR-AUC slightly (`0.4254 → 0.4082`, `0.4376 → 0.4218`), reflecting both lower class prevalence (`21.44%` vs. `22.49%`) and the higher defect risk of modules where Halstead extraction failed.

---

## 6. Feature Importance and Model Interpretation

### 6.1 Random Forest: Permutation Importance vs. Gini Impurity

Holding out `15` permutation repeats on the test set (`outputs/figures/13_rf_feature_importance.png`):

| Rank | Feature | Permutation AUC Drop (Mean ± SD) | Gini Impurity Importance |
|---:|---|---:|---:|
| 1 | `loc` | **0.03344 ± 0.00835** | **0.17780** |
| 2 | `lOBlank` | **0.02373 ± 0.00598** | **0.08214** |
| 3 | `uniq_Opnd` | 0.00334 ± 0.00157 | 0.04222 |
| 4 | `i` | 0.00318 ± 0.00186 | 0.04274 |
| 5 | `iv(g)` | 0.00289 ± 0.00119 | 0.04429 |
| 6 | `lOCode` | 0.00249 ± 0.00154 | 0.06451 |
| 7 | `branchCount` | 0.00225 ± 0.00077 | 0.04720 |
| 8 | `total_Opnd` | 0.00213 ± 0.00055 | 0.03039 |

- **`loc` and `lOBlank` dominate** holdout generalization (every other feature falls below `0.0034` AUC drop).
- **Why permutation importance is preferred over Gini impurity here:** Correlated Halstead metrics such as `v` (Gini `0.06514`, perm `-0.00106`), `n` (`0.04813`, `-0.00038`), and `total_Op` (`0.04660`, `-0.00108`) receive substantial training impurity credit yet show zero/slightly negative individual holdout permutation impact because redundant neighbors substitute for them.

### 6.2 Logistic Regression: Standardized Coefficients (`t` and `b` Dropped)

Top 8 features by `|std_coef|` (`outputs/figures/12_lr_coefficients.png`):

| Feature | Standardized Coef. | Odds Ratio (per +1 SD of `log1p`) | Univariate Mann-Whitney `r` |
|---|---:|---:|---:|
| `total_Op` | +1.2427 | 3.4649 | +0.1975 |
| `v` | −1.1166 | 0.3274 | +0.1999 |
| `uniq_Opnd` | +0.8811 | 2.4135 | +0.2040 |
| `loc` | +0.7223 | 2.0591 | +0.3686 |
| `total_Opnd` | −0.6679 | 0.5128 | +0.1923 |
| `lOCode` | −0.3217 | 0.7249 | +0.2087 |
| `lOBlank` | +0.3192 | 1.3760 | +0.2337 |
| `i` | −0.3042 | 0.7377 | +0.1775 |

**Multicollinearity caution:** Although `v`, `total_Opnd`, and `lOCode` all have *positive* univariate correlations with defects (`r ≈ +0.19` to `+0.21`), their conditional linear coefficients turn *negative* because they share `r > 0.94` with `total_Op` and `loc`. This textbook sign-flipping confirms that individual linear coefficients on raw Halstead suites should not be read causally in isolation.

---

## 7. Verification and Software Engineering Quality

An automated `pytest` suite (`tests/test_pipeline.py`) verified:
1. Raw `data/raw/jm1.arff` exists and matches MD5 `0c19aefce52ccb955d0de57e4c0fe8bf`.
2. Raw schema matches all 22 columns and actual counts (`8,779` false, `2,106` true, `5` missing rows, `25` missing cells).
3. Primary cleaning drops exactly `2` sentinel + `5` missing rows, leaves `0` missing cells and `0` exact duplicates, retains all `88` conflicting-label groups, and matches the `176`-row difference vs. `conflict_free`.
4. **Zero feature-vector group overlap** (checked both by `feature_group_id` and exact 21-metric tuples) across the holdout split and all 5 CV folds.
5. Processed CSV, all 13 metric/JSON artifacts, confusion matrix row sums (`= 1,782`), metric bounds, and all 13 PNG visualizations exist and are valid.

---

## 8. Limitations and Future Scope

### 8.1 Limitations

- **Single-project dataset:** JM1 represents one C-language real-time ground system from NASA; results may not generalize to modern object-oriented, web, or distributed codebases.
- **Static metrics ceiling:** McCabe/Halstead metrics ignore developer experience, commit churn, code-review history, requirement volatility, and test coverage, capping achievable discrimination around ~0.68–0.72 ROC-AUC on deduplicated data.
- **Label ambiguity & extraction artifacts:** `88` conflicting feature-vector groups and `1,332` raw (`971` deduplicated) all-zero Halstead rows introduce noise that cannot be eliminated purely by modeling.
- **Multiplicity collapse trade-off:** Exact full-row deduplication alters empirical defect rates within conflicting groups (e.g., `1/173` → `1/2`).
- **Binary outcome only:** Models predict presence/absence of defects rather than defect count or severity.
- **No external cross-project validation:** Models were evaluated within-project via group-aware splits, not across other NASA MDP projects (e.g., `CM1`, `KC1`, `PC1`).

### 8.2 Future Scope

- Evaluate **cross-project defect prediction** across additional audited NASA MDP datasets (e.g., `KC1`, `CM1`, `PC1`) and modern open-source commit-level datasets.
- Add **process and change metrics** (churn, author count, recent bug fixes) when source repositories are available.
- Explore **effort-aware evaluation** (e.g., `Popt` / defects found per lines of code inspected), since reviewing large modules costs more QA effort than small ones.
- Compare calibrated probabilities (`CalibratedClassifierCV`) and gradient-boosted trees while preserving strict group-aware validation.
- Package a lightweight CLI script for scoring new CSV exports of module metrics.

---

## 9. Conclusion

This project delivered a reproducible, thoroughly audited, leakage-safe machine learning pipeline for software defect prediction on the **NASA PROMISE JM1** dataset. By inspecting the actual ARFF file rather than trusting published summaries, the study uncovered critical data-quality issues—inverted metadata counts, missing values, sentinel rows, zero-Halstead extraction failures, duplicate multiplicity, and 88 conflicting-label groups—and quantified their exact impact on evaluation. Both Logistic Regression and Random Forest outperformed a majority-class baseline substantially in defect ranking (PR-AUC ~`0.41–0.43` vs. `0.225` baseline; CV ROC-AUC ~`0.703–0.705`, holdout ROC-AUC ~`0.683–0.698`), while class weighting or training-derived threshold tuning lifted recall from `12%–15%` to `52%–58%`. The completed codebase, tests, figures, and verified result tables provide a transparent, academically defensible foundation ready for adaptation into GSFC University's official internship report template.

---

## References

1. Sayyad Shirabad, J., & Menzies, T. J. (2005). *The PROMISE Repository of Software Engineering Databases*. School of Information Technology and Engineering, University of Ottawa. (`https://www.openml.org/d/1053`)
2. Menzies, T., DiStefano, J., Orrego, A., & Chapman, R. (2004). *Assessing Predictors of Software Defects*. Proceedings of the Workshop on Predictive Software Models (PSM), Chicago.
3. Shepperd, M., Song, Q., Sun, Z., & Mair, C. (2013). Data Quality: Some Comments on the NASA Software Defect Datasets. *IEEE Transactions on Software Engineering*, 39(9), 1208–1215.
4. McCabe, T. J. (1976). A Complexity Measure. *IEEE Transactions on Software Engineering*, SE-2(4), 308–320.
5. Halstead, M. H. (1977). *Elements of Software Science*. Elsevier Science.
6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

## Appendix A: Generated Artifacts Index

- **Local generated models (excluded from Git via `.gitignore`):** `outputs/models/rf_tuned_balanced.joblib` (~8.9 MB), `lr_balanced.joblib` (~2.9 KB), `holdout_split.npz` (~70 KB) — regenerated cleanly by `python -m src.run_all`.
- **Processed data (gitignored, regenerated by `python -m src.run_all`):** `data/processed/jm1_cleaned_primary.csv`
- **Figures (`outputs/figures/`):**
  - `01_class_distribution.png` — Raw vs. cleaning-variant class counts
  - `02_data_quality_audit.png` — Zero-Halstead defect rate & top conflicting groups
  - `03_feature_distributions.png` — `log1p` KDE distributions of 6 key metrics
  - `04_metric_boxplots.png` — Defective vs. non-defective boxplots (8 metrics)
  - `05_correlation_heatmap.png` — Spearman correlation matrix (21 metrics)
  - `06_univariate_effect_sizes.png` — Mann-Whitney rank-biserial correlations
  - `07_roc_curves.png` — Holdout ROC curve comparison
  - `08_pr_curves.png` — Holdout Precision-Recall curve comparison
  - `09_confusion_matrices.png` — Unweighted RF (0.50), Balanced LR (0.50), Tuned-threshold RF (0.25)
  - `10_threshold_tradeoff_rf.png` — Precision/Recall/F1 vs. threshold (training OOF)
  - `11_sensitivity_comparison.png` — 5-variant cleaning & split sensitivity chart
  - `12_lr_coefficients.png` — Standardized LR coefficients (`t` and `b` dropped)
  - `13_rf_feature_importance.png` — RF permutation importance vs. Gini impurity
- **Metrics & Tables (`outputs/metrics/`):** `cleaning_audit.json`, `eda_descriptive_stats.csv`, `eda_mann_whitney_tests.csv`, `eda_summary.json`, `cv_results_primary.csv`, `holdout_results_primary.csv`, `feature_ablations.csv`, `sensitivity_comparison.csv`, `experiment_summary.json`, `lr_coefficients.csv`, `lr_permutation_importance.csv` (computed on the 19-feature non-redundant model without `t` and `b`), `rf_feature_importance.csv`, `interpretation_summary.json`.

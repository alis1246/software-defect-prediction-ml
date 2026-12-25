# NASA PROMISE JM1 Dataset Validation & Data-Quality Audit

## 1. Provenance & Integrity Verification

| Field | Value |
|---|---|
| Dataset name | NASA PROMISE `JM1` (OpenML ID `1053`, version `1`) |
| File ID / Format | `53936` / `ARFF` (861,589 bytes) |
| Direct Download URL | `https://openml.org/data/v1/download/53936/jm1.arff` |
| MD5 Checksum (verified) | `0c19aefce52ccb955d0de57e4c0fe8bf` |
| Original Source | NASA Metrics Data Program (MDP) — C-language real-time predictive ground system |
| Curator / Archive | PROMISE Repository (`http://promise.site.uottawa.ca/SERepository/`), donated by Tim Menzies (Dec 2, 2004) |
| License | Public |
| Canonical Citation | Sayyad Shirabad, J., & Menzies, T. J. (2005). *The PROMISE Repository of Software Engineering Databases*. School of Information Technology and Engineering, University of Ottawa. |

The original file is verified at `data/raw/jm1.arff` locally alongside its tracked checksum record at `data/raw/jm1.arff.md5`. Because OpenML lists `"Public"` without a formal SPDX license, `data/raw/jm1.arff` and `data/processed/jm1_cleaned_primary.csv` are excluded from Git tracking via `.gitignore`; `src/data_loader.py` automatically downloads `jm1.arff` from OpenML when absent and verifies the MD5 digest before parsing.

## 2. Actual Schema & Dimensions

- **Dimensions:** `10,885` rows × `22` columns (`21` numeric static code metrics + `1` binary target).
- **Target variable:** `defects` (`false` → `0` non-defective, `true` → `1` defective).
- **Attribute spelling note:** Column 16 in the actual ARFF header is `locCodeAndComment` (lowercase `oc`), whereas OpenML's prose description prints `lOCodeAndComment`.

Feature groups:
- **McCabe / Size (4):** `loc`, `v(g)`, `ev(g)`, `iv(g)`
- **Halstead derived & length (8):** `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`
- **Line counts (4):** `lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment`
- **Halstead base counts (4):** `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`
- **Control flow (1):** `branchCount`

## 3. Metadata Discrepancies Caught

1. **Inverted class counts in metadata text:** OpenML's prose description states `false: 2106 (19.35%)` and `true: 8779 (80.65%)`. Inspection of the actual ARFF confirms the opposite:
   - `false` (non-defective): **8,779 (80.65%)**
   - `true` (defective): **2,106 (19.35%)**
   - Raw imbalance ratio (`false : true`): **4.17 : 1**
2. **Missing values exist despite metadata claiming "None":** **5 rows** (0-based indices `143, 358, 1598, 4214, 8279`; 3 `true`, 2 `false`) contain `?` across 5 columns (`uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`), totaling **25 missing cells** (0.046% of rows).

## 4. Data-Quality & Leakage Findings

1. **Two dummy/sentinel rows at the top of the raw file:**
   - Row `0`: fractional counts in integer-count fields (`loc=1.1, v(g)=1.4, ev(g)=1.4, iv(g)=1.4, n=1.3, lOCode=2, lOComment=2, lOBlank=2, locCodeAndComment=2, defects=false`).
   - Row `1`: all 21 numeric features identically set to `1` (`defects=true`), structurally impossible under McCabe and Halstead formulas.
2. **Zero-Halstead extraction block:** **1,332 rows (12.24%)** have all 16 Halstead and line-count metrics (`n` through `total_Opnd`) simultaneously equal to `0`, even though `loc` ranges from `4` to `1,129` and McCabe metrics are positive. Their defect rate is **24.40% (325/1,332)** vs. **18.62% (1,778/9,548)** for non-zero complete rows. This indicates probable Halstead extractor failure coded as zeros rather than true zero-token modules.
3. **Exact duplicates & conflicting-label groups (split-leakage risk):**
   - Naive random train/test splitting puts identical metric vectors into both training and test sets, causing data leakage.
   - Multiple distinct C functions produce identical static metric vectors, and **88 feature-vector groups** contain **both** `false` and `true` labels.
4. **Extreme skewness & multicollinearity:**
   - Several metrics span many orders of magnitude (e.g., `e` median `2,031` vs. max `3.108×10⁷`; `lOComment` has 7,282 zeros; `locCodeAndComment` has 9,576 zeros).
   - **14 feature pairs** have `|r| ≥ 0.95` (e.g., `e`–`t`: `r = 1.00000`, `v`–`b`: `r = 0.99970`, `n`–`total_Op`: `r = 0.99569`, `v(g)`–`branchCount`: `r = 0.97196`).
   - Minor rounding/extraction inconsistencies appear in derived columns (`e != v*d` tol 0.5 on 3,978 rows; `branchCount != 2*v(g)-1` on 649 rows; `n != total_Op+total_Opnd` on 141 rows; `l == 0` while `v > 0` on 24 rows).

## 5. Approved Cleaning & Leakage-Safe Strategy

Following project approval, the **primary dataset** applies:
1. Remove the 2 dummy sentinel rows (indices `0`, `1`).
2. Remove the 5 rows with missing `?` values (0.046% of rows).
3. Remove exact duplicate records (`features + defects`) transparently.
4. **Retain all 88 conflicting-label groups** rather than discarding ambiguous modules.
5. Add binary feature `halstead_all_zero` (used in EDA/ablation analysis).
6. Assign deterministic `feature_group_id` by exact 21-feature vector and use **`StratifiedGroupKFold`** for both the ~80/20 holdout split and 5-fold cross-validation so **zero identical feature vectors overlap between train and test**.

### Important Implication of Exact Deduplication on Conflicting-Label Groups

Exact full-row deduplication (`features + defects`) collapses every conflicting-label group to **exactly one `false` row and one `true` row** — regardless of its original frequency. For example, a group with 172 `false` and 1 `true` modules (original defect rate `0.58%`) becomes 1 `false` and 1 `true` (`50%`) after exact deduplication. This:
- Prevents inflating model scores through duplicate multiplicity, **and**
- Creates an inherent Bayes-error floor on those conflicting rows (`50%` maximum per-pair accuracy in the primary dataset).

To make this trade-off completely transparent, `src/train_evaluate.py` runs a **sensitivity comparison** across:
- **`primary`**: exact full-row deduplication + retain conflicting groups + `StratifiedGroupKFold`
- **`no_dedup`**: retain duplicate multiplicity (original empirical group frequencies) + `StratifiedGroupKFold`
- **`conflict_free`**: exact dedup + drop all 88 conflicting-label groups + `StratifiedGroupKFold`
- **`naive_split_leakage`**: exact same `primary` rows, evaluated with naive `StratifiedKFold` (ignoring feature groups)
- **`primary_no_zero_halstead`**: `primary` excluding rows where `halstead_all_zero == 1`

Exact row counts and experimental metrics for every variant are generated by running the pipeline and saved under `outputs/metrics/`.

"""Run the complete reproducible software defect prediction pipeline end-to-end."""

from __future__ import annotations

from src.data_loader import export_processed_and_audit
from src.eda import run_eda
from src.interpret import run_interpretation
from src.train_evaluate import run_training_and_evaluation


def main() -> None:
    print("[1/4] Verifying raw JM1 dataset and exporting cleaned data...")
    audit = export_processed_and_audit()
    p = audit["variants"]["primary"]
    print(
        f"      Primary dataset: {p['n_rows']} rows, {p['n_unique_feature_groups']} groups, "
        f"{p['n_conflicting_feature_groups']} conflicting groups retained."
    )

    print("[2/4] Running EDA, statistical tests, and generating figures 01-06...")
    eda_sum = run_eda()
    print(
        f"      Significant features (FDR < 0.05): {eda_sum['n_significant_features_fdr_005']}/{eda_sum['n_features']}."
    )

    print("[3/4] Training models, running 5-fold group-aware CV, ablations & figures 07-11...")
    exp_sum = run_training_and_evaluation()
    print(
        f"      Holdout split: {exp_sum['split_info']['n_train']} train / "
        f"{exp_sum['split_info']['n_test']} test (overlapping groups = {exp_sum['split_info']['overlapping_groups']})."
    )

    print("[4/4] Computing feature importance & generating figures 12-13...")
    run_interpretation()
    print("Pipeline complete. Outputs saved under data/processed/ and outputs/.")


if __name__ == "__main__":
    main()

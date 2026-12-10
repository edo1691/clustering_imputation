"""Downstream classifier cohorts, labels, and mask-before-assignment contracts."""

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from cluster_representation import classification, load_config, pipeline, storage


def enable_benchmark(path, **settings):
    source = yaml.safe_load(path.read_text())
    source["classification"] = dict(enabled=True, classifiers={"xgboost": {"n_estimators": 8, "max_depth": 2, "n_jobs": 1}}, **settings)
    path.write_text(yaml.safe_dump(source))
    return load_config(path)


def test_synthetic_baseline_and_privacy_are_aligned_and_do_not_peek(small_config_path, monkeypatch):
    config = enable_benchmark(small_config_path)
    original_imputation = classification._masked_imputation
    calls = []
    def checked_imputation(masked, row_mask, *args):
        assert masked.loc[row_mask].isna().all().all()
        calls.append(int(row_mask.sum()))
        return original_imputation(masked, row_mask, *args)
    monkeypatch.setattr(classification, "_masked_imputation", checked_imputation)
    from xgboost import XGBClassifier
    original_fit = XGBClassifier.fit
    fits = []
    def counted_fit(self, X, y, **kwargs):
        fits.append(len(y))
        return original_fit(self, X, y, **kwargs)
    monkeypatch.setattr(XGBClassifier, "fit", counted_fit)
    results = pipeline.run(config)
    assert results[-1].stage == "classification_benchmark"
    assert fits == [150]
    assert len(calls) == 6
    table = storage.read_frame(config, "classification/results.parquet")
    assert len(table) == 7 and set(table["status"]) == {"success"}
    assert table["test_cohort_sha256"].nunique() == table["test_labels_sha256"].nunique() == 1
    baseline = table.loc[table["scenario"].eq("baseline")].iloc[0]
    privacy_zero = table.loc[table["scenario"].eq("gdpr_0")].iloc[0]
    assert privacy_zero["delta_ap"] == 0 and privacy_zero["delta_roc_auc"] == 0
    assert table.loc[table["scenario"].eq("gdpr_100"), "masked_entries"].iloc[0] == 50 * 3
    predictions = storage.read_frame(config, "classification/predictions.parquet")
    expected = predictions.loc[predictions["scenario"].eq("baseline")]
    assert baseline["roc_auc"] == pytest.approx(roc_auc_score(expected["target"], expected["probability"]))
    assert baseline["ap"] == pytest.approx(average_precision_score(expected["target"], expected["probability"]))
    for _, group in predictions.groupby(["scenario", "cluster_configuration_id"]):
        assert group["id_row"].tolist() == expected["id_row"].tolist()
        assert group["target"].tolist() == expected["target"].tolist()
    schema = storage.read_json(config, "classification/schema.json")
    assert schema["predictors"] == ["ft_1", "ft_2", "ft_3"]
    assert schema["target"] == "target"
    assert len(storage.read_frame(config, "classification/precision_recall_curves.parquet")) > 0


def test_all_search_candidates_have_recorded_outcomes(small_search_config_path):
    config = enable_benchmark(small_search_config_path)
    pipeline.run(config)
    table = storage.read_frame(config, "classification/results.parquet")
    assert len(table) == 1 + 3 * 6
    failed = table.loc[table["status"].eq("failed")]
    assert len(failed) == 6
    assert failed[["roc_auc", "ap", "recall"]].isna().all().all()
    assert failed["failure_reason"].str.contains("exceeds").all()


def test_csv_target_and_identifiers_excluded_from_all_model_inputs(small_config_path):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({"ID": np.arange(120), "PAY_AMT1": rng.normal(size=120), "BILL_AMT1": rng.normal(size=120),
                          "AGE": rng.integers(20, 70, 120), "bill_target": rng.integers(0, 2, 120), "gdpr_10": 1})
    csv_path = small_config_path.parent / "records.csv"
    frame.to_csv(csv_path, index=False)
    source = yaml.safe_load(small_config_path.read_text())
    source["dataset"].update(source="csv", path="records.csv")
    small_config_path.write_text(yaml.safe_dump(source))
    config = enable_benchmark(small_config_path, target_column="bill_target")
    assert [feature["name"] for feature in config["features"]] == ["PAY_AMT1", "BILL_AMT1"]
    pipeline.run(config)
    schema = storage.read_json(config, "classification/schema.json")
    assert schema["predictors"] == ["PAY_AMT1", "BILL_AMT1", "AGE"]
    assert {"ID", "id_row", "bill_target", "gdpr_10"} <= set(schema["excluded_columns"])
    table = storage.read_frame(config, "classification/results.parquet")
    assert set(table["status"]) == {"success"}


def test_csv_nonbinary_target_rejected_before_training(small_config_path):
    csv_path = small_config_path.parent / "bad.csv"
    pd.DataFrame({"PAY_AMT1": [1, 2, 3], "label": [0, 2, 1]}).to_csv(csv_path, index=False)
    source = yaml.safe_load(small_config_path.read_text())
    source["dataset"].update(source="csv", path="bad.csv")
    small_config_path.write_text(yaml.safe_dump(source))
    with pytest.raises(ValueError, match="binary"):
        enable_benchmark(small_config_path, target_column="label")


def test_multiple_fixed_models_retain_matching_fits(small_config_path):
    source = yaml.safe_load(small_config_path.read_text())
    source["models"]["run"] = ["constrained_kmeans", "kmeans"]
    model = dict(name="kmeans", parameters=dict(n_clusters=2, random_state=12345, n_init=2), cluster_search=dict(enabled=False, candidates=[2], selected_n_clusters=2))
    (small_config_path.parent / "models/kmeans.yml").write_text(yaml.safe_dump(model))
    small_config_path.write_text(yaml.safe_dump(source))
    config = enable_benchmark(small_config_path)
    pipeline.run(config)
    table = storage.read_frame(config, "classification/results.parquet")
    assert len(table) == 13
    assert set(table["status"]) == {"success"}
    for name, count in (("constrained_kmeans", 3), ("kmeans", 2)):
        index = storage.read_json(config, "classification/clusters/{}/index.json".format(name))
        fitted = storage.read_object(config, index["prefix"] + "/model.joblib")
        assert len(np.unique(fitted.labels_)) == count


def test_categorical_baseline_records_unsupported_privacy_imputation(small_config_path):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({"PAY_AMT1": rng.normal(size=120), "BILL_AMT1": rng.normal(size=120),
                          "CITY": ["a", "b"] * 60, "label": [0, 1] * 60})
    frame.to_csv(small_config_path.parent / "records.csv", index=False)
    source = yaml.safe_load(small_config_path.read_text())
    source["dataset"].update(source="csv", path="records.csv")
    small_config_path.write_text(yaml.safe_dump(source))
    config = enable_benchmark(small_config_path, target_column="label")
    pipeline.run(config)
    table = storage.read_frame(config, "classification/results.parquet")
    assert table.loc[table["scenario"].eq("baseline"), "status"].iloc[0] == "success"
    failed = table.loc[table["status"].eq("failed")]
    assert len(failed) == 5
    assert all(list(value) == ["CITY"] for value in failed["affected_columns"])
    assert failed[["roc_auc", "ap", "recall"]].isna().all().all()

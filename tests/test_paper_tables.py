"""Paper exports must be formatting-only consumers of versioned JSON."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from cluster_representation import load_config, pipeline
from cluster_representation import paper_tables
from cluster_representation.classification import representation_quality


@pytest.fixture
def paper_run(small_search_config_path):
    settings = yaml.safe_load(small_search_config_path.read_text())
    settings["nonconsent"].update(start_percent=10, end_percent=100, step_percent=10)
    settings["classification"] = dict(enabled=True, classifiers={"xgboost": {"n_estimators": 5, "max_depth": 2, "n_jobs": 1}, "logistic_regression": {"max_iter": 200}})
    small_search_config_path.write_text(yaml.safe_dump(settings))
    config = load_config(small_search_config_path)
    pipeline.run(config)
    return config.artifact_dir


def test_json_only_regeneration_and_no_metric_or_model_loading(paper_run, tmp_path, monkeypatch):
    directory = tmp_path / "json_only"
    shutil.copytree(paper_run / "results", directory / "results")
    def forbidden(*args, **kwargs):
        raise AssertionError("Paper export must not load datasets, predictions or models")
    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_csv", forbidden)
        patch.setattr(pd, "read_parquet", forbidden)
        patch.setattr(joblib, "load", forbidden)
        output = paper_tables.export(directory, reference_scenario="gdpr_40")
    for classifier in ("xgboost", "logistic_regression"):
        files = list((output / classifier).glob("*.parquet"))
        assert len(files) == 7
        assert len(list((output / classifier).glob("*.txt"))) == 7
        selected = pd.read_parquet(output / classifier / "clustering_selection.parquet")
        assert selected["selected"].dtype.kind in "iu"
        assert selected["selected"].sum() == 1
        assert selected.loc[selected.selected.eq(1), "m"].iloc[0] == 3
        assert len(selected) == 3
        assert r"skipped\_infeasible" in (output / classifier / "clustering_selection.txt").read_text()
        assert r"\textbf{" in (output / classifier / "clustering_selection.txt").read_text()
        utility = pd.read_parquet(output / classifier / "predictive_utility.parquet")
        assert len(utility) == 11
        assert utility.test_cohort_sha256.nunique() == utility.test_labels_sha256.nunique() == 1
        sensitivity = pd.read_parquet(output / classifier / "consent_sensitivity.parquet")
        assert sensitivity.nc_percent.tolist() == [0, 10, 20, 40, 60, 80, 100]
        assert sensitivity.loc[sensitivity.method_label.eq("Baseline"), "mae"].isna().all()
        privacy = pd.read_parquet(output / classifier / "privacy_preservation.parquet")
        private = privacy.loc[~privacy.method_label.eq("Baseline")]
        assert private.cluster_count.nunique() == private.mean_cluster_size.nunique() == private.minimum_cluster_size.nunique() == 1
        assert set(private.population) == {"fitted_training_customers"}
        overall = pd.read_parquet(output / classifier / "overall_comparison.parquet")
        assert overall.iloc[1].scenario == "gdpr_40"
        assert overall.iloc[1].configuration_id.endswith("k_3")
        assert r"\label{tab:overall_comparison}" in (output / classifier / "overall_comparison.txt").read_text()
        assert r"\label{tab:consent_analysis}" in (output / classifier / "consent_sensitivity.txt").read_text()


def test_report_never_chooses_winner_from_utility(paper_run):
    path = paper_run / "results/v1/utility.json"
    data = json.loads(path.read_text())
    for row in data["records"]:
        if row["configuration_id"].endswith("k_2"):
            row["ap"] = row["f1"] = 1.0
    path.write_text(json.dumps(data))
    plans, _ = paper_tables.build_tables(paper_run, ["xgboost"], "gdpr_40")
    overall = next(frame for _, name, frame, _ in plans if name == "overall_comparison")
    assert overall.iloc[1].configuration_id.endswith("k_3")


def test_missing_stage_and_reference_are_explicit(paper_run):
    with pytest.raises(ValueError, match="reference scenario"):
        paper_tables.build_tables(paper_run)
    (paper_run / "results/v1/representation.json").unlink()
    with pytest.raises(ValueError, match="classification_benchmark") as error:
        paper_tables.build_tables(paper_run, reference_scenario="gdpr_40")
    assert str(paper_run) in str(error.value)


def test_duplicate_selected_configuration_is_rejected(paper_run):
    path = paper_run / "results/v1/clustering.json"
    data = json.loads(path.read_text())
    data["records"][0]["selected"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="selected configuration"):
        paper_tables.build_tables(paper_run, reference_scenario="gdpr_40")


def test_partial_representation_does_not_appear_complete():
    original = pd.DataFrame({"a": [10., 30.], "b": [20., np.nan]})
    imputed = pd.DataFrame({"a": [11., 29.], "b": [np.nan, 40.]})
    result = representation_quality(original, imputed, np.array([True, True]), ["a", "b"])
    assert result["eligible_cells"] == 3 and result["covered_cells"] == 2
    assert result["status"] == "partial"
    assert result["pooled_mae"] is None and result["partial_coverage_mae"] == 1
    empty = representation_quality(original, imputed, np.array([False, False]), ["a", "b"])
    assert empty["pooled_mae"] is None and empty["reason"] == "no_eligible_cells"

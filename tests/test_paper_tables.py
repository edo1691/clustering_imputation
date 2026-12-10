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
        output = paper_tables.export(directory, reference_scenario="gdpr_100")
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
        assert overall.iloc[1].scenario == "gdpr_100"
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
    plans, _ = paper_tables.build_tables(paper_run, ["xgboost"], "gdpr_100")
    overall = next(frame for _, name, frame, _ in plans if name == "overall_comparison")
    assert overall.iloc[1].configuration_id.endswith("k_3")


def test_missing_stage_and_reference_are_explicit(paper_run):
    plans, _ = paper_tables.build_tables(paper_run)
    assert len([name for _, name, _, _ in plans if name.startswith("overall_comparison")]) == 2
    (paper_run / "results/v1/representation.json").unlink()
    with pytest.raises(ValueError, match="classification_benchmark") as error:
        paper_tables.build_tables(paper_run, reference_scenario="gdpr_100")
    assert str(paper_run) in str(error.value)


def test_duplicate_selected_configuration_is_rejected(paper_run):
    path = paper_run / "results/v1/clustering.json"
    data = json.loads(path.read_text())
    data["records"][0]["selected"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="selected configuration"):
        paper_tables.build_tables(paper_run, reference_scenario="gdpr_100")


def test_partial_representation_does_not_appear_complete():
    original = pd.DataFrame({"a": [10., 30.], "b": [20., np.nan]})
    imputed = pd.DataFrame({"a": [11., 29.], "b": [np.nan, 40.]})
    result = representation_quality(original, imputed, np.array([True, True]), ["a", "b"])
    assert result["eligible_cells"] == 3 and result["covered_cells"] == 2
    assert result["status"] == "partial"
    assert result["pooled_mae"] is None and result["partial_coverage_mae"] == 1
    empty = representation_quality(original, imputed, np.array([False, False]), ["a", "b"])
    assert empty["pooled_mae"] is None and empty["reason"] == "no_eligible_cells"


def test_overall_copies_exact_winner_reference_and_baseline(paper_run):
    path = paper_run / "results/v1/utility.json"
    document = json.loads(path.read_text())
    metrics = ("roc_auc", "f1", "ap", "recall")
    expected = dict(zip(metrics, [0.71234, 0.61234, 0.51234, 0.41234]))
    baseline_values = dict(zip(metrics, [0.82345, 0.72345, 0.62345, 0.52345]))
    for row in document["records"]:
        if row["classifier"] != "xgboost":
            continue
        if row["scenario"] == "baseline":
            row.update(baseline_values)
        elif row["configuration_id"].endswith("k_3") and row["scenario"] == "gdpr_100":
            row.update(expected)
        elif row["configuration_id"].endswith("k_3"):
            row.update(dict.fromkeys(metrics, 0.93456))
        elif row["status"] == "success":
            row.update(dict.fromkeys(metrics, 0.95678))
    path.write_text(json.dumps(document))
    output = paper_tables.export(paper_run, ["xgboost"], "gdpr_100")
    frame = pd.read_parquet(output / "xgboost/overall_comparison.parquet")
    assert frame.columns[:10].tolist() == ["method_label", "roc_auc", "f1", "ap", "recall", "nc_percent", "mae", "cluster_count", "mean_cluster_size", "end_to_end_test_seconds"]
    for metric in metrics:
        assert frame.iloc[0][metric] == baseline_values[metric]
        assert frame.iloc[1][metric] == expected[metric]
    latex = (output / "xgboost/overall_comparison.txt").read_text()
    assert r"Method & ROC AUC & F1 & AP & Recall & NC (\%) & MAE" in latex
    assert "Baseline & " + " & ".join(format(baseline_values[key], ".4f") for key in metrics) in latex
    assert "CC & 0.7123 & 0.6123 & 0.5123 & 0.4123" in latex
    assert "0.9346" not in latex and "0.9568" not in latex
    conventional = pd.read_parquet(paper_run / "tables/overall_comparison.parquet")
    pd.testing.assert_frame_equal(conventional, frame)
    assert not (paper_run / "tables/overall_comparison.md").exists()
    assert (paper_run / "tables/overall_comparison.txt").read_text() == latex
    assert not (paper_run / "tables/journal_overall_comparison.tex").exists()
    # A subsequent conventional report refresh keeps the saved reference and values.
    paper_tables.refresh_overall(paper_run, reference_scenario="gdpr_100")
    pd.testing.assert_frame_equal(pd.read_parquet(paper_run / "tables/overall_comparison.parquet"), frame)



def test_evaluation_stage_recovers_f1_without_refitting(paper_run, small_search_config_path, monkeypatch):
    from cluster_representation import classification
    path = paper_run / "results/v1/utility.json"
    document = json.loads(path.read_text())
    expected = [row["f1"] for row in document["records"]]
    for row in document["records"]:
        row.pop("f1", None)
        row.pop("f1_status", None)
    path.write_text(json.dumps(document))
    def forbidden(*args, **kwargs):
        raise AssertionError("Recovery must not refit classifiers or impute")
    monkeypatch.setattr(classification, "_classifier", forbidden)
    monkeypatch.setattr(classification, "_masked_imputation", forbidden)
    result = classification.refresh_results(load_config(small_search_config_path))
    recovered = json.loads(path.read_text())["records"]
    assert [row["f1"] for row in recovered] == expected
    assert result.summary["evaluations_rerun"] == 0
    assert "| ROC AUC | F1 | AP | Recall |" in (paper_run / "tables/classification_comparison.md").read_text()


@pytest.mark.parametrize("issue", ["missing", "duplicated", "failed"])
def test_overall_reference_reports_exact_key(paper_run, issue):
    path = paper_run / "results/v1/utility.json"
    document = json.loads(path.read_text())
    row = next(row for row in document["records"] if row["classifier"] == "xgboost" and row["configuration_id"].endswith("k_3") and row["scenario"] == "gdpr_100")
    if issue == "missing":
        document["records"].remove(row)
    elif issue == "duplicated":
        document["records"].append(dict(row))
    else:
        row.update(status="failed", failure_reason="test replacement failed", roc_auc=1., f1=1., ap=1., recall=1.)
    path.write_text(json.dumps(document))
    if issue != "failed":
        with pytest.raises(ValueError) as error:
            paper_tables.build_tables(paper_run, ["xgboost"], "gdpr_100")
        assert "classifier=xgboost" in str(error.value) and "scenario=gdpr_100" in str(error.value)
        assert "constrained_kmeans/k_3" in str(error.value)
    else:
        plans, _ = paper_tables.build_tables(paper_run, ["xgboost"], "gdpr_100")
        _, _, frame, latex = next(plan for plan in plans if plan[1] == "overall_comparison")
        assert frame.iloc[1][["roc_auc", "f1", "ap", "recall"]].isna().all()
        assert "test replacement failed" in latex and "scenario=gdpr" in latex


def test_missing_overall_utility_metric_names_full_key(paper_run):
    path = paper_run / "results/v1/utility.json"
    document = json.loads(path.read_text())
    row = next(row for row in document["records"] if row["classifier"] == "xgboost" and row["configuration_id"].endswith("k_3") and row["scenario"] == "gdpr_100")
    row.pop("recall")
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError) as error:
        paper_tables.refresh_overall(paper_run, reference_scenario="gdpr_100")
    for value in ("recall", "run=search_run", "method=constrained_kmeans", "configuration=constrained_kmeans/k_3", "classifier=xgboost", "scenario=gdpr_100"):
        assert value in str(error.value)


def test_only_final_scenario_exports_and_obsolete_files_are_removed(paper_run):
    folder = paper_run / "paper/xgboost"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "overall_comparison_gdpr_40.txt").write_text("obsolete")
    paper_tables.export(paper_run, ["xgboost"])
    assert sorted(path.name for path in folder.glob("overall_comparison*")) == ["overall_comparison.parquet", "overall_comparison.txt"]
    frame = pd.read_parquet(folder / "overall_comparison.parquet")
    assert set(frame.iloc[1:].scenario) == {"gdpr_100"}
    assert set(frame.iloc[1:].configuration_id) == {"constrained_kmeans/k_3"}
    assert "gdpr\\_100" in (folder / "overall_comparison.txt").read_text()
    manifest = json.loads((paper_run / "paper/export_manifest.json").read_text())
    assert manifest["overall_scenario"] == "gdpr_100"
    assert manifest["overall_mode"] == "last_configured_scenario"


def test_last_configured_scenario_overrides_old_scenario_metadata(paper_run):
    path = paper_run / "results/v1/clustering.json"
    document = json.loads(path.read_text())
    selected = next(row for row in document["records"] if row["selected"])
    selected["winning_scenario"] = "gdpr_70"
    path.write_text(json.dumps(document))
    plans, _ = paper_tables.build_tables(paper_run, ["xgboost"])
    overall = next(frame for _, name, frame, _ in plans if name == "overall_comparison")
    assert overall.iloc[1].scenario == "gdpr_100"
    assert overall.iloc[1].nc_percent == 100
    assert overall.iloc[1].configuration_id == selected["configuration_id"]


def test_ccc_display_preserves_method_id_and_final_scenario(paper_run):
    for path in (paper_run / "results/v1").glob("*.json"):
        data = json.loads(path.read_text())
        for row in data.get("records", []):
            if row.get("method") == "constrained_kmeans":
                row["method"] = "constrained_coclustering"
            for key in ("configuration_id", "cluster_configuration_id"):
                if key in row:
                    row[key] = row[key].replace("constrained_kmeans/", "constrained_coclustering/")
            if "configured_methods" in row:
                row["configured_methods"] = ["constrained_coclustering"]
        path.write_text(json.dumps(data))
    output = paper_tables.export(paper_run, ["xgboost"])
    overall = pd.read_parquet(output / "xgboost/overall_comparison.parquet")
    row = overall.iloc[1]
    assert row.method_id == "constrained_coclustering"
    assert row.method_label == "CCC"
    assert row.configuration_id == "constrained_coclustering/k_3"
    assert row.scenario == "gdpr_100"
    utility = json.loads((paper_run / "results/v1/utility.json").read_text())["records"]
    source = next(item for item in utility if item["classifier"] == "xgboost" and item["configuration_id"] == row.configuration_id and item["scenario"] == row.scenario)
    for metric in ("roc_auc", "f1", "ap", "recall"):
        assert row[metric] == source[metric]
    for name in ("overall_comparison", "clustering_selection", "consent_sensitivity"):
        assert "CCC" in (output / "xgboost" / (name + ".txt")).read_text()
    assert sorted(path.name for path in (paper_run / "tables").glob("*overall*")) == ["overall_comparison.parquet", "overall_comparison.txt"]


def test_overall_uses_last_configured_scenario_not_maximum_saved_rate(paper_run):
    path = paper_run / "results/v1/run.json"
    data = json.loads(path.read_text())
    data["records"][0]["privacy"]["end_percent"] = 60
    path.write_text(json.dumps(data))
    plans, manifest = paper_tables.build_tables(paper_run, ["xgboost"])
    frame = next(frame for _, name, frame, _ in plans if name == "overall_comparison")
    assert set(frame.iloc[1:].scenario) == {"gdpr_60"}
    assert manifest["overall_scenario"] == "gdpr_60"

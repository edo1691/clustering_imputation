"""CSV ingestion, row identity, privacy simulation, and pipeline regressions."""

import numpy as np
import pandas as pd
import pytest
import yaml

from cluster_representation import load_config, pipeline, storage
from cluster_representation.datasets import load_csv_features
from cluster_representation.generation import generate_features
from cluster_representation.nonconsent import generate_nonconsent, scenario_columns


def csv_setup(config_path, frame, sep=";"):
    source = config_path.parent / "input.csv"
    frame.to_csv(source, sep=sep, index=False)
    settings = yaml.safe_load(config_path.read_text())
    settings["dataset"].update(source="csv", path="input.csv")
    settings["models"]["run"] = ["robust_constrained_coclustering"]
    model = dict(name="robust_constrained_coclustering", parameters=dict(g=2, m=2, seed=12345, n_init=2, iter_max=50, max_init=4, c=100, row_size_min=5, trim_lvl=0.0))
    (config_path.parent / "models/robust_constrained_coclustering.yml").write_text(yaml.safe_dump(model))
    config_path.write_text(yaml.safe_dump(settings))
    return source


def test_csv_pipeline_aligns_preserved_ids_and_selected_features(small_config_path):
    rng = np.random.default_rng(16)
    names = ["PAY_AMT1", "bill_amt1", "pay_amt2", "BILL_AMT2"]
    frame = pd.DataFrame(rng.normal(size=(120, 4)), columns=names)
    frame.insert(0, "id_row", ["{:04d}".format(i) for i in range(120, 0, -1)])
    frame["AGE"] = 25
    frame["default payment next month"] = 1
    csv_setup(small_config_path, frame)
    config = load_config(small_config_path)
    assert config["dataset"]["n_rows"] == 120
    assert config["dataset"]["delimiter"] == ";"
    assert [feature["name"] for feature in config["features"]] == names
    assert "csv/input" in str(config.artifact_dir)
    results = pipeline.run(config)
    features = storage.read_frame(config, "data/features.parquet")
    flags = storage.read_frame(config, "data/nonconsent.parquet")
    assert list(features.columns) == ["id_row"] + names
    assert features["id_row"].tolist() == frame["id_row"].tolist()
    assert list(flags.columns) == ["id_row"] + scenario_columns(config)
    assert flags["id_row"].tolist() == features["id_row"].tolist()
    pd.testing.assert_frame_equal(flags, generate_nonconsent(config, features["id_row"]))
    for scenario in scenario_columns(config):
        percent = int(scenario.rsplit("_", 1)[1])
        assert flags[scenario].sum() == 120 * percent // 100
    split_ids = []
    for split in ("train", "test"):
        data = storage.read_frame(config, "data/{}_features.parquet".format(split))
        indicators = storage.read_frame(config, "data/{}_indicators.parquet".format(split))
        assert data["id_row"].tolist() == indicators["id_row"].tolist()
        assert data.columns.tolist() == ["id_row"] + names
        pd.testing.assert_frame_equal(indicators, flags.set_index("id_row").loc[data["id_row"]].reset_index())
        split_ids.extend(data["id_row"].tolist())
    assert len(set(split_ids)) == 120
    model = storage.read_object(config, "models/model.joblib")
    assert model.n_features_in_ == len(names)
    assert model.result_["w"].shape[0] == len(names)
    metadata = storage.read_json(config, "models/metadata.json")
    assert metadata["feature_order"] == names
    evaluation = results[-1]
    assert len(storage.read_json(config, evaluation.artifacts["metrics"])["scenarios"]) == len(scenario_columns(config))
    synthetic = load_config(small_config_path, dataset_source="synthetic", run_name="synthetic")
    assert synthetic.artifact_dir != config.artifact_dir


@pytest.mark.parametrize("ids", [None, ["a", "a", "b"], ["a", None, "b"]])
def test_csv_assigns_stable_ids_before_privacy_generation(tmp_path, ids):
    frame = pd.DataFrame({"PAY_AMT1": [1, 2, 3], "BILL_AMT1": [3, 4, 5]})
    if ids is not None:
        frame["id_row"] = ids
    path = tmp_path / "rows.csv"
    frame.to_csv(path, index=False)
    first, metadata = load_csv_features(path, "id_row")
    second, _ = load_csv_features(path, "id_row")
    assert first["id_row"].tolist() == [1, 2, 3]
    pd.testing.assert_frame_equal(first, second)
    assert "file_order" in metadata["id_policy"]


def test_csv_requires_expected_prefixes(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"AGE": [20, 30], "target": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="pay_amt or bill_"):
        load_csv_features(path, "id_row")


def test_csv_detects_source_changes_before_generation(small_config_path):
    frame = pd.DataFrame({"PAY_AMT1": [1, 2, 3], "BILL_AMT1": [3, 4, 5]})
    path = csv_setup(small_config_path, frame)
    config = load_config(small_config_path)
    frame.loc[0, "PAY_AMT1"] = 99
    frame.to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError, match="changed after configuration"):
        generate_features(config)
    assert load_config(small_config_path)["dataset"]["sha256"] != config["dataset"]["sha256"]


@pytest.mark.parametrize("assignment", ["nested", "independent"])
def test_privacy_rules_identical_with_external_ids(small_config, assignment):
    small_config["nonconsent"]["assignment"] = assignment
    original = generate_nonconsent(small_config)
    ids = pd.Series(["client_{}".format(i) for i in range(len(original))])
    external = generate_nonconsent(small_config, ids)
    assert external["id_row"].tolist() == ids.tolist()
    pd.testing.assert_frame_equal(original.iloc[:, 1:], external.iloc[:, 1:])


def test_csv_cli_overrides_resolve_paths_and_preserve_synthetic_defaults(small_config_path, monkeypatch):
    folder = small_config_path.parent.parent
    path = folder / "different.csv"
    pd.DataFrame({"pay_amt1": range(20), "BILL_1": range(20, 40)}).to_csv(path, index=False)
    monkeypatch.chdir(folder)
    csv_config = load_config(small_config_path, csv_path="different.csv", run_name="csv_run")
    assert csv_config["dataset"]["path"] == str(path.resolve())
    assert csv_config["dataset"]["n_rows"] == 20
    assert csv_config.artifact_dir.name == "csv_run"
    original = load_config(small_config_path)
    assert original["dataset"].get("source", "synthetic") == "synthetic"
    assert original["dataset"]["n_rows"] == 200
    with pytest.raises(ValueError, match="cannot be combined"):
        load_config(small_config_path, dataset_source="synthetic", csv_path=path)

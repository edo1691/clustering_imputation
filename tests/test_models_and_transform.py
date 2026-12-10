import numpy as np
import pandas as pd
import pytest

from cluster_representation.models import create_model
from cluster_representation.models.constrained_kmeans import ConstrainedKMeans
from cluster_representation.models.spectral_coclustering import (
    SpectralCoclusteringModel,
)
from cluster_representation.prototypes import build_prototypes
from cluster_representation.transformation import transform_test


def test_constrained_kmeans_enforces_minimum_and_roundtrips(small_config, tmp_path):
    model = create_model(small_config.model_config)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 3))
    model.fit(X)
    counts = np.bincount(model.labels_)[1:]
    assert len(counts) == 3
    assert counts.min() >= 5
    assert set(model.predict(X)).issubset({1, 2, 3})

    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = ConstrainedKMeans.load(path)
    np.testing.assert_array_equal(model.predict(X), loaded.predict(X))
    np.testing.assert_array_equal(model.labels_, loaded.labels_)


def test_constrained_kmeans_rejects_infeasible_minimum(small_config):
    config = dict(small_config.model_config)
    config["parameters"] = dict(config["parameters"], n_clusters=3)
    config["constraints"] = dict(config["constraints"], min_cluster_size=31)
    model = create_model(config)
    with pytest.raises(ValueError, match="Infeasible"):
        model.fit(np.ones((90, 2)))


def test_spectral_coclustering_handles_zero_rows_columns_and_persists_assignment(
    tmp_path,
):
    values = np.array(
        [
            [1.0, 0.0, 2.0, 0.0],
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.8, 0.0, 1.8, 0.0],
            [0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    model = SpectralCoclusteringModel(
        {"n_clusters": 2, "random_state": 123, "n_init": 3}
    ).fit(values)

    assert model.labels_.shape == (8,)
    assert set(model.labels_) == {1, 2}
    assert model.column_labels_.shape == (4,)
    assert model.column_labels_[3] == -1
    assert model.preprocessing_["inactive_column_indices"] == [3]
    zero_rows = np.flatnonzero(~np.any(values[:, :3] > 0, axis=1))
    assert np.all(model.labels_[zero_rows] == model.zero_row_cluster_)
    assert np.all(model.predict(values[zero_rows]) == model.zero_row_cluster_)
    assert model.metadata()["constraint_applicability"] == "not applicable"
    assert "nearest_training_centroid" in model.metadata()["assignment_strategy"]

    path = tmp_path / "spectral.joblib"
    model.save(path)
    loaded = SpectralCoclusteringModel.load(path)
    np.testing.assert_array_equal(loaded.labels_, model.labels_)
    np.testing.assert_array_equal(loaded.column_labels_, model.column_labels_)
    np.testing.assert_array_equal(loaded.predict(values), model.predict(values))


def test_spectral_coclustering_rejects_unsupported_input():
    model = SpectralCoclusteringModel(
        {"n_clusters": 2, "random_state": 123, "n_init": 2}
    )
    with pytest.raises(ValueError, match="finite"):
        model.fit(np.array([[0.0, np.inf], [1.0, 2.0]]))
    with pytest.raises(ValueError, match="no non-zero feature columns"):
        model.fit(np.ones((10, 3)))


def test_legacy_robust_rejects_unsupported_row_column_trimming():
    with pytest.raises(ValueError, match="cell-trimming"):
        create_model(
            {
                "name": "robust_constrained_coclustering",
                "parameters": {
                    "n_row_clusters": 2,
                    "n_column_clusters": 2,
                    "random_state": 1,
                    "max_iter": 10,
                    "n_init": 1,
                },
                "constraints": {"min_row_cluster_size": 2},
                "trimming": {"row_fraction": 0.1, "column_fraction": 0.1},
            }
        )


def test_constrained_coclustering_registry_preserves_parameters_and_reload(tmp_path):
    from cluster_representation.models.constrained_coclustering import ConstrainedCoclustering
    parameters = dict(g=2, m=2, seed=12345, iter_max=30, n_init=1,
                      row_size_min=5, trim_lvl=0.0, c=100)
    values = np.random.default_rng(42).normal(size=(60, 4))
    direct = ConstrainedCoclustering(parameters).fit(values)
    model = create_model({"name": "constrained_coclustering", "parameters": parameters}).fit(values)
    assert model.parameters == parameters
    assert model.metadata()["name"] == "constrained_coclustering"
    np.testing.assert_array_equal(model.labels_, direct.labels_)
    np.testing.assert_array_equal(model.column_labels_, direct.column_labels_)
    path = tmp_path / "constrained.joblib"
    model.save(path)
    loaded = ConstrainedCoclustering.load(path)
    np.testing.assert_array_equal(loaded.predict(values), model.predict(values))


def test_constrained_coclustering_default_grid_loads():
    from cluster_representation.config import load_config
    from cluster_representation.robust_support import search_candidates
    config = load_config("config/default.yml").for_model("constrained_coclustering")
    assert [(pair.g, pair.m) for pair in search_candidates(config)] == [
        (g, m) for g in [5, 6, 7] for m in [1, 2, 3]
    ]


def test_prototypes_use_fitted_memberships_and_original_unit_medians(small_config):
    train = pd.DataFrame(
        {
            "id_row": [1, 2, 3, 4],
            "ft_1": [1.0, 9.0, 3.0, 7.0],
            "ft_2": [100.0, 200.0, 300.0, 400.0],
            "ft_3": [1, 2, 3, 4],
        }
    )
    result = build_prototypes(train, [1, 1, 2, 2], small_config, 2)
    assert result["assignments"]["cluster"].tolist() == [1, 1, 2, 2]
    assert result["prototypes"].loc[0, "ft_1"] == 5.0
    assert result["prototypes"].loc[0, "ft_2"] == 150.0
    assert result["prototypes"].loc[0, "ft_3"] == 1.5
    assert result["prototypes"]["n_clients"].tolist() == [2, 2]


def test_transform_replaces_all_features_and_preserves_others(small_config):
    test = pd.DataFrame(
        {
            "id_row": [10, 11],
            "ft_1": [5.0, 8.0],
            "ft_2": [10.0, 20.0],
            "ft_3": [2, 4],
        }
    )
    indicators = pd.DataFrame({"id_row": [10, 11], "gdpr_20": [1, 0]})
    prototypes = pd.DataFrame(
        {
            "cluster": [1, 2],
            "n_clients": [10, 10],
            "ft_1": [1.5, 6.5],
            "ft_2": [15.0, 35.0],
            "ft_3": [1.5, 3.5],
        }
    )
    assignments = pd.DataFrame({"id_row": [10, 11], "cluster": [1, 2]})
    result = transform_test(
        test, indicators, prototypes, assignments, small_config, "gdpr_20"
    )["transformed"]
    assert result.columns.tolist() == ["id_row", "gdpr", "cluster", "ft_1", "ft_2", "ft_3"]
    assert result.loc[0, ["ft_1", "ft_2", "ft_3"]].tolist() == [1.5, 15.0, 1.5]
    assert result.loc[1, ["ft_1", "ft_2", "ft_3"]].tolist() == [8.0, 20.0, 4.0]
    assert result["id_row"].tolist() == [10, 11]


def test_transform_rejects_duplicate_or_missing_join_ids(small_config):
    test = pd.DataFrame(
        {"id_row": [1, 2], "ft_1": [1, 2], "ft_2": [2, 3], "ft_3": [1, 2]}
    )
    indicators = pd.DataFrame({"id_row": [1, 1], "gdpr_20": [0, 1]})
    prototypes = pd.DataFrame(
        {"cluster": [1], "n_clients": [2], "ft_1": [1], "ft_2": [2], "ft_3": [1]}
    )
    assignments = pd.DataFrame({"id_row": [1, 2], "cluster": [1, 1]})
    with pytest.raises(ValueError, match="duplicate IDs"):
        transform_test(
            test, indicators, prototypes, assignments, small_config, "gdpr_20"
        )

"""Versioned experiment summaries written by their producing stages."""

import json
import math
from pathlib import Path

from . import storage, progress
from .models.registry import training_constraints
from .robust_support import ROBUST_MODELS, ClusterPair, search_candidates, uses_candidate_artifacts

SCHEMA_VERSION = 1
DIRECTORY = "results/v1"
from .display_labels import METHOD_LABELS
DEFINITIONS = {
    "notation": {"m": "customer clusters (custom algorithm g)", "p": "feature clusters (custom algorithm m); null for row-only methods"},
    "clustering_validation": {"silhouette": "dimensionless, maximize", "davies_bouldin": "dimensionless ratio, minimize", "calinski_harabasz": "dimensionless variance ratio, maximize", "population": "training customers in the shared fitted preprocessing space", "selection": "equal-weight mean metric ranks, then smaller customer and feature counts; explicit fixed configurations are retained; test utility is never a selection criterion"},
    "roc_auc": {"definition": "ROC AUC from class-1 probabilities", "units": "fraction"},
    "ap": {"definition": "average_precision_score, not trapezoidal PR area", "units": "fraction"},
    "threshold_metrics": {"definition": "precision, recall, F1 and accuracy from probability >= saved decision threshold", "units": "fraction"},
    "mae": {"definition": "absolute error against the replacement actually used, over observed restricted transactional cells", "units": "original feature units; pooled MAE mixes scales"},
    "coverage": {"definition": "covered observed eligible transactional cells divided by observed eligible transactional cells", "units": "fraction"},
    "privacy": {"population": "fitted training customers; reused unchanged for all consent scenarios", "cardinality": "minimum observed fitted size compared with configured minimum; mean size is an aggregation measure"},
    "timing": {"units": "seconds", "clock": "time.perf_counter monotonic wall clock", "replacement": "fresh copy, privacy masking, saved preprocessing, cluster prediction and training-median replacement", "classifier_scoring": "saved classifier preprocessing and predict_proba", "end_to_end": "replacement plus classifier scoring; excludes fitting, metrics and serialization", "baseline": "classifier scoring on original test predictors, with zero replacement time"},
    "protocol": "fixed_classifier: one classifier fit on original training predictors, then the same fitted classifier and held-out cohort for baseline and all privacy scenarios",
}


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def context(config):
    return dict(dataset_id=Path(config["dataset"]["path"]).stem if config["dataset"].get("source") == "csv" else "synthetic",
        run_id=config["output"]["run_name"], seed=config["dataset"]["seed"],
        dataset_fingerprint=storage.stage_fingerprint(config, "generate_dataset"), split_id=storage.stage_fingerprint(config, "split_dataset"))


def save(config, stage, records, artifacts=None, method=None, requires_rerun=None, extra=None):
    common = context(config)
    path = "{}/{}.json".format(DIRECTORY, stage)
    previous = []
    target = config.artifact_dir / path
    if method is not None and target.exists():
        old = json.loads(target.read_text())
        if old.get("split_id") == common["split_id"]:
            previous = [row for row in old["records"] if row.get("method") != method and row.get("method") in config.models_run]
    rows = [dict(common, **record) for record in previous + records]
    document = dict(common, schema_version=SCHEMA_VERSION, stage=stage,
        records=rows, artifacts=artifacts or {}, requires_rerun=requires_rerun or [])
    if extra:
        document.update(extra)
    storage.write_text(config, path, json.dumps(clean(document), indent=2, sort_keys=True, allow_nan=False) + "\n", overwrite_existing=True)
    progress.log("Saved JSON summary | %s", config.artifact_dir / path)
    return path


def run_metadata(config):
    record = dict(dataset_source=config["dataset"].get("source", "synthetic"),
        source_path=config["dataset"].get("path"), source_sha256=config["dataset"].get("sha256"),
        configured_methods=config.models_run, split=config["split"],
        clustering_features=[feature["name"] for feature in config["features"]],
        privacy=config["nonconsent"], replacement_when=config["transformation"]["replace_when"],
        classification=config.get("classification", {}))
    return save(config, "run", [record], extra={"metric_definitions": DEFINITIONS,
        "method_labels": METHOD_LABELS, "method_label_definitions": {"CC": "minimum-size constrained K-means", "CCC": "constrained co-clustering", "RCCC": "custom trimmed Gaussian robust constrained co-clustering"},
        "report_config": {"reference_scenario": None, "consent_rates": [10, 20, 40, 60, 80, 100]}})


def consent(config, indicators):
    rows = []
    for name in indicators.columns[1:]:
        n = len(indicators)
        rows.append(dict(scenario=name, nominal_nc_percent=int(name.rsplit("_", 1)[1]),
            realized_test_nc_rate=float(indicators[name].mean()), test_rows=n,
            nonconsenting_test_rows=int(indicators[name].sum()), restricted_test_rows=int(indicators[name].eq(config["transformation"]["replace_when"]).sum())))
    return save(config, "consent", rows, {"indicators": "data/test_indicators.parquet", "nonconsent": "data/nonconsent.parquet"})


def identifier(method, parameters):
    if method in ROBUST_MODELS:
        return method + "/" + str(ClusterPair(parameters["g"], parameters["m"]))
    return method + "/k_{}".format(parameters["n_clusters"])


def clustering(config, candidates, selection):
    progress.log("Selected configuration | run=%s method=%s | pair=%s customer_clusters=%s rule=%s", config["output"]["run_name"], config.model_config["name"], selection.get("selected_pair"), selection.get("selected_n_clusters"), selection.get("selection_rule"))
    method = config.model_config["name"]
    rows, sizes = [], []
    for candidate in candidates:
        metadata = candidate.get("model_metadata", {})
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        parameters = candidate.get("model_parameters", metadata.get("parameters", {}))
        if isinstance(parameters, str):
            parameters = json.loads(parameters)
        g = int(candidate["n_clusters"])
        p = candidate.get("requested_column_clusters") if method in ROBUST_MODELS else (g if method == "spectral_coclustering" else None)
        pair = ClusterPair(g, int(p)) if method in ROBUST_MODELS else g
        config_id = method + "/" + (str(pair) if method in ROBUST_MODELS else "k_{}".format(g))
        selected = g == selection["selected_n_clusters"] and (not selection.get("selected_pair") or p == selection["selected_pair"]["m"])
        decisions = [item for item in selection.get("candidate_results", []) if item["requested_n_clusters"] == g and (method not in ROBUST_MODELS or item["requested_column_clusters"] == p)]
        decision = decisions[0] if decisions else {}
        values = {name: candidate.get(key) for name, key in (("silhouette", "silhouette_score"), ("davies_bouldin", "davies_bouldin_index"), ("calinski_harabasz", "calinski_harabasz_index"))}
        statuses = {name: candidate.get(name + "_status", "unavailable_not_persisted") for name in values}
        actual_p = candidate.get("actual_column_clusters") or metadata.get("n_column_clusters")
        if actual_p is None and method == "spectral_coclustering":
            actual_p = len({value for value in metadata.get("column_labels", []) if value >= 0}) or None
        rows.append(dict(method=method, configuration_id=config_id, m=g, p=p,
            actual_m=candidate.get("actual_clusters", metadata.get("n_clusters")), actual_p=actual_p,
            selected=int(selected and candidate.get("status", "success") == "success"), selection_score=decision.get("selection_score"),
            winning_scenario=selection.get("winning_scenario", selection.get("selected_scenario", decision.get("winning_scenario", decision.get("selected_scenario")))),
            selection_mode=selection.get("selection_mode", "fixed"),
            tie_break_rule="smaller customer count, then smaller feature count" if selection.get("selection_mode") == "auto" else "not_applicable_fixed_selection",
            selection_score_status="available" if decision.get("selection_score") is not None else "unavailable_or_fixed_configuration", metric_ranks=decision.get("metric_ranks"),
            status=candidate.get("status", "success"), reason=candidate.get("failure_reason"), exclusions=decision.get("exclusion_reasons", []),
            metrics=values, metric_statuses=statuses, cluster_fit_seconds=candidate.get("training_time_seconds", metadata.get("training_time_seconds")),
            parameters=parameters, selection_failure=selection.get("failure_reason"),
            validation_rank_rule=selection.get("selection_rule"),
            selection_rule=selection.get("selection_rule") if selection.get("selection_mode") == "auto" else "Explicit configured counts; validation does not override the supplied choice; no test utility used"))
        counts = metadata.get("training_cluster_sizes", {})
        nonempty = [int(value) for value in counts.values() if value > 0]
        required = training_constraints(config.model_config).get("min_cluster_size")
        sizes.append(dict(method=method, configuration_id=config_id, m=g, p=p, selected=int(selected),
            population="fitted_training_customers", cluster_count=len(nonempty) if nonempty else None,
            mean_cluster_size=sum(nonempty) / len(nonempty) if nonempty else None,
            minimum_cluster_size=min(nonempty) if nonempty else None, configured_minimum=required,
            cardinality_satisfied=min(nonempty) >= required if nonempty and required is not None else None,
            cardinality_status="satisfied" if nonempty and required is not None and min(nonempty) >= required else ("violated" if nonempty and required is not None else "not_applicable_or_fit_unavailable"),
            fitted_cluster_sizes=counts, cluster_fit_seconds=candidate.get("training_time_seconds", metadata.get("training_time_seconds"))))
    save(config, "clustering", rows, method=method)
    save(config, "privacy", sizes, method=method)


def fixed_clustering(config, metadata, metrics):
    method = config.model_config["name"]
    parameters = metadata["parameters"]
    g = parameters["g"] if method in ROBUST_MODELS else parameters["n_clusters"]
    candidate = dict(n_clusters=g, requested_column_clusters=parameters.get("m"),
        actual_clusters=len(metadata["training_cluster_sizes"]), actual_column_clusters=metadata.get("n_column_clusters"),
        model_metadata=metadata, model_parameters=parameters, status="success", training_time_seconds=metadata.get("training_time_seconds"))
    for name, key in (("silhouette", "silhouette_score"), ("davies_bouldin", "davies_bouldin_index"), ("calinski_harabasz", "calinski_harabasz_index")):
        candidate[key] = metrics.get(key)
        candidate[name + "_status"] = metrics.get(name + "_status", "unavailable_not_persisted")
    clustering(config, [candidate], dict(selected_n_clusters=g, selected_pair={"g": g, "m": parameters["m"]} if method in ROBUST_MODELS else None, selection_rule="Fixed configured cluster counts; no test utility used"))


def migrate(config):
    """Adapt persisted JSON only; never derive missing metrics from predictions."""
    run_metadata(config)
    recovered = []
    for name in config.models_run:
        model_config = config.for_model(name)
        if uses_candidate_artifacts(model_config):
            selection = storage.read_json(model_config, storage.selection_artifact_path(model_config))
            candidates = []
            for candidate in search_candidates(model_config):
                record = storage.require_stage(model_config, storage.candidate_stage_key("train_model", candidate, name), storage.candidate_training_fingerprint(model_config, candidate), [])
                candidates.append(record["metadata"])
            clustering(model_config, candidates, selection)
            recovered.append("clustering and privacy for " + name)
        else:
            index_path = "classification/clusters/{}/index.json".format(name)
            if (config.artifact_dir / index_path).exists():
                index = storage.read_json(config, index_path)
                metadata = storage.read_json(config, index["prefix"] + "/metadata.json")
            else:
                metadata = storage.read_json(config, "models/metadata.json")
            report = storage.read_json(config, "metrics/results.json")
            metric_values = {}
            report_method = report.get("model_metadata", {}).get("name")
            if metadata.get("name") == name:
                for metric, key in (("silhouette", "silhouette_score"), ("davies_bouldin", "davies_bouldin_index"), ("calinski_harabasz", "calinski_harabasz_index")):
                    stored = metadata.get("validation_metrics", {})
                    if metric + "_status" in stored:
                        stored = {"value": stored.get(key), "status": stored.get(metric + "_status")}
                    elif report_method in (None, name):
                        stored = report.get("clustering_metrics", {}).get(metric, {})
                    else:
                        stored = {}
                    metric_values[key] = stored.get("value")
                    metric_values[metric + "_status"] = stored.get("status", "unavailable_not_persisted")
                fixed_clustering(model_config, metadata, metric_values)
                recovered.append("fixed clustering and fitted privacy sizes for " + name)
    benchmark_path = config.artifact_dir / "classification/results.json"
    missing = []
    for stage in ("utility", "representation", "scalability"):
        path = config.artifact_dir / DIRECTORY / (stage + ".json")
        summary = json.loads(path.read_text()) if path.exists() else {}
        if (summary.get("split_id") != context(config)["split_id"]
                or not summary.get("records") or summary.get("requires_rerun")):
            missing.append("classification_benchmark: regenerate " + stage + " summary")
    if any("utility" in gap for gap in missing) and benchmark_path.exists():
        old = json.loads(benchmark_path.read_text())
        save(config, "utility", old, {"source": "classification/results.json"}, requires_rerun=["classification_benchmark: legacy utility lacks complete metrics and timing provenance"])
    audit_path = config.artifact_dir / DIRECTORY / "migration.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    original_gaps = audit.get("original_legacy_gaps", audit.get("requires_rerun", missing))
    save(config, "migration", [dict(recovered=recovered, requires_new_experiment=missing)],
         extra={"requires_rerun": missing, "original_legacy_gaps": original_gaps})
    return dict(recovered=recovered, requires_rerun=missing)


def benchmark(config, rows, configurations, restricted_feature_count):
    utilities, representations, timings = [], [], []
    trained = sum(candidate["status"] == "success" for candidate in configurations)
    for row in rows:
        baseline = row["scenario"] == "baseline"
        method = "baseline" if baseline else row["cluster_configuration_id"].split("/", 1)[0]
        identity = dict(method=method, configuration_id=row["cluster_configuration_id"], classifier=row["classifier"], scenario=row["scenario"])
        nominal = 0 if baseline else int(row["scenario"].rsplit("_", 1)[1])
        record = dict(row)
        record.pop("representation", None)
        record.update(identity, nominal_nc_percent=nominal, realized_test_nc_rate=row["nonconsenting_rows"] / row["test_rows"], evaluation_protocol="fixed_classifier")
        for metric in ("roc_auc", "ap", "precision", "recall", "f1", "accuracy"):
            record.setdefault(metric, None)
            record.setdefault(metric + "_status", "unavailable_evaluation_failed" if row["status"] != "success" else "unavailable_not_recorded")
            record.setdefault("delta_" + metric, None)
        utilities.append(record)
        if not baseline:
            representations.append(dict(identity, **row["representation"]))
        timings.append(dict(identity, status=row["status"], reason=row.get("failure_reason"),
            replacement_seconds=row.get("replacement_seconds"), classifier_score_seconds=row.get("classifier_score_seconds"),
            end_to_end_test_seconds=row.get("end_to_end_test_seconds"), classifier_fit_seconds=row.get("classifier_fit_seconds"),
            timing_reason=None if row.get("end_to_end_test_seconds") is not None else "evaluation_did_not_complete",
            test_rows=row["test_rows"], restricted_feature_count=restricted_feature_count,
            fitted_cluster_model_count=trained))
    save(config, "utility", utilities, {"classifier_models": "classification/classifiers", "precision_recall_points": "classification/precision_recall_curves.parquet"})
    save(config, "representation", representations, {"training_prototypes": "classification/imputation"})
    save(config, "scalability", timings)

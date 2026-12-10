"""Leakage-safe downstream classification on shared cohorts and cluster fits."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from . import datasets, nonconsent, preprocessing, prototypes, storage
from .display_labels import display_label
from . import results as run_results
from .randomness import generator
from .robust_support import ROBUST_MODELS, search_candidates, uses_candidate_artifacts


class BenchmarkPreprocessor:
    """Use the existing numeric imputer and train-only categorical encoding."""

    def fit(self, frame, scaling):
        self.feature_order = frame.columns.tolist()
        self.numeric_columns = [name for name in frame if pd.api.types.is_numeric_dtype(frame[name])]
        self.categorical_columns = [name for name in frame if name not in self.numeric_columns]
        self.numeric = None
        self.categorical = None
        if self.numeric_columns:
            self.numeric = preprocessing.FeaturePreprocessor(self.numeric_columns, scaling).fit(frame[self.numeric_columns])
        if self.categorical_columns:
            self.categorical = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            self.categorical.fit(frame[self.categorical_columns])
        return self

    def transform(self, frame):
        if frame.columns.tolist() != self.feature_order:
            raise ValueError("Classifier predictors do not match the saved feature order")
        arrays = []
        if self.numeric is not None:
            arrays.append(self.numeric.transform(frame[self.numeric_columns]))
        if self.categorical is not None:
            arrays.append(self.categorical.transform(frame[self.categorical_columns]))
        return np.hstack(arrays)


def _classifier(name, parameters, seed):
    if name == "xgboost":
        from xgboost import XGBClassifier
        options = dict(parameters, random_state=seed, objective="binary:logistic")
        options.setdefault("eval_metric", "logloss")
        options.setdefault("tree_method", "hist")
        return XGBClassifier(**options)
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        options = dict(parameters, random_state=seed)
        options.setdefault("max_iter", 1000)
        return LogisticRegression(**options)
    raise ValueError("Unknown classifier: {}".format(name))


def capture_fixed_model(config):
    """Retain fixed-model fits before another model overwrites shared paths."""
    if uses_candidate_artifacts(config):
        return
    name = config.model_config["name"]
    metadata = storage.read_json(config, "models/metadata.json")
    model = storage.read_object(config, "models/model.joblib")
    candidate_id = "g_{}_m_{}".format(model.parameters["g"], model.parameters["m"]) if name in ROBUST_MODELS else "k_{}".format(model.parameters["n_clusters"])
    prefix = "classification/clusters/{}/{}".format(name, candidate_id)
    storage.write_object(config, prefix + "/model.joblib", model)
    storage.write_json(config, prefix + "/metadata.json", metadata)
    storage.write_json(config, "classification/clusters/{}/index.json".format(name), {
        "prefix": prefix, "candidate_id": candidate_id,
        "training_fingerprint": storage.stage_fingerprint(config, "train_model"),
    })


def _configurations(config):
    for name in config.models_run:
        model_config = config.for_model(name)
        if uses_candidate_artifacts(model_config):
            for candidate in search_candidates(model_config):
                identifier = str(candidate) if name in ROBUST_MODELS else "k_{}".format(candidate)
                record = storage.require_stage(model_config, storage.candidate_stage_key("train_model", candidate, name), storage.candidate_training_fingerprint(model_config, candidate), [])
                metadata = record["metadata"]
                yield dict(model=name, cluster_configuration_id=name + "/" + identifier,
                    status=metadata["status"], failure_reason=metadata.get("failure_reason"),
                    model_path="models/{}/k_{}/model.joblib".format(name, candidate), metadata=metadata)
        else:
            index = storage.read_json(config, "classification/clusters/{}/index.json".format(name))
            if index["training_fingerprint"] != storage.stage_fingerprint(model_config, "train_model"):
                raise ValueError("Fixed-model benchmark snapshot is incompatible with {}".format(name))
            yield dict(model=name, cluster_configuration_id=name + "/" + index["candidate_id"],
                status="success", failure_reason=None, model_path=index["prefix"] + "/model.joblib",
                metadata=storage.read_json(config, index["prefix"] + "/metadata.json"))


def _data(config):
    settings = config["classification"]
    id_column = config["dataset"]["id_column"]
    target = settings["target_column"]
    cluster_features = storage.read_frame(config, "data/features.parquet")
    if config["dataset"].get("source", "synthetic") == "csv":
        frame, metadata = datasets.load_csv_table(config["dataset"]["path"], id_column, config["dataset"]["delimiter"])
        if metadata["sha256"] != config["dataset"]["sha256"]:
            raise ValueError("CSV changed before classification benchmark")
        labels = datasets.binary_target(frame, target)
    else:
        frame = cluster_features.copy()
        if target in frame:
            raise ValueError("Synthetic target name conflicts with a predictor")
        labels = pd.Series(generator(settings["seed"], "target:classification").binomial(1, settings["positive_probability"], len(frame)), index=frame.index)
    if frame[id_column].tolist() != cluster_features[id_column].tolist():
        raise ValueError("Classification input IDs do not align with clustering data")
    identifiers = {name.casefold() for name in settings["identifier_columns"]} | {id_column.casefold(), "id"}
    privacy_pattern = r"^(?:{}|gdpr|nonconsent)(?:_\d+)?$".format(re.escape(config["nonconsent"]["prefix"]))
    excluded = [name for name in frame if name == target or name.casefold() in identifiers
                or name.casefold().endswith("_id") or name.casefold().startswith("id_")
                or re.fullmatch(privacy_pattern, name, flags=re.IGNORECASE)]
    names = [name for name in frame if name not in excluded]
    if not names:
        raise ValueError("No eligible classification predictors remain after excluding target, identifiers and privacy flags")
    predictors = frame[[id_column] + names].copy()
    targets = pd.DataFrame({id_column: frame[id_column].to_numpy(), target: labels.to_numpy(dtype=np.int8)})
    storage.write_frame(config, "classification/data/predictors.parquet", predictors)
    storage.write_frame(config, "classification/data/targets.parquet", targets)
    splits = {}
    for split in ("train", "test"):
        ids = storage.read_frame(config, "data/{}_features.parquet".format(split))[id_column]
        splits[split] = predictors.set_index(id_column).loc[ids].reset_index()
        splits[split + "_target"] = targets.set_index(id_column).loc[ids].reset_index()
        storage.write_frame(config, "classification/data/{}_predictors.parquet".format(split), splits[split])
        storage.write_frame(config, "classification/data/{}_targets.parquet".format(split), splits[split + "_target"])
    return splits, names, excluded


def _score(labels, probabilities, threshold):
    if len(labels) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Classifier probabilities are invalid or misaligned")
    positive = int(labels.sum())
    predicted = probabilities >= threshold
    predicted_positive = int(predicted.sum())
    metrics = {
        "precision": float(precision_score(labels, predicted, zero_division=0)) if predicted_positive else None,
        "f1": float(f1_score(labels, predicted, average="binary", pos_label=1, zero_division=0)) if positive or predicted_positive else None,
        "accuracy": float(accuracy_score(labels, predicted)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None,
        "ap": float(average_precision_score(labels, probabilities)) if positive else None,
        "recall": float(recall_score(labels, probabilities >= threshold)) if positive else None,
    }
    metrics["precision_status"] = "available" if predicted_positive else "unavailable_no_predicted_positives"
    metrics["f1_status"] = "available" if positive or predicted_positive else "unavailable_no_positive_labels_or_predictions"
    metrics["accuracy_status"] = "available"
    metrics["roc_auc_status"] = "available" if metrics["roc_auc"] is not None else "unavailable_single_test_class"
    metrics["ap_status"] = "available" if positive else "unavailable_no_positive_test_labels"
    metrics["recall_status"] = "available" if positive else "unavailable_no_positive_test_labels"
    if positive:
        precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    else:
        precision, recall, thresholds = np.array([]), np.array([]), np.array([])
    return metrics, precision, recall, thresholds


def _record_scores(row, labels, probabilities, baseline, threshold, curves, predictions, ids):
    metrics, precision, recall, thresholds = _score(labels, probabilities, threshold)
    row.update(metrics)
    row.update(status="success", failure_reason=None)
    for metric in ("roc_auc", "ap", "precision", "recall", "f1", "accuracy"):
        reference = baseline.get(metric)
        row["delta_" + metric] = metrics[metric] - reference if metrics[metric] is not None and reference is not None else None
    keys = ("dataset", "run_id", "seed", "classifier", "scenario", "cluster_configuration_id", "test_cohort_sha256")
    identifiers = {key: row[key] for key in keys}
    for index, (p, r) in enumerate(zip(precision, recall)):
        curves.append(dict(identifiers, point=index, precision=float(p), recall=float(r), threshold=float(thresholds[index]) if index < len(thresholds) else None))
    for identifier, label, probability in zip(ids, labels, probabilities):
        prediction = dict(identifiers, target=int(label), probability=float(probability))
        prediction[ids.name] = identifier
        predictions.append(prediction)


def _masked_imputation(masked, row_mask, model, cluster_preprocessor, cluster_names, medians, predictor_names):
    """Accept only masked test values; assignment sees no original private cells."""
    if not masked.loc[row_mask, predictor_names].isna().all().all():
        raise ValueError("Private predictor values must be masked before imputation")
    if not row_mask.any():
        return masked.copy(), 0
    model_inputs = cluster_preprocessor.transform(masked.loc[row_mask, cluster_names])
    labels = model.predict(model_inputs)
    replacements = medians.set_index("cluster")
    if not set(labels).issubset(set(replacements.index)):
        raise ValueError("Predicted group has no training-derived classification medians")
    result = masked.copy()
    for name in predictor_names:
        result.loc[row_mask, name] = replacements.loc[labels, name].to_numpy()
    if result.loc[row_mask, predictor_names].isna().any().any():
        raise ValueError("Training cluster medians could not impute all masked predictors")
    return result, int(row_mask.sum()) * len(predictor_names)


from . import progress


@progress.stage("# Train Classification Models")
def run(config):
    from .stages import StageResult, _ids_fingerprint
    settings = config["classification"]
    if not settings["enabled"]:
        return StageResult("classification_benchmark", {}, {"enabled": False}, config)
    storage.require_stage(config, "split_dataset", storage.stage_fingerprint(config, "split_dataset"),
        ["data/train_features.parquet", "data/test_features.parquet", "data/train_indicators.parquet", "data/test_indicators.parquet"])
    storage.require_stage(config, "fit_preprocessor", storage.stage_fingerprint(config, "fit_preprocessor"),
        ["preprocessing/preprocessor.joblib"])
    if not (config.artifact_dir / "results/v1/clustering.json").exists():
        run_results.migrate(config)
    run_results.run_metadata(config)
    splits, predictor_names, excluded = _data(config)
    id_column = config["dataset"]["id_column"]
    target = settings["target_column"]
    train, test = splits["train"], splits["test"]
    y_train = splits["train_target"][target].to_numpy(dtype=np.int8)
    y_test = splits["test_target"][target].to_numpy(dtype=np.int8)
    cohort = hashlib.sha256(json.dumps(test[id_column].astype(str).tolist()).encode()).hexdigest()
    label_hash = hashlib.sha256(y_test.tobytes()).hexdigest()
    flags = storage.read_frame(config, "data/test_indicators.parquet").set_index(id_column).loc[test[id_column]]
    full_flags = storage.read_frame(config, "data/nonconsent.parquet").set_index(id_column).loc[test[id_column]]
    pd.testing.assert_frame_equal(flags, full_flags)
    run_results.consent(config, flags.reset_index())
    common = dict(dataset=Path(config["dataset"]["path"]).stem if config["dataset"].get("source") == "csv" else "synthetic",
        run_id=config["output"]["run_name"], seed=settings["seed"], test_rows=len(test),
        test_cohort_sha256=cohort, test_labels_sha256=label_hash, recall_threshold=settings["recall_threshold"])
    rows, curves, predictions = [], [], []
    fitted = {}
    for name, parameters in settings["classifiers"].items():
        progress.log("## %s", name)
        row = dict(common, classifier=name, scenario="baseline", cluster_configuration_id="baseline",
            nonconsenting_rows=0, masked_entries=0, imputed_entries=0, affected_columns=[], status="failed")
        try:
            if len(np.unique(y_train)) != 2:
                raise ValueError("Classifier training requires both binary classes")
            fit_started = time.perf_counter()
            processor = BenchmarkPreprocessor().fit(train[predictor_names], config["preprocessing"]["scaling"])
            classifier = _classifier(name, parameters, settings["seed"])
            with progress.operation("run={} classifier={} training".format(config["output"]["run_name"], name)):
                classifier.fit(processor.transform(train[predictor_names]), y_train)
            row["classifier_fit_seconds"] = time.perf_counter() - fit_started
            scoring_started = time.perf_counter()
            with progress.operation("run={} classifier={} unrestricted baseline scoring".format(config["output"]["run_name"], name)):
                probabilities = classifier.predict_proba(processor.transform(test[predictor_names]))[:, 1]
            row["classifier_score_seconds"] = time.perf_counter() - scoring_started
            row["replacement_seconds"] = 0.0
            row["end_to_end_test_seconds"] = row["classifier_score_seconds"]
            metrics, _, _, _ = _score(y_test, probabilities, settings["recall_threshold"])
            _record_scores(row, y_test, probabilities, metrics, settings["recall_threshold"], curves, predictions, test[id_column])
            storage.write_object(config, "classification/classifiers/{}/model.joblib".format(name), classifier)
            storage.write_object(config, "classification/classifiers/{}/preprocessing.joblib".format(name), processor)
            fitted[name] = (classifier, processor, metrics)
        except (ValueError, RuntimeError, TypeError) as exc:
            row["failure_reason"] = "{}: {}".format(type(exc).__name__, exc)
        if row["status"] != "success":
            progress.logger.error("FAILED run=%s classifier=%s baseline | %s", config["output"]["run_name"], name, row.get("failure_reason"))
        rows.append(row)
    cluster_names = [feature["name"] for feature in config["features"]]
    cluster_preprocessor = storage.read_object(config, "preprocessing/preprocessor.joblib")
    configurations = list(_configurations(config))
    progress.log("# Evaluate GDPR Scenarios")
    evaluation_number = 0
    evaluation_total = len(configurations) * len(nonconsent.scenario_columns(config)) * len(settings["classifiers"])
    for candidate in configurations:
        candidate_error = candidate["failure_reason"] if candidate["status"] != "success" else None
        affected = []
        model, medians = None, None
        try:
            if candidate_error:
                raise ValueError(candidate_error)
            model = storage.read_object(config, candidate["model_path"])
            if candidate["metadata"]["training_id_fingerprint"] != _ids_fingerprint(train[id_column]):
                raise ValueError("Cluster training IDs do not match classification training rows")
            if candidate["metadata"]["feature_order"] != cluster_names or len(model.labels_) != len(train):
                raise ValueError("Cluster feature order or labels are incompatible")
            affected = [name for name in predictor_names if not pd.api.types.is_numeric_dtype(train[name])]
            missing_assignment_columns = [name for name in cluster_names if name not in predictor_names]
            if missing_assignment_columns:
                affected = missing_assignment_columns
                raise ValueError("Clustering inputs were excluded from classifier predictors: {}".format(affected))
            if affected:
                raise ValueError("Existing median replacement cannot impute categorical predictors: {}".format(affected))
            temporary_config = dict(config)
            temporary_config["features"] = [{"name": name} for name in predictor_names]
            medians = prototypes.build_prototypes(train[[id_column] + predictor_names], model.labels_, temporary_config, 1)["prototypes"]
            storage.write_frame(config, "classification/imputation/{}/medians.parquet".format(candidate["cluster_configuration_id"]), medians)
        except (ValueError, RuntimeError, KeyError, OSError) as exc:
            candidate_error = str(exc)
            if not affected:
                affected = list(predictor_names)
        for scenario in nonconsent.scenario_columns(config):
            row_mask = flags[scenario].to_numpy() == config["transformation"]["replace_when"]
            for name in settings["classifiers"]:
                evaluation_number += 1
                evaluation_label = "run={} | {} | {} | {}".format(config["output"]["run_name"], candidate["cluster_configuration_id"], name, scenario)
                progress.log("## %s | evaluation %d/%d", evaluation_label, evaluation_number, evaluation_total)
                replacement_started = time.perf_counter()
                masked = test[predictor_names].copy()
                masked.loc[row_mask, predictor_names] = np.nan
                row = dict(common, classifier=name, scenario=scenario, cluster_configuration_id=candidate["cluster_configuration_id"],
                    cluster_training_status=candidate["status"],
                    nonconsenting_rows=int(flags[scenario].sum()), masked_entries=int(row_mask.sum()) * len(predictor_names),
                    imputed_entries=0, affected_columns=affected if row_mask.any() else [], status="failed")
                try:
                    if name not in fitted:
                        raise ValueError("Baseline classifier did not fit successfully")
                    if candidate_error and (row_mask.any() or candidate["status"] != "success"):
                        raise ValueError(candidate_error)
                    classifier, processor, baseline = fitted[name]
                    with progress.operation(evaluation_label + " feature replacement"):
                        imputed, count = _masked_imputation(masked, row_mask, model, cluster_preprocessor, cluster_names, medians, predictor_names)
                    row["replacement_seconds"] = time.perf_counter() - replacement_started
                    row["representation"] = representation_quality(test, imputed, row_mask, cluster_names)
                    try:
                        pd.testing.assert_frame_equal(imputed.loc[~row_mask], test.loc[~row_mask, predictor_names], check_dtype=False)
                    except AssertionError as exc:
                        raise ValueError("Observed predictor values changed during privacy imputation") from exc
                    row["imputed_entries"] = count
                    scoring_started = time.perf_counter()
                    with progress.operation(evaluation_label + " classifier scoring"):
                        probabilities = classifier.predict_proba(processor.transform(imputed))[:, 1]
                    row["classifier_score_seconds"] = time.perf_counter() - scoring_started
                    row["end_to_end_test_seconds"] = row["replacement_seconds"] + row["classifier_score_seconds"]
                    _record_scores(row, y_test, probabilities, baseline, settings["recall_threshold"], curves, predictions, test[id_column])
                except (ValueError, RuntimeError, TypeError) as exc:
                    row["failure_reason"] = "{}: {}".format(type(exc).__name__, exc)
                    row.setdefault("replacement_seconds", time.perf_counter() - replacement_started)
                if "representation" not in row:
                    row["representation"] = representation_quality(test, None, row_mask, cluster_names, row.get("failure_reason"))
                if row["status"] != "success":
                    progress.logger.error("FAILED %s | %s", evaluation_label, row.get("failure_reason"))
                rows.append(row)
    progress.log("# Results")
    progress.log("Evaluations completed=%d failed=%d total=%d", sum(row["status"] == "success" for row in rows), sum(row["status"] != "success" for row in rows), len(rows))
    run_results.benchmark(config, rows, configurations, len(cluster_names))
    for row in rows:
        row.pop("representation", None)
    metric_columns = [name for metric in ("roc_auc", "ap", "precision", "recall", "f1", "accuracy") for name in (metric, "delta_" + metric, metric + "_status")]
    for row in rows:
        for name in metric_columns:
            row.setdefault(name, None)
    result_path = "classification/results.parquet"
    storage.write_frame(config, result_path, pd.DataFrame(rows))
    storage.write_json(config, "classification/results.json", rows)
    storage.write_frame(config, "classification/precision_recall_curves.parquet", pd.DataFrame(curves, columns=["dataset", "run_id", "seed", "classifier", "scenario", "cluster_configuration_id", "test_cohort_sha256", "point", "precision", "recall", "threshold"]))
    storage.write_frame(config, "classification/predictions.parquet", pd.DataFrame(predictions, columns=["dataset", "run_id", "seed", "classifier", "scenario", "cluster_configuration_id", "test_cohort_sha256", id_column, "target", "probability"]))
    storage.write_json(config, "classification/schema.json", dict(target=target, predictors=predictor_names, excluded_columns=excluded,
        training_rows=len(train), test_rows=len(test), seed=settings["seed"], recall_threshold=settings["recall_threshold"],
        assignment_policy="mask first, then saved training imputer and model.predict; never reuse unmasked test assignments",
        imputation_policy="training-cluster medians across numeric classifier predictors", settings=settings))
    _write_comparison(config, rows)
    artifacts = dict(results=result_path, json="classification/results.json", schema="classification/schema.json", curves="classification/precision_recall_curves.parquet", predictions="classification/predictions.parquet", comparison="tables/classification_comparison.md", journal="tables/journal_classification_comparison.tex")
    summary = dict(classifiers=list(settings["classifiers"]), configurations=len(configurations), outcomes=len(rows), expected_outcomes=len(settings["classifiers"]) * (1 + len(configurations) * len(nonconsent.scenario_columns(config))), successful=sum(row["status"] == "success" for row in rows))
    if summary["outcomes"] != summary["expected_outcomes"]:
        raise RuntimeError("Classification benchmark did not record every expected combination")
    fingerprint = storage._fingerprint({"generation": storage.stage_fingerprint(config, "generate_dataset"),
        "split": storage.stage_fingerprint(config, "split_dataset"), "settings": settings,
        "models": config.model_configs, "schema_version": 1})
    saved_artifacts = list(artifacts.values())
    for name in fitted:
        saved_artifacts.extend(["classification/classifiers/{}/model.joblib".format(name), "classification/classifiers/{}/preprocessing.joblib".format(name)])
    storage.record_stage(config, "classification_benchmark", fingerprint, saved_artifacts,
        {"split_dataset": storage.stage_fingerprint(config, "split_dataset")}, summary)
    return StageResult("classification_benchmark", artifacts, summary, config)


def representation_quality(original_evaluation, replacement, row_mask, feature_names, failure_reason=None):
    """Evaluate restricted transactional cells without exposing originals to assignment."""
    original = original_evaluation.loc[row_mask, feature_names].to_numpy(dtype=float)
    comparable = np.isfinite(original)
    replaced = replacement.loc[row_mask, feature_names].to_numpy(dtype=float) if replacement is not None else np.full(original.shape, np.nan)
    covered = comparable & np.isfinite(replaced)
    errors = np.where(covered, np.abs(original - replaced), 0.0)
    features = []
    for index, name in enumerate(feature_names):
        eligible, count = int(comparable[:, index].sum()), int(covered[:, index].sum())
        complete = eligible > 0 and count == eligible
        features.append(dict(feature=name, eligible_cells=eligible, covered_cells=count,
            absolute_error_sum=float(errors[:, index].sum()) if count else None,
            mae=float(errors[:, index].sum() / count) if complete else None,
            partial_coverage_mae=float(errors[:, index].sum() / count) if count and not complete else None,
            status="complete" if complete else ("partial" if count else "unavailable"), units="original feature units"))
    eligible, count = int(comparable.sum()), int(covered.sum())
    complete = eligible > 0 and count == eligible
    return dict(eligible_cells=eligible, covered_cells=count, targeted_cells=int(original.size),
        coverage=count / eligible if eligible else None,
        pooled_mae=float(errors.sum() / count) if complete else None,
        partial_coverage_mae=float(errors.sum() / count) if count and not complete else None,
        absolute_error_sum=float(errors.sum()) if count else None,
        status="complete" if complete else ("partial" if count else "unavailable"),
        reason=failure_reason if failure_reason else ("no_eligible_cells" if not eligible else (None if complete else "incomplete_replacement")),
        per_feature=features, units="original feature units; pooled value mixes scales")


def _write_comparison(config, rows):
    # Both classification and overall reports consume the persisted utility records.
    rows = storage.read_json(config, "results/v1/utility.json")["records"]
    table = ["### Downstream classification benchmark", "", "| Classifier | Scenario | Cluster configuration | ROC AUC | F1 | AP | Recall | Status |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        configuration_id = row["cluster_configuration_id"]
        method = row.get("method", configuration_id.split("/", 1)[0])
        shown_config = display_label(method) + ("/" + configuration_id.split("/", 1)[1] if "/" in configuration_id else "")
        values = [row["classifier"], row["scenario"], shown_config]
        values += ["—" if row[metric] is None else "{:.6f}".format(row[metric]) for metric in ("roc_auc", "f1", "ap", "recall")]
        values.append(row["status"] + (" - " + row["failure_reason"] if row.get("failure_reason") else ""))
        table.append("| " + " | ".join(values) + " |")
    from . import reporting
    reporting._write_report_with_journal(config, "tables/classification_comparison.md", "\n".join(table) + "\n", overwrite_existing=True)
    from . import paper_tables
    if (config.artifact_dir / "results/v1/utility.json").exists():
        paper_tables.refresh_overall(config.artifact_dir)


@progress.stage("# Refresh saved classification results")
def refresh_results(config):
    """Evaluation-stage recovery from saved predictions, with no model refitting."""
    from .stages import StageResult
    path = "results/v1/utility.json"
    document = storage.read_json(config, path)
    expected = run_results.context(config)
    for key in ("dataset_id", "run_id", "split_id", "dataset_fingerprint"):
        if document.get(key) != expected[key]:
            raise ValueError("Utility summary {} differs from requested {}: {}".format(key, expected[key], document.get(key)))
    rows = document["records"]
    predictions = None
    recovered = 0
    for row in rows:
        if row["status"] != "success":
            for metric in ("roc_auc", "ap", "precision", "recall", "f1", "accuracy"):
                row[metric] = row["delta_" + metric] = None
                row[metric + "_status"] = "unavailable_evaluation_failed"
            continue
        if "f1" in row and "f1_status" in row:
            continue
        key = (row["run_id"], row["classifier"], row["cluster_configuration_id"], row["scenario"])
        counts = row.get("confusion_counts", {})
        if all(name in counts for name in ("tp", "fp", "fn")):
            if counts.get("threshold", row["recall_threshold"]) != row["recall_threshold"]:
                raise ValueError("Saved confusion threshold mismatch for {}".format(key))
            tp, fp, fn = (counts[name] for name in ("tp", "fp", "fn"))
            if any(not isinstance(value, (int, float)) or value < 0 for value in (tp, fp, fn)):
                raise ValueError("Invalid saved confusion counts for {}".format(key))
            denominator = 2 * tp + fp + fn
            row["f1"] = 2 * tp / denominator if denominator else None
            row["f1_status"] = "available" if denominator else "unavailable_no_positive_labels_or_predictions"
        else:
            if predictions is None:
                try:
                    predictions = storage.read_frame(config, "classification/predictions.parquet")
                except FileNotFoundError as exc:
                    raise ValueError("Rerun classification_benchmark: no saved predictions or confusion counts for {}".format(key)) from exc
            selected = predictions
            for field, value in zip(("run_id", "classifier", "cluster_configuration_id", "scenario"), key):
                selected = selected.loc[selected[field].eq(value)]
            id_column = config["dataset"]["id_column"]
            if (len(selected) != row["test_rows"] or selected[id_column].duplicated().any()
                    or set(selected["test_cohort_sha256"]) != {row["test_cohort_sha256"]}):
                raise ValueError("Rerun classification_benchmark: incomplete or duplicated saved predictions for {}".format(key))
            if not selected["target"].isin([0, 1]).all():
                raise ValueError("Invalid saved binary labels for {}".format(key))
            labels = selected["target"].to_numpy(dtype=np.int8)
            if hashlib.sha256(labels.tobytes()).hexdigest() != row["test_labels_sha256"]:
                raise ValueError("Saved label order/hash mismatch for {}".format(key))
            metrics, _, _, _ = _score(labels, selected["probability"].to_numpy(), row["recall_threshold"])
            row["f1"], row["f1_status"] = metrics["f1"], metrics["f1_status"]
        row["f1_recovery"] = "evaluation stage from saved predictions or confusion counts at recorded threshold"
        recovered += 1
    baselines = {}
    for row in rows:
        if row["scenario"] == "baseline":
            if row["classifier"] in baselines:
                raise ValueError("Duplicated baseline for run={} classifier={}".format(expected["run_id"], row["classifier"]))
            baselines[row["classifier"]] = row
    for row in rows:
        baseline = baselines[row["classifier"]].get("f1")
        row["delta_f1"] = row["f1"] - baseline if row.get("f1") is not None and baseline is not None else None
    storage.write_json(config, path, run_results.clean(document))
    storage.write_json(config, "classification/results.json", run_results.clean(rows))
    storage.write_frame(config, "classification/results.parquet", pd.DataFrame(rows))
    _write_comparison(config, rows)
    progress.log("Saved utility F1 | recovered=%d | %s", recovered, config.artifact_dir / path)
    return StageResult("refresh_classification_results", {"utility": path, "comparison": "tables/classification_comparison.md"}, {"recovered_f1": recovered, "evaluations_rerun": 0}, config)

"""Standalone paper exports from versioned JSON summaries only.

This module deliberately has no experiment, dataset, model, or metric imports.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

STAGES = ("run", "clustering", "utility", "representation", "privacy", "scalability", "consent")
METRICS = ("roc_auc", "ap", "precision", "recall", "f1", "accuracy")


def _error(run_dir, stage, message):
    producer = {"clustering": "train_model", "privacy": "train_model", "consent": "split_dataset", "run": "generate_dataset", "utility": "classification_benchmark", "representation": "classification_benchmark", "scalability": "classification_benchmark"}.get(stage, stage)
    raise ValueError("Run {} requires experiment stage {} (summary {}): {}".format(run_dir, producer, stage, message))


from . import progress
from .display_labels import METHOD_LABELS


def _load(run_dir):
    documents = {}
    for stage in STAGES:
        progress.log("Read JSON summary | %s", Path(run_dir) / "results/v1" / (stage + ".json"))
        path = run_dir / "results/v1" / (stage + ".json")
        if not path.is_file():
            _error(run_dir, stage, "missing JSON summary {}".format(path))
        document = json.loads(path.read_text())
        if document.get("schema_version") != 1 or document.get("stage") != stage:
            _error(run_dir, stage, "unsupported summary schema")
        if document.get("requires_rerun"):
            _error(run_dir, stage, "; ".join(document["requires_rerun"]))
        documents[stage] = document
    identity = tuple(documents["run"].get(key) for key in ("dataset_id", "run_id", "split_id", "dataset_fingerprint"))
    for stage, document in documents.items():
        if tuple(document.get(key) for key in ("dataset_id", "run_id", "split_id", "dataset_fingerprint")) != identity:
            _error(run_dir, stage, "summary identity does not match the run and split")
    return documents


def _one(run_dir, stage, records, description):
    if len(records) != 1:
        _error(run_dir, stage, "expected one {}, found {}".format(description, len(records)))
    return records[0]


def _require(run_dir, stage, record, fields):
    missing = [field for field in fields if field not in record]
    if missing:
        _error(run_dir, stage, "missing persisted fields {} for key=(run={}, method={}, configuration={}, classifier={}, scenario={})".format(missing, record.get("run_id"), record.get("method"), record.get("configuration_id"), record.get("classifier"), record.get("scenario")))


def _escape(value):
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
        "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(character, character) for character in str(value))


def _latex(frame, columns, caption, label, notes, bold_selected=False):
    lines = [
        r"\begin{table}[ht]", r"\centering", r"\caption{" + _escape(caption) + "}",
        r"\label{" + label + "}", r"\footnotesize",
        r"\begin{tabular}{" + "l" + "c" * (len(columns) - 1) + "}", r"\hline",
        " & ".join(header for _, header in columns) + r" \\", r"\hline",
    ]
    for row in frame.to_dict(orient="records"):
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if value is None or pd.isna(value):
                rendered = "--"
            elif key in {"m", "p", "cluster_count", "minimum_cluster_size", "configured_minimum", "test_rows", "eligible_cells", "covered_cells", "selected"}:
                rendered = str(int(value))
            elif isinstance(value, bool):
                rendered = "Yes" if value else "No"
            elif isinstance(value, float):
                rendered = "{:.4f}".format(value)
            else:
                rendered = _escape(value)
            if key == "nc_percent" and rendered != "--":
                rendered += r"\%"
            if bold_selected and row.get("selected") == 1:
                rendered = r"\textbf{" + rendered + "}"
            cells.append(rendered)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    if notes:
        lines += [r"\par\scriptsize " + _escape(" ".join(dict.fromkeys(notes)))]
    lines += [r"\end{table}", ""]
    return "\n".join(lines)


def build_tables(run_dir, classifier_filter=None, reference_scenario=None, rates=None):
    run_dir = Path(run_dir)
    documents = _load(run_dir)
    metadata = documents["run"]
    saved_config = metadata.get("report_config", {})
    saved_scenarios = sorted({row["scenario"] for row in documents["consent"]["records"]}, key=lambda value: int(value.rsplit("_", 1)[1]))
    scenario_by_rate = {int(value.rsplit("_", 1)[1]): value for value in saved_scenarios}
    scenario_rates = sorted(scenario_by_rate)
    rates = rates if rates is not None else [rate for rate in saved_config.get("consent_rates", [10, 20, 40, 60, 80, 100]) if rate in scenario_by_rate]
    if not rates:
        rates = [rate for rate in scenario_rates if rate > 0]
    if not rates or len(set(rates)) != len(rates) or any(not isinstance(rate, int) or rate < 1 or rate > 100 for rate in rates):
        raise ValueError("Displayed NC rates must be unique integers in [1,100]")
    candidates = sorted(documents["clustering"]["records"], key=lambda row: (row["method"], row["m"], row.get("p") or 0))
    methods = sorted({row["method"] for row in candidates})
    configured_methods = set(metadata["records"][0].get("configured_methods", methods))
    if set(methods) != configured_methods:
        _error(run_dir, "train_model", "clustering summaries do not match configured methods {}".format(sorted(configured_methods)))
    selected = {}
    for method in methods:
        selected[method] = _one(run_dir, "train_model", [row for row in candidates if row["method"] == method and row.get("selected") == 1], "persisted selected configuration for " + method)
    labels = dict(metadata.get("method_labels", {}), **METHOD_LABELS)
    def display(method):
        label = labels.get(method, method)
        return label + " (" + method + ")" if sum(labels.get(item, item) == label for item in methods) > 1 else label
    utilities = documents["utility"]["records"]
    classifiers = sorted({row["classifier"] for row in utilities})
    if classifier_filter:
        unknown = set(classifier_filter) - set(classifiers)
        if unknown:
            raise ValueError("Unknown classifier filter {}. Available: {}".format(sorted(unknown), classifiers))
        classifiers = [name for name in classifiers if name in classifier_filter]
    plans = []
    for classifier in classifiers:
        utility = [row for row in utilities if row["classifier"] == classifier]
        baseline = _one(run_dir, "classification_benchmark", [row for row in utility if row["scenario"] == "baseline" and row["method"] == "baseline" and row["configuration_id"] == "baseline"], "key=(run={}, classifier={}, method=baseline, configuration=baseline, scenario=baseline)".format(metadata["run_id"], classifier))
        for row in utility:
            _require(run_dir, "classification_benchmark", row, METRICS + ("dataset_id", "run_id", "recall_threshold", "status", "test_cohort_sha256", "test_labels_sha256"))
            if row["dataset_id"] != metadata["dataset_id"] or row["run_id"] != metadata["run_id"]:
                _error(run_dir, "classification_benchmark", "utility identity mismatch key=(dataset={}, run={}, method={}, configuration={}, classifier={}, scenario={})".format(row["dataset_id"], row["run_id"], row["method"], row["configuration_id"], classifier, row["scenario"]))
            if row["test_cohort_sha256"] != baseline["test_cohort_sha256"] or row["test_labels_sha256"] != baseline["test_labels_sha256"] or row["test_rows"] != baseline["test_rows"]:
                _error(run_dir, "classification_benchmark", "baseline and privacy rows do not share the same held-out cohort and labels")
        for candidate in candidates:
            for rate in scenario_rates:
                _one(run_dir, "classification_benchmark", [row for row in utility if row["method"] == candidate["method"] and row["configuration_id"] == candidate["configuration_id"] and row["scenario"] == scenario_by_rate[rate]], "key=(run={}, classifier={}, method={}, configuration={}, scenario=gdpr_{})".format(metadata["run_id"], classifier, candidate["method"], candidate["configuration_id"], rate))
        chosen = [baseline]
        for method in methods:
            configuration = selected[method]["configuration_id"]
            for rate in scenario_rates:
                chosen.append(_one(run_dir, "classification_benchmark", [row for row in utility if row["method"] == method and row["configuration_id"] == configuration and row["scenario"] == scenario_by_rate[rate]], "key=(run={}, classifier={}, method={}, configuration={}, scenario=gdpr_{})".format(metadata["run_id"], classifier, method, configuration, rate)))
        privacy = {row["configuration_id"]: row for row in documents["privacy"]["records"]}
        times = {(row["classifier"], row["configuration_id"], row["scenario"]): row for row in documents["scalability"]["records"]}
        representation = {(row["classifier"], row["configuration_id"], row["scenario"]): row for row in documents["representation"]["records"]}
        consent = {row["scenario"]: row for row in documents["consent"]["records"]}
        detail, rep_rows, privacy_rows, timing_rows, notes = [], [], [], [], []
        for row in chosen:
            is_baseline = row["scenario"] == "baseline"
            method = "baseline" if is_baseline else row["method"]
            config_id = row["configuration_id"]
            key = (classifier, config_id, row["scenario"])
            if key not in times:
                _error(run_dir, "classification_benchmark", "missing scoring timers for {}".format(key))
            timing = times[key]
            _require(run_dir, "classification_benchmark", timing, ("replacement_seconds", "classifier_score_seconds", "end_to_end_test_seconds"))
            sizes = {} if is_baseline else privacy.get(config_id, {})
            if not is_baseline and sizes.get("cluster_count") is None:
                _error(run_dir, "train_model", "missing fitted cluster-size summary for " + config_id)
            quality = {} if is_baseline else representation.get(key)
            if quality is None:
                _error(run_dir, "classification_benchmark", "missing representation result for {}".format(key))
            if not is_baseline:
                if row["scenario"] not in consent:
                    _error(run_dir, "split_dataset", "missing consent counts for " + row["scenario"])
                counts = consent[row["scenario"]]
                if counts["test_rows"] != row["test_rows"] or counts["nonconsenting_test_rows"] != row["nonconsenting_rows"]:
                    _error(run_dir, "classification_benchmark", "utility and consent populations do not match")
            row = dict(row)
            if row["status"] != "success":
                for metric in METRICS:
                    row[metric] = None
            record = dict(row, method_label="Baseline" if is_baseline else display(method),
                nc_percent=row["nominal_nc_percent"], mae=quality.get("pooled_mae"),
                mae_reason="unrestricted_baseline_no_replacement" if is_baseline else quality.get("reason"),
                cluster_count=sizes.get("cluster_count"), mean_cluster_size=sizes.get("mean_cluster_size"),
                minimum_cluster_size=sizes.get("minimum_cluster_size"), configured_minimum=sizes.get("configured_minimum"),
                cardinality_status=sizes.get("cardinality_status", "unrestricted_baseline_not_applicable"),
                end_to_end_test_seconds=timing.get("end_to_end_test_seconds"))
            detail.append(record)
            privacy_rows.append(dict(record, population=sizes.get("population", "unrestricted_baseline")))
            timing_rows.append(dict(record, **{name: timing.get(name) for name in ("replacement_seconds", "classifier_score_seconds", "classifier_fit_seconds", "restricted_feature_count", "fitted_cluster_model_count")}, cluster_fit_seconds=sizes.get("cluster_fit_seconds")))
            if not is_baseline:
                for feature in [dict(feature="pooled", mae=quality.get("pooled_mae"), partial_coverage_mae=quality.get("partial_coverage_mae"), eligible_cells=quality["eligible_cells"], covered_cells=quality["covered_cells"], status=quality["status"], units=quality["units"])] + quality["per_feature"]:
                    rep_rows.append(dict(record, **{name: value for name, value in feature.items()}))
            if row["status"] != "success":
                progress.logger.warning("Failed utility key=(run=%s, classifier=%s, method=%s, configuration=%s, scenario=%s): %s", metadata["run_id"], classifier, method, config_id, row["scenario"], row.get("failure_reason"))
                notes.append("Failed key=(run={}, classifier={}, method={}, configuration={}, scenario={}): {}".format(metadata["run_id"], classifier, method, config_id, row["scenario"], row.get("failure_reason")))
        selection_rows = []
        for row in candidates:
            selection_rows.append(dict(row, method_label=display(row["method"]), **row["metrics"]))
            if row.get("reason") or row.get("exclusions"):
                notes.append("Candidate {}: {} {}".format(row["configuration_id"], row.get("reason") or "", "; ".join(row.get("exclusions", []))))
        privacy_settings = metadata["records"][0].get("privacy", {})
        configured = ["{}_{}".format(privacy_settings.get("prefix", "gdpr"), value) for value in range(privacy_settings["start_percent"], privacy_settings["end_percent"] + 1, privacy_settings["step_percent"])]
        final_scenario = configured[-1]
        if final_scenario not in saved_scenarios:
            _error(run_dir, "classification_benchmark", "last configured scenario is not saved: " + final_scenario)
        if reference_scenario is not None and reference_scenario != final_scenario:
            raise ValueError("Overall comparison uses last configured scenario {}; requested {}".format(final_scenario, reference_scenario))
        overall = [detail[0]]
        for method in methods:
            key = "key=(dataset={}, run={}, classifier={}, method={}, configuration={}, scenario={})".format(metadata["dataset_id"], metadata["run_id"], classifier, method, selected[method]["configuration_id"], final_scenario)
            overall.append(_one(run_dir, "classification_benchmark", [row for row in detail if row["method"] == method and row["configuration_id"] == selected[method]["configuration_id"] and row["scenario"] == final_scenario], key))
        overall_plans = [("overall_comparison", overall, final_scenario)]
        sensitivity = [detail[0]] + [row for method in methods for rate in rates for row in detail[1:] if row["method"] == method and row["nc_percent"] == rate]
        for method in methods:
            if len([row for row in sensitivity[1:] if row["method"] == method]) != len(rates):
                _error(run_dir, "classification_benchmark", "missing requested display rates for " + method)
        common_caption = "Fixed-classifier evaluation with {} on the same held-out cohort. ".format(classifier)
        selection_notes = [row["selection_rule"] for row in candidates]
        common_notes = notes + ["-- denotes unavailable or inapplicable values. Baseline has no replacement MAE or aggregation statistics. Times are end-to-end test scoring seconds, excluding fitting and metrics."]
        compact = [("method_label", "Method"), ("ap", "AP"), ("f1", "F1"), ("mae", "MAE"), ("cluster_count", r"$|G|$"), ("mean_cluster_size", r"$\bar{k}$"), ("end_to_end_test_seconds", "Time (s)")]
        definitions = [
            ("clustering_selection", selection_rows, [("method_label", "Method"), ("m", "$m$"), ("p", "$p$"), ("silhouette", "Silhouette"), ("davies_bouldin", "DB"), ("calinski_harabasz", "CH"), ("selection_score", "Score"), ("selected", "Selected"), ("status", "Status")], "Clustering validation. All candidates are shown. Bold rows are saved winners under validation selection or explicit fixed configurations. Test utility is never used.", "tab:clustering_selection", True),
            ("predictive_utility", detail, [("method_label", "Method"), ("nc_percent", "NC"), ("roc_auc", "ROC AUC"), ("ap", "AP"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("accuracy", "Accuracy"), ("recall_threshold", "Threshold"), ("status", "Status")], common_caption + "All saved nominal non-consent rates are shown.", "tab:predictive_utility", False),
            ("representation_quality", rep_rows, [("method_label", "Method"), ("nc_percent", "NC"), ("feature", "Feature"), ("mae", "MAE"), ("partial_coverage_mae", "Partial MAE"), ("eligible_cells", "Eligible"), ("covered_cells", "Covered"), ("status", "Coverage")], "Representation error over restricted transactional cells in original feature units. Partial-coverage MAE is separate from complete-scenario MAE.", "tab:representation_quality", False),
            ("privacy_preservation", privacy_rows, [("method_label", "Method"), ("nc_percent", "NC"), ("cluster_count", r"$|G|$"), ("mean_cluster_size", r"$\bar{k}$"), ("minimum_cluster_size", "Minimum"), ("configured_minimum", "Required"), ("cardinality_status", "Cardinality")], "Fitted training-customer aggregation. The same fitted clusters are reused for every scenario; minimum size checks cardinality.", "tab:privacy_preservation", False),
            ("scalability", timing_rows, [("method_label", "Method"), ("nc_percent", "NC"), ("cluster_fit_seconds", "Cluster fit (s)"), ("replacement_seconds", "Replacement (s)"), ("classifier_score_seconds", "Classifier (s)"), ("end_to_end_test_seconds", "End-to-end (s)"), ("test_rows", "Rows"), ("status", "Status")], common_caption + "Separate fitted-cluster, replacement and classifier scoring times.", "tab:scalability", False),

            ("consent_sensitivity", sensitivity, compact[:1] + [("nc_percent", "NC")] + compact[1:], common_caption + "Nominal non-consent rates are shown; the unrestricted baseline appears once at 0 percent.", "tab:consent_analysis", False),
        ]
        for name, overall, scenario in overall_plans:
            columns = [("method_label", "Method"), ("roc_auc", "ROC AUC"), ("f1", "F1"), ("ap", "AP"), ("recall", "Recall"), ("nc_percent", r"NC (\%)"), ("mae", "MAE"), ("cluster_count", r"$|G|$"), ("mean_cluster_size", "Average Cluster Size"), ("end_to_end_test_seconds", "Time (s)")]
            caption = common_caption + "Saved winning configurations at the last configured GDPR scenario {}. No scenario or configuration is selected using held-out utility.".format(scenario)
            definitions.append((name, overall, columns, caption, "tab:" + name, False))
        for name, records, columns, caption, label, bold in definitions:
            frame = pd.DataFrame(records)
            frame["method_id"] = frame["method"]
            if name.startswith("overall_comparison"):
                visible = [key for key, _ in columns]
                frame = frame[visible + [key for key in frame if key not in visible]]
            if name == "clustering_selection":
                frame["selected"] = frame["selected"].astype("int64")
            plans.append((classifier, name, frame, _latex(frame, columns, caption, label, common_notes + (selection_notes if name == "clustering_selection" else []), bold)))
    return plans, dict(reference_scenario=final_scenario, overall_scenario=final_scenario, overall_mode="last_configured_scenario", method_labels=labels, overall_tables=[name for _, name, _, _ in plans if name.startswith("overall_comparison")], displayed_rates=rates, classifiers=classifiers, source="versioned persisted JSON summaries only", run_id=metadata["run_id"], dataset_id=metadata["dataset_id"])


OVERALL_COLUMNS = [("method_label", "Method"), ("roc_auc", "ROC AUC"), ("f1", "F1"),
    ("ap", "AP"), ("recall", "Recall"), ("nc_percent", "NC (%)"), ("mae", "MAE"), ("cluster_count", r"\|G\|"),
    ("mean_cluster_size", "Average Cluster Size"), ("end_to_end_test_seconds", "Time (s)")]



def _clean_overall(folder):
    """Remove only obsolete files generated by earlier overall exporters."""
    if not folder.exists():
        return
    for path in folder.iterdir():
        if path.is_file() and (path.name.startswith("overall_comparison") or path.name.startswith("journal_overall_comparison")) and path.name not in {"overall_comparison.parquet", "overall_comparison.txt"}:
            path.unlink()


def _write_overall_plans(run_dir, plans, manifest):
    root = Path(run_dir) / "tables"
    for classifier, name, frame, latex in plans:
        if name != "overall_comparison":
            continue
        folder = root if len(manifest["classifiers"]) == 1 else root / classifier
        folder.mkdir(parents=True, exist_ok=True)
        _clean_overall(folder)
        frame.to_parquet(folder / "overall_comparison.parquet", index=False)
        (folder / "overall_comparison.txt").write_text(latex)
        progress.log("Saved overall comparison Parquet and LaTeX | %s", folder)
    _clean_overall(root)
    for folder in root.iterdir():
        if folder.is_dir():
            _clean_overall(folder)
            if len(manifest["classifiers"]) == 1 and folder.name in manifest["classifiers"]:
                for name in ("overall_comparison.parquet", "overall_comparison.txt"):
                    (folder / name).unlink(missing_ok=True)


def refresh_overall(run_dir, classifier_filter=None, reference_scenario=None):
    plans, manifest = build_tables(run_dir, classifier_filter, reference_scenario)
    _write_overall_plans(run_dir, plans, manifest)
    return "tables/overall_comparison.parquet"


def export(run_dir, classifier_filter=None, reference_scenario=None, rates=None, output_dir=None):
    with progress.operation("Build paper tables from JSON summaries | run=" + str(run_dir)):
        plans, manifest = build_tables(run_dir, classifier_filter, reference_scenario, rates)
    destination = Path(output_dir) if output_dir else Path(run_dir) / "paper"
    for classifier, name, frame, latex in plans:
        safe = classifier if classifier.replace("_", "").replace("-", "").isalnum() else hashlib.sha256(classifier.encode()).hexdigest()[:16]
        folder = destination / safe
        folder.mkdir(parents=True, exist_ok=True)
        _clean_overall(folder)
        with progress.operation("Write table " + name):
            frame.to_parquet(folder / (name + ".parquet"), index=False)
            progress.log("Saved Parquet | %s", folder / (name + ".parquet"))
            (folder / (name + ".txt")).write_text(latex)
            progress.log("Saved LaTeX | %s", folder / (name + ".txt"))
    if output_dir is None:
        _write_overall_plans(run_dir, plans, manifest)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "export_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export paper tables from persisted JSON summaries only")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--classifier", action="append", help="Optional classifier filter; repeat to select multiple")
    parser.add_argument("--scenario", "--reference-scenario", dest="reference_scenario", help="Optional validation of the final scenario; overall always uses the last configured GDPR scenario")
    parser.add_argument("--rates", type=int, nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    progress.configure()
    progress.log("# Results | paper export run=%s", args.run_dir)
    try:
        with progress.operation("Paper export | run=" + str(args.run_dir)):
            output = export(args.run_dir, args.classifier, args.reference_scenario, args.rates, args.output_dir)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

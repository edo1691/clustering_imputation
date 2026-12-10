"""Command-line entry point for full and individual workflow stages."""

import argparse
import json
import sys
from typing import Optional, Sequence

from .config import PIPELINE_STEPS, load_config
from . import pipeline, stages, progress
import time


_STAGE_FUNCTIONS = {
    "generate_dataset": stages.generate_dataset,
    "split_dataset": stages.split_dataset,
    "fit_preprocessor": stages.fit_preprocessor,
    "train_model": stages.train_model,
    "build_prototypes": stages.build_prototypes,
    "transform_test": stages.transform_test,
    "evaluate": stages.evaluate,
    "classification_benchmark": stages.classification_benchmark,
    "refresh_classification_results": stages.refresh_classification_results,
    "migrate_results": stages.migrate_results,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare synthetic or CSV data and build constrained cluster representations."
    )
    parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    parser.add_argument("--step", choices=tuple(_STAGE_FUNCTIONS), help="Run one stage only.")
    parser.add_argument("--dataset", choices=("synthetic", "csv"), help="Override the configured dataset source.")
    parser.add_argument("--csv", help="CSV path relative to the current directory; implies --dataset csv.")
    parser.add_argument("--run-name", help="Override output.run_name.")
    args = parser.parse_args(argv)
    progress.configure()
    started = time.perf_counter()
    progress.log("START configuration loading")
    try:
        config = load_config(args.config, dataset_source=args.dataset, csv_path=args.csv, run_name=args.run_name)
        progress.log("Dataset=%s | run=%s", config["dataset"].get("path") or "synthetic", config["output"]["run_name"])
        progress.log("DONE configuration loading | elapsed %.2fs", time.perf_counter()-started)
        results = (
            [_STAGE_FUNCTIONS[args.step](config)]
            if args.step
            else pipeline.run(config)
        )
        progress.log("# Results")
        for result in results:
            print(
                json.dumps(
                    {"stage": result.stage, "summary": result.summary},
                    sort_keys=True,
                    default=str,
                ),
                flush=True,
            )
        progress.log("Completed pipeline | total runtime %.2fs | results=%s", time.perf_counter()-started, config.artifact_dir / "results/v1")
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError, TypeError, OSError) as exc:
        progress.logger.error("FAILED run=%s | elapsed %.2fs | %s", args.run_name or args.config, time.perf_counter()-started, exc)
        if "config" in locals():
            progress.log("Pipeline failed | total runtime %.2fs | results=%s", time.perf_counter()-started, config.artifact_dir / "results/v1")
        return 1
    return 0

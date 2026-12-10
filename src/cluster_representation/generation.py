"""Dataset generation and CSV ingestion through the shared data stage."""

from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd

from .randomness import generator
from .datasets import load_csv_features


def generate_features(config: Mapping[str, Any]) -> pd.DataFrame:
    """Generate an ID column and independent features from their configured distributions.

    Normal uses mean/std; uniform uses inclusive-low/exclusive-high bounds;
    exponential uses scale; Poisson uses lambda; binomial uses trials n and
    success probability p; lognormal uses the mean and sigma of the underlying
    normal distribution.
    """
    dataset = config["dataset"]
    if dataset.get("source", "synthetic") == "csv":
        features, metadata = load_csv_features(dataset["path"], dataset["id_column"], dataset["delimiter"], target_column=config["classification"]["target_column"] if config.get("classification", {}).get("enabled") else None)
        if metadata["sha256"] != dataset["sha256"]:
            raise ValueError("CSV changed after configuration loading; reload the configuration before running")
        if list(features.columns[1:]) != [feature["name"] for feature in config["features"]]:
            raise ValueError("CSV features no longer match the configured feature order")
        return features
    n_rows = int(dataset["n_rows"])
    result: Dict[str, Any] = {
        dataset["id_column"]: np.arange(1, n_rows + 1, dtype=np.int64)
    }
    for feature in config["features"]:
        params = feature["parameters"]
        rng = generator(dataset["seed"], "feature:" + feature["name"])
        distribution = feature["distribution"]
        if distribution == "normal":
            values = rng.normal(params["mean"], params["std"], n_rows)
        elif distribution == "uniform":
            values = rng.uniform(params["low"], params["high"], n_rows)
        elif distribution == "exponential":
            values = rng.exponential(params["scale"], n_rows)
        elif distribution == "poisson":
            values = rng.poisson(params["lam"], n_rows)
        elif distribution == "binomial":
            values = rng.binomial(params["n"], params["p"], n_rows)
        elif distribution == "lognormal":
            values = rng.lognormal(params["mean"], params["sigma"], n_rows)
        else:
            raise ValueError("Unsupported distribution: {}".format(distribution))
        result[feature["name"]] = values
    return pd.DataFrame(result)

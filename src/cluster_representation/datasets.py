"""CSV ingestion with stable row identities and a reproducible feature schema."""

import csv
import hashlib
import io
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


FEATURE_PREFIXES = ("pay_amt", "bill_")


def load_csv_table(path, id_column: str, delimiter: Optional[str] = None) -> Tuple[pd.DataFrame, dict]:
    source = Path(path)
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise ValueError("Cannot read CSV {}: {}".format(source, exc)) from exc
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 encoding: {}".format(source)) from exc
    if not text.strip():
        raise ValueError("CSV contains no records: {}".format(source))
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
        except csv.Error:
            try:
                delimiter = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t|").delimiter
            except csv.Error as exc:
                raise ValueError("Cannot detect CSV delimiter; set dataset.delimiter explicitly") from exc
    try:
        header = next(csv.reader(io.StringIO(text), delimiter=delimiter))
        if len(set(header)) != len(header):
            raise ValueError("CSV contains duplicate column names")
        frame = pd.read_csv(io.StringIO(text), sep=delimiter, dtype={id_column: "object"})
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise ValueError("Cannot parse CSV {}: {}".format(source, exc)) from exc
    if len(frame) < 2:
        raise ValueError("CSV must contain at least two records")
    valid_ids = id_column in frame and not frame[id_column].isna().any() and not frame[id_column].duplicated().any()
    if valid_ids:
        ids = frame[id_column].to_numpy(copy=True)
        id_policy = "preserved_csv_ids_as_text"
    else:
        ids = np.arange(1, len(frame) + 1, dtype=np.int64)
        id_policy = "generated_file_order" if id_column not in frame else "regenerated_invalid_csv_ids_in_file_order"
    frame[id_column] = ids
    return frame, {
        "path": str(source.resolve()),
        "sha256": hashlib.sha256(data).hexdigest(),
        "delimiter": delimiter,
        "n_rows": len(frame),
        "id_policy": id_policy,
    }


def load_csv_features(path, id_column: str, delimiter: Optional[str] = None, target_column=None) -> Tuple[pd.DataFrame, dict]:
    frame, metadata = load_csv_table(path, id_column, delimiter)
    excluded = {target_column} if target_column else set()
    if target_column:
        binary_target(frame, target_column)
    features = [name for name in frame.columns if name != id_column and name not in excluded and name.casefold().startswith(FEATURE_PREFIXES)]
    if not features:
        raise ValueError("CSV has no model features; expected names starting with pay_amt or bill_ (case-insensitive)")
    selected = frame[features].copy()
    for name in features:
        try:
            selected[name] = pd.to_numeric(selected[name], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError("Selected CSV feature {!r} must be numeric".format(name)) from exc
    if np.isinf(selected.to_numpy(dtype=float)).any():
        raise ValueError("Selected CSV features must not contain infinite values")
    selected.insert(0, id_column, frame[id_column].to_numpy(copy=True))
    metadata["feature_order"] = features
    return selected, metadata


def binary_target(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        raise ValueError("CSV classification target {!r} was not found; configure classification.target_column".format(name))
    try:
        labels = pd.to_numeric(frame[name], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Classification target {!r} must contain binary 0/1 labels".format(name)) from exc
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Classification target {!r} must contain non-null binary 0/1 labels".format(name))
    return labels.astype(np.int8)

# File: decisions/payment_encoding.py
# Purpose: Turns payment rows into the frozen payment-model feature matrix on the decision side.
"""
WHAT:
    Builds the float32 feature matrix that the payment model `mule_payment_xgb` reads, with one
    column per feature in the frozen order stored in `config/mule_payment_feature_order.yaml`.

WHY:
    Level 19 decides payments inside the decision path, and the decision package may not import the
    evaluation package (`core/truth_import_check.py` enforces that). This encoder used to be training
    code in `evaluation/payment_model.py`. The decision path needs exactly the same projection, so it
    lives here now and `evaluation/payment_model.py` imports it back, which keeps every existing
    caller unchanged.

TERM: frozen encoding: the sorted list of values each categorical feature took in the training rows.
      A category that never appeared in training has no code, so it is refused by name instead of
      being given a number that would look like a real observation.
TERM: NaN: a missing number. XGBoost and its ONNX export read NaN as "this value was not observed",
      which is deliberately not the same as a zero.

How to read this file
    build_matrix walks the frozen feature order column by column and writes each column into the
    matrix: categorical columns through their frozen code table, every other column as a float.
    load_payment_feature_order reads that frozen order from its config file and proves its sha256 is
    the recorded one, so the scorer can never run on a different feature order than the model saw.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import yaml

__all__ = ["build_matrix", "feature_list_sha256", "load_payment_feature_order"]


def build_matrix(
    table: pa.Table,
    features: Sequence[str],
    categorical_encodings: Mapping[str, Sequence[str]],
) -> np.ndarray:
    """
    WHAT: Builds the float32 feature matrix in the frozen feature order.

    WHY: XGBoost treats NaN as missing, so a missing value stays NaN rather than being imputed to a
    number that claims to be observed.

    Args:
        table: One payment (or a batch of payments) as columns named like the model features.
        features: The frozen feature names, in the order the model was trained on.
        categorical_encodings: For each categorical feature, its frozen sorted list of allowed values.

    Returns:
        An array of shape (rows in `table`, len(`features`)), dtype float32.

    Key steps:
        1. Turn each frozen categorical list into a value -> code table.
        2. For a categorical feature, write the code of each value; a missing value stays NaN.
        3. For every other feature, cast the column to float64 and then to float32.
        4. Return the matrix in `features` order.

    Raises:
        ValueError: If a value of a categorical feature is not in the frozen encoding.
    """
    row_count = table.num_rows
    matrix = np.empty((row_count, len(features)), dtype=np.float32)
    encodings = {
        name: {value: code for code, value in enumerate(values)} for name, values in categorical_encodings.items()
    }
    for column_index, name in enumerate(features):
        if name in encodings:
            mapping = encodings[name]
            encoded = np.full(row_count, np.nan, dtype=np.float64)
            for row_index, value in enumerate(table[name].to_pylist()):
                if value is None:
                    continue
                code = mapping.get(str(value))
                if code is None:
                    raise ValueError(f"categorical value {value!r} in {name!r} is not in the frozen encoding")
                encoded[row_index] = code
            matrix[:, column_index] = encoded.astype(np.float32)
            continue
        values = table[name].cast(pa.float64()).to_numpy(zero_copy_only=False)
        matrix[:, column_index] = values.astype(np.float32)
    return matrix


def feature_list_sha256(features: Sequence[str]) -> str:
    """
    WHAT: Returns the sha256 hex digest of the newline-joined feature names.

    WHY: This is the same fingerprint rule the account model uses, so one way of naming an order is
    used across the project and a recorded sha can be compared by anyone.

    Args:
        features: The feature names, in order.

    Returns:
        The 64-character lowercase hex digest of the UTF-8 names joined by newlines.
    """
    return hashlib.sha256("\n".join(features).encode("utf-8")).hexdigest()


def load_payment_feature_order(feature_order_path: Path) -> dict[str, Any]:
    """
    WHAT: Loads the frozen payment-model feature order and proves its sha256 is the recorded one.

    WHY: The payment model was trained on one exact column order. A config file that was edited after
    the model was frozen would feed the model the wrong number in the wrong column, which produces
    scores that look plausible and mean nothing, so the mismatch must stop the caller here.

    Args:
        feature_order_path: Path of the frozen feature order file.

    Returns:
        The parsed file: `features`, `categorical_encodings` and the recorded `feature_sha256`.

    Raises:
        ValueError: If the file is malformed, its feature list is empty or repeats a name, or its
            sha256 disagrees with the list.
    """
    payload = yaml.safe_load(feature_order_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{feature_order_path} is not a mapping")
    features = payload.get("features")
    recorded = payload.get("feature_sha256")
    if not isinstance(features, list) or not features or not all(isinstance(f, str) for f in features):
        raise ValueError(f"{feature_order_path} holds no feature list")
    if len(features) != len(set(features)):
        raise ValueError(f"{feature_order_path} repeats a feature name")
    if not isinstance(recorded, str) or recorded != feature_list_sha256(features):
        raise ValueError(f"{feature_order_path} feature sha256 does not match its feature list")
    encodings = payload.get("categorical_encodings")
    if not isinstance(encodings, dict):
        raise ValueError(f"{feature_order_path} holds no categorical encodings")
    return payload

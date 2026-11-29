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
    build_matrix is the one public function. It walks the frozen feature order column by column and
    writes each column into the matrix: categorical columns through their frozen code table, every
    other column as a float.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pyarrow as pa

__all__ = ["build_matrix"]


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

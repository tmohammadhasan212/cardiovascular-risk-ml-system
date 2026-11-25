"""Shared validation for original UCI disease-stage labels."""

import pandas as pd


def validate_target(values: pd.Series) -> pd.Series:
    """Fail before binarization on missing, fractional, or unknown stage labels."""
    numeric = pd.to_numeric(values, errors="coerce")
    if not numeric.isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Target must contain only nonmissing UCI stages 0, 1, 2, 3, 4")
    return numeric.astype(int)

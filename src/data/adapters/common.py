from __future__ import annotations

import numpy as np
import pandas as pd


def calendar_features(index: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    values = np.column_stack([index.hour, index.dayofweek, index.month,
                              (index.dayofweek >= 5).astype(np.int8)]).astype(np.float32)
    return values, ["hour", "day_of_week", "month", "is_weekend"]


def chronological_boundaries(length: int, train_ratio: float = 0.8, val_ratio: float = 0.1) -> dict[str, int]:
    if length < 3:
        raise ValueError("at least three timestamps are required")
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("invalid chronological split ratios")
    return {"train_end": int(length * train_ratio),
            "validation_end": int(length * (train_ratio + val_ratio)), "total": length}


def train_only_standardize(values: np.ndarray, train_end: int):
    mean = np.nanmean(values[:train_end], axis=0)
    scale = np.nanstd(values[:train_end], axis=0)
    scale[scale == 0] = 1.0
    return ((values - mean) / scale).astype(np.float32), {"mean": mean, "scale": scale}


def safe_time_fill(frame: pd.DataFrame, limit: int = 4):
    """Forward-fill only; never back-fill future observations into the past."""
    observed = frame.notna()
    return frame.ffill(limit=limit), observed

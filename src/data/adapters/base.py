from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    dataset_id: str
    timestamps: pd.DatetimeIndex
    load: np.ndarray
    node_ids: list[str]
    exogenous: np.ndarray | None = None
    exogenous_names: list[str] | None = None
    observed_mask: np.ndarray | None = None
    node_metadata: pd.DataFrame | None = None
    adjacency: np.ndarray | None = None

    def validate(self) -> None:
        if self.load.ndim != 2:
            raise ValueError("load must have shape [time, node]")
        if len(self.timestamps) != self.load.shape[0]:
            raise ValueError("timestamp and load lengths differ")
        if len(self.node_ids) != self.load.shape[1]:
            raise ValueError("node_ids and load width differ")
        if not self.timestamps.is_monotonic_increasing or self.timestamps.has_duplicates:
            raise ValueError("timestamps must be sorted and unique")
        if self.observed_mask is not None and self.observed_mask.shape != self.load.shape:
            raise ValueError("observed_mask must match load")
        if self.exogenous is not None and self.exogenous.shape[0] != self.load.shape[0]:
            raise ValueError("exogenous and load lengths differ")


class DatasetAdapter(ABC):
    dataset_id: str

    def __init__(self, source_dir: str | Path, options: dict[str, Any] | None = None):
        self.source_dir = Path(source_dir)
        self.options = options or {}

    @abstractmethod
    def required_files(self) -> list[str]:
        pass

    def check_source(self) -> list[str]:
        return [pattern for pattern in self.required_files() if not any(self.source_dir.glob(pattern))]

    @abstractmethod
    def load(self, sample_rows: int | None = None) -> DatasetBundle:
        pass

    def smoke_test(self, sample_rows: int = 2048) -> DatasetBundle:
        missing = self.check_source()
        if missing:
            raise FileNotFoundError(f"{self.dataset_id}: missing {missing} in {self.source_dir}")
        bundle = self.load(sample_rows=sample_rows)
        bundle.validate()
        if bundle.load.shape[0] < 2 or bundle.load.shape[1] < 1:
            raise ValueError(f"{self.dataset_id}: insufficient canonical data")
        return bundle

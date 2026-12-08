"""Immutable records shared by the agent and the frozen forecast adapter."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timedelta
from enum import Enum
from hashlib import sha256
import json
import math
from numbers import Integral


BDG2_TEMPERATURE_FIELD = "airTemperature"
BDG2_TEMPERATURE_UNIT = "degC"
BDG2_TEMPERATURE_COLUMNS = tuple(range(45, 50))
BDG2_TEMPERATURE_PATHS = ("VIM.exogenous", "MVCM", "MSLLM")


class EvidenceKind(str, Enum):
    ORIGINAL = "original"
    RETRIEVED = "retrieved"
    ESTIMATE = "estimate"


class InputStatus(str, Enum):
    ORIGINAL = "original"
    RETRIEVED = "retrieved"
    ESTIMATE = "estimate"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"


def payload(value):
    """Project an audit record into JSON-compatible data without object-specific codecs."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return {item.name: payload(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {k: payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [payload(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": str(value)}
    return value


def fingerprint(value) -> str:
    encoded = json.dumps(payload(value), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def same_clock(left: datetime, right: datetime) -> bool:
    """Allow the dataset's naive clock or aware timestamps, consistently within a case."""
    return (left.utcoffset() is None) == (right.utcoffset() is None)


@dataclass(frozen=True)
class Interval:
    """Half-open observation interval in the dataset clock."""

    start: datetime
    end: datetime

    def __post_init__(self):
        if not same_clock(self.start, self.end) or self.start >= self.end:
            raise ValueError("observation interval requires increasing endpoints on the same clock")


@dataclass(frozen=True)
class FieldKey:
    entity_id: str
    site_id: str
    field: str
    interval: Interval
    unit: str

    def __post_init__(self):
        if not all((self.entity_id, self.site_id, self.field, self.unit)):
            raise ValueError("entity, site, field and unit are required")


@dataclass(frozen=True)
class FieldMapping:
    key: FieldKey
    rows: tuple[int, ...]
    input_name: str
    columns: tuple[int, ...]
    paths: tuple[str, ...]
    encoding_version: str

    def __post_init__(self):
        for name in ("rows", "columns"):
            indices = tuple(getattr(self, name))
            if any(not isinstance(index, Integral) or isinstance(index, bool) for index in indices):
                raise ValueError("mapped positions must be integer indices")
            object.__setattr__(self, name, tuple(map(int, indices)))
        object.__setattr__(self, "paths", tuple(self.paths))
        for indices in (self.rows, self.columns):
            if not indices or min(indices) < 0 or tuple(sorted(set(indices))) != indices:
                raise ValueError("mapped rows and columns must be nonempty increasing index sets")
        if not self.input_name or not self.paths or not self.encoding_version:
            raise ValueError("mapping requires an input, computation paths and encoder version")


@dataclass(frozen=True)
class Provenance:
    source_id: str
    source_version: str
    record_id: str
    availability_basis: str

    def __post_init__(self):
        if not all((self.source_id, self.source_version, self.record_id, self.availability_basis)):
            raise ValueError("provenance requires source, version, record ID and availability basis")


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    key: FieldKey
    values: tuple[float, ...]
    available_at: datetime
    provenance: Provenance
    kind: EvidenceKind
    acquired_at: datetime | None = None
    derived_from: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(float(value) for value in self.values))
        object.__setattr__(self, "kind", EvidenceKind(self.kind))
        object.__setattr__(self, "derived_from", tuple(self.derived_from))
        if not self.evidence_id:
            raise ValueError("evidence requires an ID")


@dataclass(frozen=True)
class InputSlot:
    mapping: FieldMapping
    original: Evidence | None = None
    fallback: Evidence | None = None
    priority: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.priority):
            raise ValueError("input priority must be finite")


@dataclass(frozen=True)
class ReplayCase:
    case_id: str
    dataset: str
    origin: datetime
    horizon: int
    slots: tuple[InputSlot, ...]
    input_version: str
    scenario: str = ""
    history: Interval | None = None
    priority_version: str = "unranked"

    def __post_init__(self):
        object.__setattr__(self, "slots", tuple(self.slots))
        if not all((self.case_id, self.dataset, self.input_version, self.priority_version)) or self.horizon < 1:
            raise ValueError("case requires identifiers, versions and a positive forecast horizon")
        if self.history is not None and self.history.end != self.origin:
            raise ValueError("history must end at the forecast origin")
        occupied = set()
        for slot in self.slots:
            mapping = slot.mapping
            interval = mapping.key.interval
            if not same_clock(interval.end, self.origin) or interval.end > self.origin:
                raise ValueError("mapped historical input extends past the forecast origin")
            if self.history is not None and interval.start < self.history.start:
                raise ValueError("mapped historical input starts before the model history")
            if self.dataset == "bdg2" and mapping.key.field == BDG2_TEMPERATURE_FIELD:
                self._validate_bdg2_mapping(mapping)
            cells = {(mapping.input_name, row, column) for row in mapping.rows for column in mapping.columns}
            if cells & occupied:
                raise ValueError("two slots cannot write the same model input position")
            occupied.update(cells)

    def _validate_bdg2_mapping(self, mapping: FieldMapping) -> None:
        if mapping.key.unit != BDG2_TEMPERATURE_UNIT or mapping.input_name != "exog":
            raise ValueError("BDG2 airTemperature maps degrees Celsius into historical exog")
        if mapping.columns != BDG2_TEMPERATURE_COLUMNS or mapping.paths != BDG2_TEMPERATURE_PATHS:
            raise ValueError("BDG2 airTemperature must use its five weather bins and exogenous paths")
        step = timedelta(hours=1)
        interval = mapping.key.interval
        if interval.end - interval.start != len(mapping.rows) * step:
            raise ValueError("BDG2 airTemperature requires one observed value per hour")
        if mapping.rows != tuple(range(mapping.rows[0], mapping.rows[0] + len(mapping.rows))):
            raise ValueError("BDG2 temperature interval must map to consecutive history rows")
        if self.history is not None and self.history.start + mapping.rows[0] * step != interval.start:
            raise ValueError("BDG2 airTemperature observation times do not match the model rows")


@dataclass(frozen=True)
class ModelVersion:
    checkpoint: str
    code: str
    config: str
    preprocessing: str
    semantic_cache: str
    graph_cache: str

    def __post_init__(self):
        if not all(getattr(self, item.name) for item in fields(self)):
            raise ValueError("all model and cache versions must be declared")


@dataclass(frozen=True)
class ForecastOutput:
    point: tuple[float, ...]
    quantiles: tuple[tuple[float, ...], ...] = ()
    quantile_levels: tuple[float, ...] = ()
    unit: str = ""

    def __post_init__(self):
        point = tuple(float(value) for value in self.point)
        quantiles = tuple(tuple(float(value) for value in row) for row in self.quantiles)
        levels = tuple(float(level) for level in self.quantile_levels)
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(self, "quantile_levels", levels)
        if not point or not all(map(math.isfinite, point)):
            raise ValueError("point forecast must be finite and nonempty")
        if tuple(sorted(set(levels))) != levels or any(not 0 < level < 1 for level in levels):
            raise ValueError("quantile levels must be increasing and lie within (0, 1)")
        if bool(quantiles) != bool(levels) or (quantiles and len(quantiles) != len(point)):
            raise ValueError("quantile forecast must have the point horizon and declared levels")
        for row in quantiles:
            if len(row) != len(levels) or not all(map(math.isfinite, row)) or tuple(sorted(row)) != row:
                raise ValueError("quantiles must be finite and noncrossing at each horizon step")


@dataclass(frozen=True)
class ResolvedInput:
    mapping: FieldMapping
    status: InputStatus
    evidence: Evidence | None = None


@dataclass(frozen=True)
class Snapshot:
    case_id: str
    dataset: str
    origin: datetime
    horizon: int
    input_version: str
    model_version: ModelVersion
    inputs: tuple[ResolvedInput, ...]
    case_version: str
    variant: str = "forecast"

    @property
    def snapshot_id(self) -> str:
        return fingerprint(self)


@dataclass(frozen=True)
class Budget:
    max_tool_calls: int = 3
    max_planner_calls: int = 3
    max_diagnostic_calls: int = 2
    max_seconds: float | None = None
    max_idle_steps: int = 2

    def __post_init__(self):
        limits = (self.max_tool_calls, self.max_planner_calls, self.max_diagnostic_calls)
        if (any(type(limit) is not int or limit < 0 for limit in limits) or
                type(self.max_idle_steps) is not int or self.max_idle_steps < 1):
            raise ValueError("budgets require nonnegative integer limits and positive idle steps")
        if self.max_seconds is not None and (not math.isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError("wall-time budget must be finite and positive")

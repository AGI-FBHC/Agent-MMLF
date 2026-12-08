"""Run matched evidence-acquisition policies and replay their forecast audit logs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from time import monotonic

from .contracts import (
    BDG2_TEMPERATURE_FIELD, Budget, Evidence, EvidenceKind, FieldKey, ForecastOutput,
    InputStatus, ModelVersion, ReplayCase, ResolvedInput, Snapshot, fingerprint, payload, same_clock,
)


ACQUISITION_CONDITIONS = ("C0", "C1", "C2", "C3", "C4")
RULE_FEEDBACK_CONDITION = "C5"
SOURCE_FEEDBACK_CONDITION = "C6"
AUDIT_VERSION = 1
Forecast = Callable[[Snapshot], ForecastOutput]


class EvidenceStore:
    """Versioned source records and the shared lookup port for all policies."""

    def __init__(self, records=(), source_order=None, *, source_priorities=None, lookup=None):
        self._records = {}
        self._by_interval = {}
        for record in records:
            previous = self._records.get(record.evidence_id)
            if previous is not None:
                if previous != record:
                    raise ValueError(f"different source records share ID {record.evidence_id!r}")
                continue
            self._records[record.evidence_id] = record
            index = (record.provenance.source_id, record.key.field, record.key.interval)
            self._by_interval.setdefault(index, []).append(record)
        known = tuple(dict.fromkeys(record.provenance.source_id for record in self._records.values()))
        order = known if source_order is None else tuple(source_order)
        if len(set(order)) != len(order) or set(known) - set(order):
            raise ValueError("source catalog must list each registered source once")
        ranks = dict(source_priorities or {})
        if set(ranks) - set(order) or any(type(rank) is not int for rank in ranks.values()):
            raise ValueError("source priorities must be integer ranks for catalog sources")
        self._ranks = ranks
        self.source_order = tuple(sorted(order, key=self.rank))
        self._lookup = lookup
        self.version = fingerprint((self.source_order, ranks, self._records))

    def rank(self, source_id: str) -> int:
        return self._ranks.get(source_id, 0)

    def lookup(self, key: FieldKey, source_id: str) -> tuple[Evidence, ...]:
        if self._lookup is not None:
            return tuple(self._lookup(key, source_id))
        records = self._by_interval.get((source_id, key.field, key.interval), ())
        return tuple(record for record in records if (
            record.key.entity_id == key.entity_id or record.key.site_id == key.site_id
        ))

    def authentic(self, record: Evidence) -> bool:
        return self._records.get(record.evidence_id) == record


@dataclass(frozen=True)
class Proposal:
    action: str
    slot: int | None = None
    source: str | None = None
    reason: str = ""

    @classmethod
    def parse(cls, value) -> Proposal:
        if isinstance(value, cls):
            value = payload(value)
        if not isinstance(value, Mapping) or set(value) - {"action", "slot", "source", "reason"}:
            raise ValueError("expected a structured action with only action, slot, source and reason")
        proposal = cls(**value) if "action" in value else cls("")
        if proposal.action not in ("lookup", "estimate", "stop"):
            raise ValueError("unrecognized action")
        if not isinstance(proposal.reason, str) or len(proposal.reason) > 400:
            raise ValueError("action reason must be text of at most 400 characters")
        if proposal.action == "stop" and proposal.slot is not None:
            raise ValueError("stop takes no slot")
        if proposal.action != "stop" and type(proposal.slot) is not int:
            raise ValueError("lookup and estimate require an integer slot")
        if proposal.action == "lookup" and (not isinstance(proposal.source, str) or not proposal.source):
            raise ValueError("lookup requires a source ID")
        if proposal.action != "lookup" and proposal.source is not None:
            raise ValueError("only lookup takes a source ID")
        return proposal


@dataclass(frozen=True)
class EvidenceCheck:
    evidence_id: str
    code: str
    source: str | None = None
    available_at: datetime | None = None
    key: FieldKey | None = None


@dataclass(frozen=True)
class ActionLog:
    proposal: Proposal | None
    outcome: str
    checks: tuple[EvidenceCheck, ...] = ()
    raw: str = ""


@dataclass(frozen=True)
class Feedback:
    action: str | None
    slot: int | None
    source: str | None
    outcome: str
    checks: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlannerSlot:
    slot: int
    key: FieldKey
    status: InputStatus
    priority: float
    has_estimate: bool


@dataclass(frozen=True)
class PlannerView:
    condition: str
    case_id: str
    dataset: str
    origin: datetime
    slots: tuple[PlannerSlot, ...]
    sources: tuple[str, ...]
    priority_version: str
    feedback: tuple[Feedback, ...]
    remaining_tool_calls: int
    remaining_planner_calls: int
    stage: str = "acquire"

    def as_dict(self) -> dict:
        return payload(self)


@dataclass(frozen=True)
class Cost:
    tool_calls: int
    planner_calls: int
    diagnostic_calls: int
    model_forwards: int
    elapsed_seconds: float


@dataclass(frozen=True)
class RunResult:
    condition: str
    planner_id: str
    source_version: str
    snapshot: Snapshot
    output: ForecastOutput
    trace: tuple[ActionLog, ...]
    cost: Cost
    stop_reason: str
    budget: Budget
    audit_version: int = AUDIT_VERSION

    @property
    def forecast_id(self) -> str:
        return fingerprint((self.snapshot.snapshot_id, self.output))

    def to_dict(self) -> dict:
        return dict(payload(self), forecast_id=self.forecast_id, snapshot_id=self.snapshot.snapshot_id)


def evidence_error(record: Evidence, key: FieldKey, rows: int, origin: datetime, kind: EvidenceKind) -> str | None:
    for attribute in ("entity_id", "site_id", "field", "interval", "unit"):
        if getattr(record.key, attribute) != getattr(key, attribute):
            return f"wrong_{attribute}"
    if not same_clock(record.available_at, origin):
        return "wrong_clock"
    if record.available_at > origin or key.interval.end > origin:
        return "after_origin"
    if record.kind != kind:
        return "wrong_evidence_kind"
    first_available = key.interval.start
    if key.field == BDG2_TEMPERATURE_FIELD:
        first_available = key.interval.end - timedelta(hours=1)
    if kind != EvidenceKind.ESTIMATE and record.available_at < first_available:
        return "available_before_observed"
    if len(record.values) != rows or not all(map(math.isfinite, record.values)):
        return "invalid_values"
    return None


def check_forecast(output: ForecastOutput, horizon: int) -> ForecastOutput:
    if not isinstance(output, ForecastOutput) or len(output.point) != horizon:
        raise ValueError("forecast adapter must return ForecastOutput for the exact case horizon")
    return output


def _planner_feedback(entry: ActionLog) -> Feedback:
    proposal = entry.proposal
    codes = tuple(sorted({result.code for result in entry.checks if result.code != "after_origin"}))
    outcome = entry.outcome
    if outcome in ("empty", "rejected") and not codes:
        outcome = "unavailable"
    return Feedback(
        proposal.action if proposal else None, proposal.slot if proposal else None,
        proposal.source if proposal else None, outcome, codes,
    )


class _Session:
    def __init__(self, case: ReplayCase, store: EvidenceStore, budget: Budget):
        self.case = case
        self.store = store
        self.budget = budget
        self.tool_calls = 0
        self.planner_calls = 0
        self.trace = []
        self.attempted = set()
        self.candidates = [{} for _ in case.slots]
        self.inputs = []
        for slot in case.slots:
            for evidence, kind in ((slot.original, EvidenceKind.ORIGINAL), (slot.fallback, EvidenceKind.ESTIMATE)):
                if evidence is not None:
                    error = evidence_error(evidence, slot.mapping.key, len(slot.mapping.rows), case.origin, kind)
                    if error:
                        raise ValueError(f"invalid configured input {evidence.evidence_id}: {error}")
            status = InputStatus.ORIGINAL if slot.original else InputStatus.UNKNOWN
            self.inputs.append(ResolvedInput(slot.mapping, status, slot.original))

    def view(self, condition: str) -> PlannerView:
        prioritized = sorted(enumerate(self.case.slots), key=lambda item: (-item[1].priority, item[0]))
        slots = tuple(PlannerSlot(index, slot.mapping.key, self.inputs[index].status, slot.priority,
                                  slot.fallback is not None) for index, slot in prioritized)
        return PlannerView(
            condition, self.case.case_id, self.case.dataset, self.case.origin, slots,
            self.store.source_order, self.case.priority_version, tuple(map(_planner_feedback, self.trace)),
            self.budget.max_tool_calls - self.tool_calls,
            self.budget.max_planner_calls - self.planner_calls,
        )

    def apply(self, raw) -> ActionLog:
        try:
            proposal = Proposal.parse(raw)
        except (ValueError, TypeError):
            entry = ActionLog(None, "invalid_proposal", raw=repr(raw)[:512])
        else:
            entry = self._execute(proposal)
        self.trace.append(entry)
        return entry

    def _execute(self, proposal: Proposal) -> ActionLog:
        if proposal.action == "stop":
            return ActionLog(proposal, "stopped")
        index = proposal.slot
        if not 0 <= index < len(self.inputs):
            return ActionLog(proposal, "invalid_slot")
        if self.inputs[index].status == InputStatus.ORIGINAL:
            return ActionLog(proposal, "original_locked")
        if proposal.action == "lookup" and proposal.source not in self.store.source_order:
            return ActionLog(proposal, "invalid_source")
        if self.tool_calls >= self.budget.max_tool_calls:
            return ActionLog(proposal, "tool_budget")
        attempt = (proposal.action, index, proposal.source)
        if attempt in self.attempted:
            return ActionLog(proposal, "already_attempted")
        self.attempted.add(attempt)
        self.tool_calls += 1
        if proposal.action == "estimate":
            return ActionLog(proposal, self._estimate(index))
        return self._lookup(proposal)

    def _estimate(self, index: int) -> str:
        slot = self.case.slots[index]
        if self.inputs[index].status != InputStatus.UNKNOWN:
            return "estimate_not_applicable"
        if slot.fallback is None:
            return "estimate_unavailable"
        self.inputs[index] = ResolvedInput(slot.mapping, InputStatus.ESTIMATE, slot.fallback)
        return "estimated"

    def _lookup(self, proposal: Proposal) -> ActionLog:
        index = proposal.slot
        slot = self.case.slots[index]
        key = slot.mapping.key
        try:
            records = self.store.lookup(key, proposal.source)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return ActionLog(proposal, "tool_error", raw=type(exc).__name__)
        checks = []
        accepted = False
        for record in records:
            if not isinstance(record, Evidence):
                checks.append(EvidenceCheck("", "unregistered_response"))
                continue
            if not self.store.authentic(record):
                error = "unregistered_response"
            elif record.provenance.source_id != proposal.source:
                error = "wrong_source"
            else:
                error = evidence_error(record, key, len(slot.mapping.rows), self.case.origin, EvidenceKind.RETRIEVED)
            checks.append(EvidenceCheck(record.evidence_id, error or "accepted", record.provenance.source_id,
                                        record.available_at, record.key))
            if error is None:
                accepted = True
                self.candidates[index][record.evidence_id] = record
        if not accepted:
            return ActionLog(proposal, "rejected" if checks else "empty", tuple(checks))
        ranked = sorted(self.candidates[index].values(), key=lambda record: (
            self.store.rank(record.provenance.source_id), record.provenance.source_id, record.evidence_id,
        ))
        best = ranked[0]
        highest_rank = self.store.rank(best.provenance.source_id)
        conflict = any(record.values != best.values for record in ranked
                       if self.store.rank(record.provenance.source_id) == highest_rank)
        if conflict:
            self.inputs[index] = ResolvedInput(slot.mapping, InputStatus.CONFLICT)
            return ActionLog(proposal, "conflict", tuple(checks))
        self.inputs[index] = ResolvedInput(slot.mapping, InputStatus.RETRIEVED, best)
        return ActionLog(proposal, "retrieved", tuple(checks))

    def snapshot(self, model_version: ModelVersion) -> Snapshot:
        for index in range(len(self.inputs)):
            self._estimate(index)
        return Snapshot(
            self.case.case_id, self.case.dataset, self.case.origin, self.case.horizon,
            self.case.input_version, model_version, tuple(self.inputs), fingerprint(self.case),
        )


def _policy_actions(condition, session: _Session, fixed_plan):
    if condition == "C0":
        return ()
    if condition == "C3" and fixed_plan is not None:
        return fixed_plan
    sources = session.store.source_order[:1] if condition == "C1" else session.store.source_order
    eligible = (slot.slot for slot in session.view(condition).slots if slot.status != InputStatus.ORIGINAL)
    slots = tuple(eligible)
    return (Proposal("lookup", slot, source) for source in sources for slot in slots)


def _deadline(started: float, budget: Budget) -> bool:
    return budget.max_seconds is not None and monotonic() - started >= budget.max_seconds


def _apply_plan(session, plan, started):
    for proposal in plan:
        if _deadline(started, session.budget):
            return "wall_time_budget"
        entry = session.apply(proposal)
        if entry.outcome in ("stopped", "tool_budget"):
            return "planner_stop" if entry.outcome == "stopped" else entry.outcome
    return "policy_complete"


def _planner_call(session, condition, planner):
    view = session.view(condition)
    session.planner_calls += 1
    try:
        return True, planner(view)
    except (OSError, RuntimeError, ValueError) as exc:
        session.trace.append(ActionLog(None, "planner_error", raw=type(exc).__name__))
        return False, None


def _plan_with_feedback(session, condition, planner, started):
    budget = session.budget
    misses = 0
    while session.planner_calls < budget.max_planner_calls:
        if session.tool_calls >= budget.max_tool_calls:
            return "tool_budget"
        if _deadline(started, budget):
            return "wall_time_budget"
        ok, proposed = _planner_call(session, condition, planner)
        if not ok:
            return "planner_error"
        if _deadline(started, budget):
            return "wall_time_budget"
        if condition == "C2":
            plan = proposed if isinstance(proposed, (tuple, list)) else (proposed,)
            return _apply_plan(session, plan[:budget.max_tool_calls + 1], started)
        before = tuple(session.inputs)
        entry = session.apply(proposed)
        if entry.outcome == "stopped":
            return "planner_stop"
        misses = 0 if tuple(session.inputs) != before else misses + 1
        if misses >= budget.max_idle_steps:
            return "no_progress"
    return "planner_budget"


def _follow_fixed_feedback_rule(session, started, *, across_slots=False):
    """Try unresolved gaps first and optionally share lookup failures across gaps."""
    condition = SOURCE_FEEDBACK_CONDITION if across_slots else RULE_FEEDBACK_CONDITION
    source_order = session.store.source_order
    source_failures = dict.fromkeys(source_order, 0)
    while session.tool_calls < session.budget.max_tool_calls:
        if _deadline(started, session.budget):
            return "wall_time_budget"
        ordered_sources = sorted(source_order, key=source_failures.__getitem__)
        proposal = next((
            Proposal("lookup", item.slot, source)
            for item in session.view(condition).slots
            if item.status not in (InputStatus.ORIGINAL, InputStatus.RETRIEVED)
            for source in ordered_sources
            if ("lookup", item.slot, source) not in session.attempted
        ), None)
        if proposal is None:
            return "policy_complete"
        entry = session.apply(proposal)
        if across_slots and entry.outcome in ("empty", "rejected", "conflict", "tool_error"):
            source_failures[proposal.source] += 1
    return "tool_budget"


def run_case(*, case: ReplayCase, condition: str, store: EvidenceStore, forecast: Forecast,
             model_version: ModelVersion, budget: Budget, planner=None, fixed_plan=None,
             planner_id: str | None = None) -> RunResult:
    if condition not in (*ACQUISITION_CONDITIONS, RULE_FEEDBACK_CONDITION, SOURCE_FEEDBACK_CONDITION):
        raise ValueError(f"unknown acquisition condition {condition!r}")
    uses_planner = condition in ("C2", "C4")
    if uses_planner and not callable(planner):
        raise ValueError(f"{condition} requires an injected planner")
    started = monotonic()
    session = _Session(case, store, budget)
    if uses_planner:
        reason = _plan_with_feedback(session, condition, planner, started)
        identity = planner_id or getattr(planner, "planner_id", "injected")
    elif condition in (RULE_FEEDBACK_CONDITION, SOURCE_FEEDBACK_CONDITION):
        across_slots = condition == SOURCE_FEEDBACK_CONDITION
        reason = _follow_fixed_feedback_rule(session, started, across_slots=across_slots)
        identity = "deterministic_source_feedback_v1" if across_slots else "deterministic_feedback_v1"
    else:
        reason = _apply_plan(session, _policy_actions(condition, session, fixed_plan), started)
        identity = "built_in"
    snapshot = session.snapshot(model_version)
    output = check_forecast(forecast(snapshot), case.horizon)
    cost = Cost(session.tool_calls, session.planner_calls, 0, 1, monotonic() - started)
    return RunResult(condition, identity, store.version, snapshot, output, tuple(session.trace), cost, reason, budget)


def run_paired(*, cases: Iterable[ReplayCase], store: EvidenceStore | Mapping[str, EvidenceStore], forecast: Forecast,
               model_version: ModelVersion, budget: Budget, planner=None, fixed_plan=None,
               conditions=ACQUISITION_CONDITIONS, planner_id: str | None = None) -> dict:
    cases = tuple(cases)
    conditions = tuple(conditions)
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("paired runs require distinct case IDs")
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("paired runs require distinct conditions")
    if isinstance(store, Mapping) and set(store) != {case.case_id for case in cases}:
        raise ValueError("case-specific source stores must match the paired case IDs")
    if fixed_plan is not None:
        fixed_plan = tuple(fixed_plan)
    return {case.case_id: {condition: run_case(
        case=case, condition=condition, store=store[case.case_id] if isinstance(store, Mapping) else store,
        forecast=forecast, model_version=model_version,
        budget=budget, planner=planner, fixed_plan=fixed_plan, planner_id=planner_id,
    ) for condition in conditions} for case in cases}


def replay(log, *, case: ReplayCase, store: EvidenceStore, forecast: Forecast,
           model_version: ModelVersion, abs_tol: float = 1e-7) -> ForecastOutput:
    """Re-execute logged tools and a frozen forward pass from an in-memory or JSON log."""
    frozen = log.to_dict() if isinstance(log, RunResult) else log
    if frozen["audit_version"] != AUDIT_VERSION or frozen["source_version"] != store.version:
        raise ValueError("audit schema or source version differs from the frozen run")
    if frozen["snapshot"]["case_version"] != fingerprint(case):
        raise ValueError("case or input version differs from the frozen run")
    if frozen["snapshot"]["model_version"] != payload(model_version):
        raise ValueError("checkpoint, model configuration or cache version differs from the frozen run")
    session = _Session(case, store, Budget(**frozen["budget"]))
    for entry in frozen["trace"]:
        if entry["proposal"] is None and entry["outcome"] in ("invalid_proposal", "planner_error"):
            continue
        actual = session.apply(entry["proposal"])
        if payload(actual) != entry:
            raise ValueError("tool result differs from the frozen audit trace")
    if session.tool_calls != frozen["cost"]["tool_calls"]:
        raise ValueError("tool calls differ from the frozen audit trace")
    snapshot = session.snapshot(model_version)
    if snapshot.snapshot_id != frozen["snapshot_id"] or payload(snapshot) != frozen["snapshot"]:
        raise ValueError("materialized input differs from the frozen snapshot")
    expected = ForecastOutput(**frozen["output"])
    if fingerprint((snapshot.snapshot_id, expected)) != frozen["forecast_id"]:
        raise ValueError("recorded forecast differs from its frozen fingerprint")
    output = check_forecast(forecast(snapshot), case.horizon)
    observed_values = (*output.point, *(value for row in output.quantiles for value in row))
    expected_values = (*expected.point, *(value for row in expected.quantiles for value in row))
    if (output.unit != expected.unit or output.quantile_levels != expected.quantile_levels or
            len(observed_values) != len(expected_values) or
            any(not math.isclose(a, b, rel_tol=0, abs_tol=abs_tol) for a, b in zip(observed_values, expected_values))):
        raise ValueError("forecast differs from the frozen output")
    return output

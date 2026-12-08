"""Compare a frozen prediction with declared training-period input replacements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
import math
from time import monotonic

from .contracts import Budget, Evidence, EvidenceKind, FieldMapping, InputStatus, fingerprint, payload, same_clock
from .retrieval import Cost, Forecast, RunResult, check_forecast, evidence_error


EXPLANATION_CONDITIONS = ("E0", "E1", "E2", "E3")
EXPLANATION_PROTOCOL_VERSION = "agent-mmlf-explanation-v2"
DIAGNOSTIC_EXPLANATION_CONDITIONS = ("E1", "E3")
_RESPONSE_CLAIM_KINDS = ("diagnostic_response", "model_response")


@dataclass(frozen=True)
class DiagnosticReference:
    reference_id: str
    replacements: tuple[tuple[int, Evidence], ...]
    training_cutoff: datetime
    match_basis: str

    def __post_init__(self):
        replacements = tuple((slot, evidence) for slot, evidence in self.replacements)
        object.__setattr__(self, "replacements", replacements)
        slots = [slot for slot, _ in replacements]
        if not self.reference_id or not self.match_basis or not slots or len(set(slots)) != len(slots):
            raise ValueError("reference requires a unique ID, match basis and distinct replacement slots")


@dataclass(frozen=True)
class DiagnosticRequest:
    reference_id: str
    start: int = 0
    end: int | None = None


@dataclass(frozen=True)
class DiagnosticResult:
    diagnostic_id: str
    forecast_id: str
    request: DiagnosticRequest
    reference: DiagnosticReference
    replacement_snapshot_id: str
    evidence_ids: tuple[str, ...]
    mappings: tuple[FieldMapping, ...]
    point_delta: tuple[float, ...]
    quantile_delta: tuple[tuple[float, ...], ...]
    unit: str
    threshold: float
    direction: str
    mean_delta: float


def _window(start: int, end: int | None, horizon: int) -> tuple[int, int]:
    end = horizon if end is None else end
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= horizon:
        raise ValueError("invalid forecast step interval")
    return start, end


def _response(delta, threshold):
    increase = max(delta) > threshold
    decrease = min(delta) < -threshold
    if increase and decrease:
        direction = "mixed"
    elif increase:
        direction = "increase"
    else:
        direction = "decrease" if decrease else "below_threshold"
    return direction, math.fsum(delta) / len(delta)


def diagnose(*, run: RunResult, request: DiagnosticRequest, reference: DiagnosticReference,
             forecast: Forecast, threshold: float) -> DiagnosticResult:
    """Replace only registered inputs using the original snapshot and model version."""
    snapshot = run.snapshot
    start, end = _window(request.start, request.end, snapshot.horizon)
    request = replace(request, start=start, end=end)
    if request.reference_id != reference.reference_id:
        raise ValueError("request and registered reference IDs differ")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("response threshold must be finite and nonnegative")
    if not same_clock(reference.training_cutoff, snapshot.origin) or reference.training_cutoff >= snapshot.origin:
        raise ValueError("training cut-off must precede the forecast origin on the same clock")
    inputs = list(snapshot.inputs)
    replaced_ids = set()
    replaced_slots = {slot for slot, _ in reference.replacements}
    mappings = []
    for slot, evidence in reference.replacements:
        if type(slot) is not int or not 0 <= slot < len(inputs):
            raise ValueError("reference targets an unknown input slot")
        original = inputs[slot]
        if original.evidence is None or original.status not in (InputStatus.ORIGINAL, InputStatus.RETRIEVED):
            raise ValueError("reference requires original or accepted retrieved input in the frozen forecast")
        expected_key = replace(original.mapping.key, interval=evidence.key.interval)
        if evidence.kind not in (EvidenceKind.ORIGINAL, EvidenceKind.RETRIEVED):
            raise ValueError("replacement must be a training-period observation")
        original_interval = original.mapping.key.interval
        if (evidence.key.interval.end - evidence.key.interval.start !=
                original_interval.end - original_interval.start):
            raise ValueError("replacement interval length differs from frozen input")
        error = evidence_error(evidence, expected_key, len(original.mapping.rows),
                               reference.training_cutoff, evidence.kind)
        if error:
            raise ValueError(f"invalid diagnostic reference: {error}")
        replaced_ids.add(original.evidence.evidence_id)
        mappings.append(original.mapping)
        # The reference retains its true timestamps in the diagnostic record. Only its values enter the frozen rows.
        inputs[slot] = replace(original, evidence=replace(original.evidence, values=evidence.values))
    for index, item in enumerate(snapshot.inputs):
        if (index not in replaced_slots and item.evidence is not None and
                set(item.evidence.derived_from) & replaced_ids):
            raise ValueError("replacement omits a modeled field derived from the requested evidence")
    alternative = replace(snapshot, inputs=tuple(inputs), variant=f"diagnostic:{reference.reference_id}")
    replaced = check_forecast(forecast(alternative), snapshot.horizon)
    if (replaced.unit, replaced.quantile_levels) != (run.output.unit, run.output.quantile_levels):
        raise ValueError("reference and frozen model output units or quantile levels differ")
    delta = tuple(changed - original for changed, original in zip(replaced.point, run.output.point))
    quantile_delta = tuple(tuple(changed - original for changed, original in zip(new_row, old_row))
                           for new_row, old_row in zip(replaced.quantiles, run.output.quantiles))
    if not all(map(math.isfinite, delta)) or any(not all(map(math.isfinite, row)) for row in quantile_delta):
        raise ValueError("diagnostic response is not finite")
    direction, mean_delta = _response(delta[start:end], threshold)
    diagnostic_id = fingerprint((run.forecast_id, request, reference, alternative.snapshot_id,
                                 delta, quantile_delta, threshold))
    return DiagnosticResult(
        diagnostic_id, run.forecast_id, request, reference, alternative.snapshot_id,
        tuple(sorted(replaced_ids)), tuple(mappings), delta, quantile_delta, replaced.unit,
        threshold, direction, mean_delta,
    )


@dataclass(frozen=True)
class Claim:
    kind: str
    forecast_id: str
    evidence_ids: tuple[str, ...] = ()
    diagnostic_id: str | None = None
    start: int | None = None
    end: int | None = None
    direction: str | None = None
    mean_delta: float | None = None
    unit: str | None = None

    def __post_init__(self):
        if isinstance(self.evidence_ids, str) or not all(isinstance(item, str) for item in self.evidence_ids):
            raise ValueError("evidence IDs must be a list of strings")
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))


@dataclass(frozen=True)
class ClaimCheck:
    claim: Claim
    errors: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.errors


def _facts(run: RunResult):
    return tuple(item for item in run.snapshot.inputs if item.status in (InputStatus.ORIGINAL, InputStatus.RETRIEVED))


def _background(run: RunResult, records) -> tuple[Evidence, ...]:
    scope = {(item.mapping.key.entity_id, item.mapping.key.site_id) for item in run.snapshot.inputs}
    registered = {item.evidence.evidence_id for item in run.snapshot.inputs if item.evidence is not None}
    validated = []
    for record in records:
        if record.evidence_id in registered:
            raise ValueError("background evidence IDs must be distinct from each other and modeled evidence")
        registered.add(record.evidence_id)
        key = record.key
        if (key.entity_id, key.site_id) not in scope:
            raise ValueError("background evidence entity and site must match the forecast task")
        if record.kind not in (EvidenceKind.ORIGINAL, EvidenceKind.RETRIEVED) or not record.values:
            raise ValueError("background facts require a source observation")
        error = evidence_error(record, key, len(record.values), run.snapshot.origin, record.kind)
        if error:
            raise ValueError(f"invalid background evidence: {error}")
        validated.append(record)
    return tuple(validated)


def verify_claim(claim: Claim, *, run: RunResult, diagnostics=(), tolerance: float = 1e-6,
                 require_diagnostic_id: bool = True, background=()) -> ClaimCheck:
    """Check assertions independently of the planner or explanation condition."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("claim tolerance must be finite and nonnegative")
    errors = []
    if claim.forecast_id != run.forecast_id:
        errors.append("forecast_mismatch")
    evidence_ids = set(claim.evidence_ids)
    mapped = {item.evidence.evidence_id for item in _facts(run)}
    has_effect = any(value is not None for value in (
        claim.diagnostic_id, claim.start, claim.end, claim.direction, claim.mean_delta, claim.unit,
    ))
    if claim.kind == "insufficient":
        if evidence_ids or has_effect:
            errors.append("refusal_contains_assertion")
    elif claim.kind == "input_fact":
        if not evidence_ids or not evidence_ids <= mapped:
            errors.append("evidence_not_mapped")
        if has_effect:
            errors.append("input_fact_contains_effect")
    elif claim.kind == "source_fact":
        known = mapped | {item.evidence_id for item in _background(run, background)}
        if not evidence_ids or not evidence_ids <= known:
            errors.append("unknown_evidence")
        if has_effect:
            errors.append("source_fact_contains_effect")
    elif claim.kind in _RESPONSE_CLAIM_KINDS:
        errors.extend(_response_errors(claim, run, diagnostics, tolerance, require_diagnostic_id, mapped))
    else:
        errors.append("unrecognized_claim")
    return ClaimCheck(claim, tuple(errors))


def _response_errors(claim, run, diagnostics, tolerance, require_diagnostic_id, mapped):
    errors = []
    ids = set(claim.evidence_ids)
    linked = claim.kind == "model_response"
    if linked and (not ids or not ids <= mapped):
        errors.append("evidence_not_mapped")
    if not linked and ids:
        errors.append("diagnostic_response_contains_attribution")
    try:
        start, end = _window(claim.start, claim.end, run.snapshot.horizon)
    except ValueError:
        return [*errors, "interval_mismatch"]
    eligible = tuple(result for result in diagnostics if result.forecast_id == run.forecast_id)
    if claim.diagnostic_id or require_diagnostic_id or not linked:
        match = tuple(result for result in eligible if result.diagnostic_id == claim.diagnostic_id)
    else:
        match = tuple(result for result in eligible if ids == set(result.evidence_ids) and
                      result.request.start <= start < end <= result.request.end)
    if not match:
        return [*errors, "diagnostic_not_run"]
    if linked and not any(ids == set(result.evidence_ids) for result in match):
        errors.append("diagnostic_evidence_mismatch")
    if require_diagnostic_id or not linked:
        covers = [result for result in match if (start, end) == (result.request.start, result.request.end)]
    else:
        covers = [result for result in match if result.request.start <= start < end <= result.request.end]
    if not covers:
        return [*errors, "interval_mismatch"]
    directions, magnitudes = zip(*(_response(result.point_delta[start:end], result.threshold) for result in covers))
    if linked:
        # Multiple predeclared references must agree before an attributed direction is admissible.
        observed_directions = {
            _response(result.point_delta[start:end], result.threshold)[0] for result in eligible
            if set(result.evidence_ids) == ids and result.request.start <= start < end <= result.request.end
        }
        if len(observed_directions) > 1:
            errors.append("reference_sensitive")
    if claim.direction not in directions:
        errors.append("direction_mismatch")
    numeric = type(claim.mean_delta) in (int, float) and math.isfinite(claim.mean_delta)
    if not numeric or not any(math.isclose(claim.mean_delta, value, rel_tol=0, abs_tol=tolerance)
                              for value in magnitudes):
        errors.append("delta_mismatch")
    if not claim.unit or not any(claim.unit == result.unit for result in covers):
        errors.append("unit_mismatch")
    return errors


@dataclass(frozen=True)
class ExplanationView:
    condition: str
    case_id: str
    forecast_id: str
    horizon: int
    unit: str
    forecast_summary: dict
    facts: tuple
    mappings: tuple
    references: tuple
    diagnostics: tuple
    feedback: tuple[str, ...]
    remaining_diagnostic_calls: int
    remaining_planner_calls: int
    stage: str = "explain"

    def as_dict(self) -> dict:
        return payload(self)


@dataclass(frozen=True)
class ExplanationResult:
    condition: str
    planner_id: str
    forecast_id: str
    raw_claims: tuple[Claim, ...]
    claims: tuple[Claim, ...]
    diagnostics: tuple[DiagnosticResult, ...]
    checks: tuple[ClaimCheck, ...]
    trace: tuple[dict, ...]
    cost: Cost
    stop_reason: str
    malformed_claims: int
    background: tuple[Evidence, ...] = ()

    def to_dict(self) -> dict:
        return payload(self)


def _summarize(result: DiagnosticResult, reference_id: str, *, include_evidence: bool) -> dict:
    summary = {key: payload(getattr(result, key)) for key in (
        "diagnostic_id", "direction", "mean_delta", "unit", "threshold",
    )}
    summary["request"] = {**payload(result.request), "reference_id": reference_id}
    if include_evidence:
        summary["evidence_ids"] = payload(result.evidence_ids)
    return summary


def _view(run, condition, references, diagnostics, trace, remaining_diagnostics, remaining_planner, background):
    facts = _facts(run)
    records = tuple(item.evidence for item in facts) + background
    reference_views = []
    reference_handles = {}
    for handle, reference in references.items():
        reference_handles[reference.reference_id] = handle
        reference_view = {"reference_id": handle}
        if condition == "E3":
            reference_view.update(slots=[slot for slot, _ in reference.replacements],
                                  match_basis=reference.match_basis)
        reference_views.append(reference_view)
    point = run.output.point
    forecast_summary = dict(first=point[0], last=point[-1], minimum=min(point), maximum=max(point),
                            mean=math.fsum(value / len(point) for value in point))
    return ExplanationView(
        condition, run.snapshot.case_id, run.forecast_id, run.snapshot.horizon, run.output.unit, forecast_summary,
        tuple({"evidence_id": record.evidence_id, "key": payload(record.key),
               "provenance": payload(record.provenance), "values": payload(record.values),
               "available_at": payload(record.available_at)} for record in records),
        tuple({"evidence_id": item.evidence.evidence_id, "mapping": payload(item.mapping)} for item in facts)
        if condition in ("E2", "E3") else (),
        tuple(reference_views),
        tuple(_summarize(result, reference_handles[result.request.reference_id],
                         include_evidence=condition == "E3") for result in diagnostics),
        tuple(entry["outcome"] for entry in trace),
        remaining_diagnostics if condition in DIAGNOSTIC_EXPLANATION_CONDITIONS else 0,
        remaining_planner,
    )


def _scripted_explanation(view: ExplanationView) -> dict:
    """Deterministic fixture for exercising the interface with zero provider traffic."""
    if (view.references and view.remaining_diagnostic_calls and view.remaining_planner_calls > 1
            and not view.diagnostics and not view.feedback):
        return {"action": "diagnose", "reference_id": view.references[0]["reference_id"]}
    claim = {"kind": "insufficient", "forecast_id": view.forecast_id}
    if view.diagnostics:
        result = view.diagnostics[0]
        kind = "model_response" if "evidence_ids" in result else "diagnostic_response"
        claim.update(kind=kind, evidence_ids=result.get("evidence_ids", ()),
                     diagnostic_id=result["diagnostic_id"], start=result["request"]["start"],
                     end=result["request"]["end"], direction=result["direction"],
                     mean_delta=result["mean_delta"], unit=result["unit"])
    elif view.mappings:
        claim.update(kind="input_fact", evidence_ids=[view.mappings[0]["evidence_id"]])
    elif view.facts:
        claim.update(kind="source_fact", evidence_ids=[view.facts[0]["evidence_id"]])
    return {"action": "submit", "claims": [claim]}


def _parse_claims(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) > 16:
        return (), 1
    claims = []
    malformed = 0
    for item in raw:
        try:
            claims.append(item if isinstance(item, Claim) else Claim(**item))
        except (TypeError, ValueError):
            malformed += 1
    return tuple(claims), malformed


def _diagnostic_action(proposal, run, references, diagnostics, forecast, threshold):
    if set(proposal) - {"action", "reference_id", "start", "end", "reason"}:
        raise ValueError("invalid diagnostic proposal arguments")
    handle = proposal.get("reference_id")
    if not isinstance(handle, str) or handle not in references:
        raise ValueError("unknown diagnostic reference")
    reference = references[handle]
    start, end = _window(proposal.get("start", 0), proposal.get("end"), run.snapshot.horizon)
    request = DiagnosticRequest(reference.reference_id, start, end)
    if any(result.request == request for result in diagnostics):
        raise ValueError("diagnostic request already completed")
    return diagnose(run=run, request=request, reference=reference, forecast=forecast, threshold=threshold)


def run_explanation(*, run: RunResult, condition: str, references=(), forecast: Forecast, budget: Budget,
                    planner=None, threshold: float = 0.0, tolerance: float = 1e-6,
                    planner_id: str | None = None, background=()) -> ExplanationResult:
    if condition not in EXPLANATION_CONDITIONS:
        raise ValueError(f"unknown explanation condition {condition!r}")
    registered = tuple(references)
    references = {reference.reference_id: reference for reference in registered}
    if len(references) != len(registered):
        raise ValueError("duplicate diagnostic reference IDs")
    if condition == "E1":
        # Sort opaque case-local IDs so registry order cannot disclose replacement slots.
        references = dict(sorted(
            ("ref-" + fingerprint((run.forecast_id, reference)), reference) for reference in registered
        ))
    elif condition not in DIAGNOSTIC_EXPLANATION_CONDITIONS:
        references = {}
    background = _background(run, background)
    identity = "scripted_fixture" if planner is None else planner_id or getattr(planner, "planner_id", "injected")
    planner = _scripted_explanation if planner is None else planner
    started = monotonic()
    trace, diagnostics = [], []
    raw_claims = ()
    malformed = planner_calls = diagnostic_calls = model_forwards = idle_steps = 0
    limit = budget.max_planner_calls
    stop = "planner_budget"

    def run_reference(snapshot):
        nonlocal model_forwards
        model_forwards += 1
        return forecast(snapshot)

    def deadline():
        return budget.max_seconds is not None and monotonic() - started >= budget.max_seconds

    for iteration in range(limit):
        if deadline():
            stop = "wall_time_budget"
            break
        view = _view(run, condition, references, diagnostics, trace,
                     budget.max_diagnostic_calls - diagnostic_calls, limit - iteration, background)
        planner_calls += 1
        try:
            proposal = planner(view)
        except (OSError, RuntimeError, ValueError) as exc:
            trace.append({"outcome": "planner_error", "error": type(exc).__name__})
            stop = "planner_error"
            break
        if deadline():
            stop = "wall_time_budget"
            break
        if isinstance(proposal, Mapping) and proposal.get("action") == "stop" and not set(proposal) - {"action", "reason"}:
            trace.append({"outcome": "stopped"})
            stop = "planner_stop"
            break
        if (isinstance(proposal, Mapping) and proposal.get("action") == "submit" and
                not set(proposal) - {"action", "claims", "reason"}):
            raw_claims, malformed = _parse_claims(proposal.get("claims"))
            trace.append({"outcome": "submitted", "malformed_claims": malformed})
            stop = "submitted"
            break
        idle_steps += 1
        if (not isinstance(proposal, Mapping) or proposal.get("action") != "diagnose"
                or condition not in DIAGNOSTIC_EXPLANATION_CONDITIONS):
            trace.append({"outcome": "invalid_proposal", "raw": repr(proposal)[:512]})
        elif diagnostic_calls >= budget.max_diagnostic_calls:
            trace.append({"outcome": "diagnostic_budget"})
        else:
            diagnostic_calls += 1
            try:
                result = _diagnostic_action(proposal, run, references, diagnostics, run_reference, threshold)
            except (OSError, RuntimeError, ValueError) as exc:
                trace.append({"outcome": "diagnostic_rejected", "error": str(exc)[:200]})
            else:
                diagnostics.append(result)
                trace.append({"outcome": "diagnosed", "diagnostic_id": result.diagnostic_id})
                idle_steps = 0
        if idle_steps >= budget.max_idle_steps:
            stop = "no_progress"
            break
    checks = tuple(verify_claim(claim, run=run, diagnostics=diagnostics, tolerance=tolerance,
                                background=background) for claim in raw_claims)
    claims = tuple(check.claim for check in checks if check.valid) if condition == "E3" else raw_claims
    if not claims:
        claims = (Claim("insufficient", run.forecast_id),)
    cost = Cost(diagnostic_calls, planner_calls, diagnostic_calls, model_forwards, monotonic() - started)
    return ExplanationResult(condition, identity, run.forecast_id, raw_claims, claims, tuple(diagnostics),
                             checks, tuple(trace), cost, stop, malformed, background)


def score_claims(result: ExplanationResult, *, run: RunResult, diagnostics=(), tolerance: float = 1e-6,
                 background=None) -> dict:
    """Evaluate draft and issued assertions under the same independent checks."""
    if result.forecast_id != run.forecast_id:
        raise ValueError("explanation and forecast IDs differ")
    available = {diagnostic.diagnostic_id: diagnostic for diagnostic in (*diagnostics, *result.diagnostics)}
    background = result.background if background is None else tuple(background)

    def assess(claims):
        checks = []
        for claim in claims:
            references = result.diagnostics if claim.kind == "diagnostic_response" else available.values()
            check = verify_claim(claim, run=run, diagnostics=references, tolerance=tolerance,
                                 require_diagnostic_id=False, background=background)
            if claim.kind != "insufficient" or not check.valid:
                checks.append(check)
        return checks

    draft = _assertion_scores(assess(result.raw_claims), result.malformed_claims)
    checks = assess(result.claims)
    malformed = 0 if result.condition == "E3" else result.malformed_claims
    return {
        "draft_assertions": draft["asserted_claims"],
        "draft_unsupported_claims": draft["unsupported_claims"],
        "draft_unsupported_claim_rate": draft["unsupported_claim_rate"],
        "draft_direction_errors": draft["direction_errors"],
        "draft_numeric_errors": draft["numeric_errors"],
        "draft_grounded_response_coverage": draft["grounded_response_coverage"],
        "draft_numerical_response_coverage": draft["numerical_response_coverage"],
        "guard_rejections": (sum(not check.valid for check in result.checks) + result.malformed_claims
                             if result.condition == "E3" else 0),
        **_assertion_scores(checks, malformed),
        "checks": payload(checks),
    }


def _assertion_scores(checks, malformed):
    responses = [check for check in checks if check.claim.kind in _RESPONSE_CLAIM_KINDS]
    attributed = [check for check in responses if check.claim.kind == "model_response"]
    measurement_errors = {
        "forecast_mismatch", "diagnostic_not_run", "interval_mismatch",
        "direction_mismatch", "delta_mismatch", "unit_mismatch",
    }
    numerically_valid = sum(measurement_errors.isdisjoint(check.errors) for check in responses)
    invalid = sum(not check.valid for check in checks)
    total = len(checks) + malformed
    unsupported = invalid + malformed
    return {
        "asserted_claims": total,
        "unsupported_claims": unsupported,
        "unsupported_claim_rate": unsupported / total if total else None,
        "model_response_claims": len(attributed),
        "unsupported_model_response_claims": sum(not check.valid for check in attributed),
        "diagnostic_response_claims": len(responses) - len(attributed),
        "numerically_valid_response_claims": numerically_valid,
        "direction_errors": sum("direction_mismatch" in check.errors for check in responses),
        "numeric_errors": sum("delta_mismatch" in check.errors for check in responses),
        "interval_errors": sum("interval_mismatch" in check.errors for check in responses),
        "grounded_response_coverage": int(any(check.valid for check in attributed)),
        "numerical_response_coverage": int(bool(numerically_valid)),
        "assertion_coverage": int(bool(total)),
        "refusal": int(not total),
    }

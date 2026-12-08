from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json

import pytest

from src.agent.contracts import (
    BDG2_TEMPERATURE_COLUMNS, BDG2_TEMPERATURE_PATHS, Budget, Evidence, EvidenceKind,
    FieldKey, FieldMapping, ForecastOutput, InputSlot, InputStatus, Interval, ModelVersion,
    Provenance, ReplayCase,
)
from src.agent.counterfactual import (
    Claim, DiagnosticReference, DiagnosticRequest, diagnose, run_explanation, score_claims, verify_claim,
)
from src.agent.retrieval import EvidenceStore, Proposal, replay, run_case, run_paired


HOUR = timedelta(hours=1)
ORIGIN = datetime(2017, 9, 20, 12, tzinfo=timezone.utc)
HISTORY = Interval(ORIGIN - 4 * HOUR, ORIGIN)
MODEL = ModelVersion("checkpoint-fixture", "code-fixture", "config-fixture", "encoder-fixture",
                     "semantic-fixture", "graph-fixture")


def mapping(row):
    start = HISTORY.start + row * HOUR
    key = FieldKey("building", "site", "airTemperature", Interval(start, start + HOUR), "degC")
    return FieldMapping(key, (row,), "exog", BDG2_TEMPERATURE_COLUMNS, BDG2_TEMPERATURE_PATHS, "encoder-fixture")


def evidence(identifier, key, value, source="archive", *, kind=EvidenceKind.RETRIEVED, available_at=None):
    return Evidence(identifier, key, (value,), key.interval.start if available_at is None else available_at,
                    Provenance(source, "fixture-v1", identifier, "scripted test availability"), kind)


def example_case(identifier, slots):
    return ReplayCase(identifier, "bdg2", ORIGIN, 2, slots, "fixture-input", history=HISTORY,
                      priority_version="fixture-priority")


def scripted_forecast(snapshot):
    total = sum(value for item in snapshot.inputs if item.evidence is not None for value in item.evidence.values)
    return ForecastOutput((total, total + 1), ((total - 1, total + 1), (total, total + 2)), (0.1, 0.9), "kWh")


def execute(case, store, condition, *, budget=Budget(), planner=None):
    return run_case(case=case, condition=condition, store=store, forecast=scripted_forecast,
                    model_version=MODEL, budget=budget, planner=planner, planner_id="scripted_fixture")


def test_paired_conditions_share_budget_sources_and_missing_slots():
    low, high = mapping(0), mapping(3)
    estimate = evidence("estimate", low.key, 10, kind=EvidenceKind.ESTIMATE, available_at=HISTORY.start - HOUR)
    masked = example_case("case-01", (InputSlot(low, fallback=estimate, priority=1), InputSlot(high, priority=8)))
    missing = example_case("case-02", (InputSlot(low, fallback=estimate, priority=1), InputSlot(high, priority=8)))
    wrong_site = evidence("wrong", replace(high.key, site_id="other-site"), 22, "catalog")
    corrected = evidence("aligned", high.key, 16, "archive")
    no_observations = EvidenceStore(source_order=("catalog", "archive"))
    one_observation = EvidenceStore((wrong_site, corrected), source_order=("catalog", "archive"))
    budget = Budget(max_tool_calls=2, max_planner_calls=3)

    def planner(view):
        assert view.priority_version == "fixture-priority"
        assert tuple(slot.slot for slot in view.slots) == (1, 0)
        assert "values" not in repr(view.as_dict()) and "scenario" not in view.as_dict()
        if view.condition == "C2":
            return [Proposal("lookup", 1, "catalog"), Proposal("lookup", 0, "catalog")]
        if not view.feedback:
            return Proposal("lookup", 1, "catalog")
        assert view.feedback[-1].checks in ((), ("wrong_site_id",))
        return Proposal("lookup", 1, "archive")

    paired = run_paired(cases=(masked, missing), store={"case-01": one_observation, "case-02": no_observations},
                        forecast=scripted_forecast, model_version=MODEL, budget=budget,
                        planner=planner, planner_id="scripted_fixture")
    assert set(paired) == {"case-01", "case-02"}
    for case_id, runs in paired.items():
        assert tuple(runs) == ("C0", "C1", "C2", "C3", "C4")
        assert len({run.snapshot.case_version for run in runs.values()}) == 1
        assert len({run.source_version for run in runs.values()}) == 1
        assert {run.budget for run in runs.values()} == {budget}
        assert all(run.snapshot.case_id == case_id and run.cost.model_forwards == 1 for run in runs.values())
        assert all(run.snapshot.inputs[0].status == InputStatus.ESTIMATE for run in runs.values())
        assert runs["C2"].cost.planner_calls == 1
        assert runs["C3"].cost.tool_calls == runs["C4"].cost.tool_calls == 2
        assert runs["C4"].planner_id == "scripted_fixture"
    assert paired["case-01"]["C3"].trace[0].checks[0].code == "wrong_site_id"
    assert paired["case-01"]["C3"].snapshot.inputs[1].status == InputStatus.UNKNOWN
    assert paired["case-01"]["C4"].snapshot.inputs[1].status == InputStatus.RETRIEVED
    assert paired["case-01"]["C4"].output.point == (26, 27)
    assert all(run.snapshot.inputs[1].status == InputStatus.UNKNOWN for run in paired["case-02"].values())


def test_deterministic_feedback_is_a_strong_equal_budget_control():
    low, high = mapping(0), mapping(3)
    case = example_case("fixed-feedback", (InputSlot(low, priority=1), InputSlot(high, priority=8)))
    wrong = evidence("wrong-site", replace(high.key, site_id="other-site"), 21, "catalog")
    right = evidence("checked-site", high.key, 16, "archive")
    store = EvidenceStore((wrong, right), source_order=("catalog", "archive"))
    budget = Budget(max_tool_calls=2, max_planner_calls=3)
    fixed = execute(case, store, "C3", budget=budget)
    feedback = execute(case, store, "C5", budget=budget)
    assert fixed.snapshot.inputs[1].status == InputStatus.UNKNOWN
    assert feedback.snapshot.inputs[1].status == InputStatus.RETRIEVED
    assert fixed.cost.tool_calls == feedback.cost.tool_calls == 2
    assert feedback.cost.planner_calls == 0
    assert feedback.planner_id == "deterministic_feedback_v1"
    assert feedback.trace[0].checks[0].code == "wrong_site_id"
    assert feedback.trace[1].proposal.source == "archive"


def test_source_feedback_prioritizes_a_working_source_across_gaps():
    low, high = mapping(0), mapping(3)
    case = example_case("cross-gap-feedback", (InputSlot(low, priority=1), InputSlot(high, priority=8)))
    records = tuple(
        item for i, slot in enumerate((low, high)) for item in (
            evidence(f"site-mismatch-{i}", replace(slot.key, site_id="other-site"), 99, "catalog"),
            evidence(f"checked-{i}", slot.key, 10 + i, "archive"),
        )
    )
    store = EvidenceStore(records, source_order=("catalog", "archive"))
    budget = Budget(max_tool_calls=3, max_planner_calls=3)
    local_feedback = execute(case, store, "C5", budget=budget)
    source_feedback = execute(case, store, "C6", budget=budget)
    assert [row.proposal.source for row in local_feedback.trace] == ["catalog", "archive", "catalog"]
    assert [row.proposal.source for row in source_feedback.trace] == ["catalog", "archive", "archive"]
    assert local_feedback.snapshot.inputs[0].status == InputStatus.UNKNOWN
    assert all(item.status == InputStatus.RETRIEVED for item in source_feedback.snapshot.inputs)
    assert source_feedback.cost.tool_calls == local_feedback.cost.tool_calls == 3
    assert source_feedback.cost.planner_calls == local_feedback.cost.planner_calls == 0
    assert replay(source_feedback, case=case, store=store, forecast=scripted_forecast,
                  model_version=MODEL) == source_feedback.output


def test_late_wrong_interval_and_fabricated_tool_values_are_rejected():
    slot = mapping(3)
    case = example_case("case-03", (InputSlot(slot),))
    late = evidence("late", slot.key, 99, "catalog", available_at=ORIGIN + HOUR)
    wrong_time = evidence("off-hour", replace(slot.key, interval=mapping(2).key.interval), 12, "archive")
    genuine = evidence("genuine", slot.key, 13, "archive")
    forged = replace(genuine, values=(716,))

    def lookup(_, source):
        if source == "catalog":
            return (late,)
        return (wrong_time, forged)

    store = EvidenceStore((late, wrong_time, genuine), source_order=("catalog", "archive"), lookup=lookup)

    def planner(view):
        if not view.feedback:
            return {"action": "lookup", "slot": 0, "source": "catalog"}
        assert view.feedback[0].outcome == "unavailable"
        assert view.feedback[0].checks == () and "late" not in repr(view.as_dict())
        if len(view.feedback) == 1:
            return {"action": "lookup", "slot": 0, "source": "archive"}
        return {"action": "estimate", "slot": 0, "values": [716]}

    run = execute(case, store, "C4", budget=Budget(max_idle_steps=4), planner=planner)
    assert run.trace[0].checks[0].code == "after_origin"
    assert [result.code for result in run.trace[1].checks] == ["wrong_interval", "unregistered_response"]
    assert run.trace[2].outcome == "invalid_proposal"
    assert run.cost.tool_calls == 2 and run.stop_reason == "planner_budget"
    assert run.snapshot.inputs[0].status == InputStatus.UNKNOWN
    assert run.output.point == (0, 1)


def test_original_lock_conflict_and_assigned_source_rank():
    slot = mapping(0)
    original = evidence("original", slot.key, 9, kind=EvidenceKind.ORIGINAL)
    estimate = evidence("estimate", slot.key, 10, kind=EvidenceKind.ESTIMATE)
    a = evidence("a", slot.key, 12)
    b = evidence("b", slot.key, 13, "backup")
    sources = ("archive", "backup")
    equal = EvidenceStore((a, b), source_order=sources)
    ranked = EvidenceStore((a, b), source_order=sources, source_priorities={"backup": 1})
    case = example_case("case-04", (InputSlot(slot, fallback=estimate),))
    assert execute(case, equal, "C0").snapshot.inputs[0].status == InputStatus.ESTIMATE
    conflict = execute(case, equal, "C3")
    assert conflict.trace[-1].outcome == "conflict"
    assert conflict.snapshot.inputs[0].status == InputStatus.CONFLICT
    assert conflict.snapshot.inputs[0].evidence is None
    assert execute(case, ranked, "C3").snapshot.inputs[0].evidence == a
    known = replace(case, slots=(InputSlot(slot, original=original),))
    locked = execute(known, equal, "C4", planner=lambda _: Proposal("lookup", 0, "archive"))
    assert locked.trace[0].outcome == "original_locked"
    assert locked.stop_reason == "no_progress" and locked.cost.tool_calls == 0
    assert locked.snapshot.inputs[0].evidence == original


def test_exact_temporal_rows_and_serialized_replay():
    slot = mapping(0)
    with pytest.raises(ValueError, match="observation times"):
        example_case("misaligned", (InputSlot(replace(slot, rows=(1,))),))
    case = example_case("case-05", (InputSlot(slot),))
    store = EvidenceStore((evidence("exact", slot.key, 15, available_at=ORIGIN),))
    run = execute(case, store, "C1")
    logged = json.loads(json.dumps(run.to_dict(), allow_nan=False))
    assert replay(logged, case=case, store=store, forecast=scripted_forecast, model_version=MODEL) == run.output
    with pytest.raises(ValueError, match="checkpoint"):
        replay(logged, case=case, store=store, forecast=scripted_forecast,
               model_version=replace(MODEL, checkpoint="different"))
    with pytest.raises(ValueError, match="input version"):
        replay(logged, case=replace(case, input_version="different"), store=store,
               forecast=scripted_forecast, model_version=MODEL)
    logged["trace"][0]["checks"][0]["code"] = "wrong_site_id"
    with pytest.raises(ValueError, match="frozen audit trace"):
        replay(logged, case=case, store=store, forecast=scripted_forecast, model_version=MODEL)


def test_frozen_diagnostic_checks_and_matched_explanation_ablations():
    slot = mapping(1)
    case = example_case("case-06", (InputSlot(slot),))
    store = EvidenceStore((evidence("accepted", slot.key, 20),))
    run = execute(case, store, "C1")
    training_interval = Interval(slot.key.interval.start - timedelta(days=365),
                                 slot.key.interval.end - timedelta(days=365))
    historical = evidence("training", replace(slot.key, interval=training_interval), 12, kind=EvidenceKind.ORIGINAL)
    reference = DiagnosticReference("matched_train_reference", ((0, historical),), ORIGIN - timedelta(days=100),
                                    "same site and hour on a training day")
    diagnostic = diagnose(run=run, request=DiagnosticRequest(reference.reference_id), reference=reference,
                          forecast=scripted_forecast, threshold=0.5)
    assert diagnostic.forecast_id == run.forecast_id
    assert diagnostic.replacement_snapshot_id != run.snapshot.snapshot_id
    assert run.output.point == (20, 21) and run.snapshot.inputs[0].evidence.values == (20,)
    assert diagnostic.point_delta == (-8.0, -8.0) and diagnostic.direction == "decrease"
    assert diagnostic.mappings == (slot,)
    claim = Claim("model_response", run.forecast_id, ("accepted",), diagnostic.diagnostic_id,
                  0, 2, "decrease", -8, "kWh")
    assert verify_claim(claim, run=run, diagnostics=(diagnostic,)).valid
    wrong = replace(claim, direction="increase", mean_delta=8, unit="degC")
    assert set(verify_claim(wrong, run=run, diagnostics=(diagnostic,)).errors) == {
        "direction_mismatch", "delta_mismatch", "unit_mismatch",
    }
    assert verify_claim(replace(claim, diagnostic_id="forged"), run=run,
                        diagnostics=(diagnostic,)).errors == ("diagnostic_not_run",)

    explain = {condition: run_explanation(run=run, condition=condition, references=(reference,),
               forecast=scripted_forecast, budget=Budget(), threshold=0.5) for condition in ("E0", "E1", "E2", "E3")}
    assert {result.forecast_id for result in explain.values()} == {run.forecast_id}
    assert {result.planner_id for result in explain.values()} == {"scripted_fixture"}
    assert [explain[condition].claims[0].kind for condition in explain] == [
        "source_fact", "diagnostic_response", "input_fact", "model_response",
    ]
    assert [result.cost.model_forwards for result in explain.values()] == [0, 1, 0, 1]
    assert [result.cost.planner_calls for result in explain.values()] == [1, 2, 1, 2]
    anonymous = explain["E1"].claims[0]
    assert not anonymous.evidence_ids and anonymous.diagnostic_id == diagnostic.diagnostic_id
    anonymous_score = score_claims(explain["E1"], run=run, diagnostics=(diagnostic,))
    assert anonymous_score["diagnostic_response_claims"] == anonymous_score["numerical_response_coverage"] == 1
    assert anonymous_score["unsupported_claims"] == anonymous_score["grounded_response_coverage"] == 0
    assert score_claims(explain["E3"], run=run, diagnostics=(diagnostic,))["grounded_response_coverage"] == 1
    assert "diagnostic_response_contains_attribution" in verify_claim(
        replace(anonymous, evidence_ids=("accepted",)), run=run, diagnostics=(diagnostic,),
    ).errors

    def anonymous_without_call(_):
        return {"action": "submit", "claims": [anonymous]}

    unseen = run_explanation(run=run, condition="E1", forecast=scripted_forecast,
                             budget=Budget(), planner=anonymous_without_call)
    unseen_score = score_claims(unseen, run=run, diagnostics=(diagnostic,))
    assert unseen_score["unsupported_claims"] == 1 and unseen_score["numerical_response_coverage"] == 0
    assert unseen_score["checks"][0]["errors"] == ["diagnostic_not_run"]

    def unverified(_):
        return {"action": "submit", "claims": [replace(wrong, diagnostic_id=None)]}

    ungrounded = run_explanation(run=run, condition="E1", forecast=scripted_forecast, budget=Budget(), planner=unverified)
    score = score_claims(ungrounded, run=run, diagnostics=(diagnostic,))
    assert score["direction_errors"] == score["numeric_errors"] == score["unsupported_model_response_claims"] == 1

    def draft(view):
        if not view.diagnostics:
            return {"action": "diagnose", "reference_id": reference.reference_id}
        return {"action": "submit", "claims": [wrong, claim]}

    guarded = run_explanation(run=run, condition="E3", references=(reference,), forecast=scripted_forecast,
                              budget=Budget(), threshold=0.5, planner=draft)
    assert guarded.cost.planner_calls == 2 and guarded.cost.model_forwards == 1
    assert guarded.raw_claims == (wrong, claim) and guarded.claims == (claim,)
    screened = score_claims(guarded, run=run, diagnostics=(diagnostic,))
    assert screened["draft_assertions"] == 2 and screened["asserted_claims"] == 1
    assert screened["draft_unsupported_claims"] == screened["guard_rejections"] == 1
    assert screened["draft_direction_errors"] == screened["draft_numeric_errors"] == 1
    assert screened["unsupported_claims"] == screened["direction_errors"] == screened["numeric_errors"] == 0
    assert screened["draft_grounded_response_coverage"] == screened["grounded_response_coverage"] == 1


def test_explanation_views_share_facts_and_hide_anonymous_field_links():
    slots = (mapping(0), mapping(2))
    case = example_case("case-views", tuple(
        InputSlot(slot, original=evidence(f"source-{index}", slot.key, 20 + index, kind=EvidenceKind.ORIGINAL))
        for index, slot in enumerate(slots)
    ))
    run = execute(case, EvidenceStore(), "C0")
    background = evidence("background", replace(slots[0].key, field="relativeHumidity", unit="percent"), 58)
    references = tuple(DiagnosticReference(
        f"unblinded-field-{index}",
        ((index, evidence(f"unblinded-record-{index}", replace(slot.key, interval=Interval(
            slot.key.interval.start - timedelta(days=365), slot.key.interval.end - timedelta(days=365),
        )), 12, kind=EvidenceKind.ORIGINAL)),),
        ORIGIN - timedelta(days=100), f"unblinded-basis-{index}",
    ) for index, slot in enumerate(slots))
    budget = Budget(max_planner_calls=4, max_diagnostic_calls=2)
    views = {}

    def planner(view):
        views.setdefault(view.condition, []).append(view)
        if view.references and not view.diagnostics:
            return {"action": "diagnose", "reference_id": view.references[0]["reference_id"], "start": 0, "end": 1}
        return {"action": "submit", "claims": [Claim("source_fact", view.forecast_id, ("source-0",))]}

    results = {condition: run_explanation(
        run=run, condition=condition, references=references, forecast=scripted_forecast, budget=budget,
        planner=planner, background=(background,),
    ) for condition in ("E0", "E1", "E2", "E3")}
    baseline = views["E0"][0]
    assert [fact["evidence_id"] for fact in baseline.facts] == ["source-0", "source-1", "background"]
    assert [fact["values"] for fact in baseline.facts] == [[20.0], [21.0], [58.0]]
    for initial, *_ in views.values():
        assert initial.facts == baseline.facts and initial.forecast_summary == baseline.forecast_summary
        assert initial.forecast_id == run.forecast_id
        assert initial.remaining_planner_calls == budget.max_planner_calls

    for condition in ("E0", "E2"):
        view, = views[condition]
        assert not view.references and not view.diagnostics and view.remaining_diagnostic_calls == 0
        assert results[condition].cost.diagnostic_calls == 0
    assert not baseline.mappings
    assert views["E2"][0].mappings == views["E3"][0].mappings
    assert [item["mapping"]["rows"] for item in views["E2"][0].mappings] == [[0], [2]]
    assert views["E3"][0].references[0]["slots"] == [0]
    assert views["E3"][-1].diagnostics[0]["evidence_ids"] == ["source-0"]

    first, response_view = views["E1"]
    assert first.remaining_diagnostic_calls == budget.max_diagnostic_calls
    assert response_view.remaining_diagnostic_calls == budget.max_diagnostic_calls - 1
    assert not first.mappings and not response_view.mappings
    assert all(set(ref) == {"reference_id"} and ref["reference_id"].startswith("ref-") for ref in first.references)
    result, = response_view.diagnostics
    assert set(result) == {"diagnostic_id", "request", "direction", "mean_delta", "threshold", "unit"}
    assert result["request"] == {"reference_id": first.references[0]["reference_id"], "start": 0, "end": 1}
    assert "unblinded-" not in json.dumps(response_view.as_dict())
    assert result["mean_delta"] == results["E1"].diagnostics[0].mean_delta

    run_explanation(run=run, condition="E1", references=reversed(references), forecast=scripted_forecast,
                    budget=budget, planner=planner, background=(background,))
    assert views["E1"][2].references == first.references


def test_reference_rejects_unobserved_slot_and_post_training_evidence():
    slot = mapping(1)
    historical = replace(slot.key, interval=Interval(HISTORY.start - 6 * HOUR, HISTORY.start - 5 * HOUR))
    training_cutoff = HISTORY.start - 2 * HOUR
    leaked = evidence("late-observation", historical, 22, kind=EvidenceKind.ORIGINAL, available_at=ORIGIN)
    reference = DiagnosticReference("late-ref", ((0, leaked),), training_cutoff, "same site and hour")
    request = DiagnosticRequest(reference.reference_id)
    known = example_case("case-07", (InputSlot(slot, original=evidence("obs", slot.key, 16, kind=EvidenceKind.ORIGINAL)),))
    run = execute(known, EvidenceStore(), "C0")
    with pytest.raises(ValueError, match="after_origin"):
        diagnose(run=run, request=request, reference=reference, forecast=scripted_forecast, threshold=0.5)
    run = execute(replace(known, slots=(InputSlot(slot),)), EvidenceStore(), "C0")
    with pytest.raises(ValueError, match="accepted retrieved input"):
        diagnose(run=run, request=request, reference=reference, forecast=scripted_forecast, threshold=0.5)


def test_grounded_background_fact_cannot_be_attributed_to_prediction():
    slot = mapping(0)
    run = execute(example_case("case-08", (InputSlot(slot),)), EvidenceStore(), "C0")
    humidity = evidence("unmodeled", replace(slot.key, field="relativeHumidity", unit="percent"), 58)

    def planner(view):
        assert view.forecast_summary["maximum"] == 1
        assert [fact["evidence_id"] for fact in view.facts] == ["unmodeled"]
        assert not view.mappings
        return {"action": "submit", "claims": [
            Claim("source_fact", view.forecast_id, ("unmodeled",)),
            Claim("input_fact", view.forecast_id, ("unmodeled",)),
        ]}

    result = run_explanation(run=run, condition="E3", forecast=scripted_forecast, budget=Budget(),
                             planner=planner, background=(humidity,))
    assert result.checks[0].valid
    assert result.checks[1].errors == ("evidence_not_mapped",)
    assert [claim.kind for claim in result.claims] == ["source_fact"]
    assert score_claims(result, run=run)["unsupported_claims"] == 0

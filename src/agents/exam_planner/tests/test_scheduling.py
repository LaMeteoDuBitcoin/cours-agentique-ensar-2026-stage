"""Placement réel, contraintes violées et intégration sans modèle ni réseau."""

from copy import deepcopy
from random import Random
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from ..agent import ExamPlannerPlugin
from ..tools import (
    format_exam_planning_response,
    generate_revision_schedule,
    process_planning_request,
    validate_revision_schedule,
)


def slot(day="2026-11-30", start="09:00", end="10:00"):
    return {"start": f"{day}T{start}", "end": f"{day}T{end}"}


def session(code="UE_A", start="09:00", end="09:25", minutes=25, day="2026-11-30"):
    return {"code_ue": code, "start": f"{day}T{start}",
            "end": f"{day}T{end}", "minutes": minutes}


@pytest.fixture
def request_data():
    return {
        "reference_date": "2026-11-30",
        "exams": {"UE_A": {"exam_date": "2026-12-02", "mastery_level": 2}},
        "availability": [slot()],
    }


def test_exact_work_and_no_terminal_break_without_mutation(request_data):
    original = deepcopy(request_data)
    allocation = {"UE_A": 50}
    result = generate_revision_schedule(request_data, allocation)
    assert result["status"] == "complete"
    assert result["sessions"] == [session(), session(start="09:30", end="09:55")]
    assert result["validation"]["status"] == "valid"
    assert request_data == original
    assert allocation == {"UE_A": 50}


def test_earliest_deadline_first_and_no_work_on_exam_day(request_data):
    request_data["exams"]["UE_B"] = {"exam_date": "2026-12-01", "mastery_level": 2}
    request_data["availability"] += [slot(day="2026-12-01"), slot(day="2026-12-02")]
    result = generate_revision_schedule(request_data, {"UE_A": 50, "UE_B": 50})
    assert result["status"] == "complete"
    assert [s["code_ue"] for s in result["sessions"]] == ["UE_B", "UE_B", "UE_A", "UE_A"]
    assert result["sessions"][-1]["start"] == "2026-12-01T09:30"


def test_missed_early_deadline_does_not_prevent_later_ue(request_data):
    request_data["exams"]["UE_B"] = {"exam_date": "2026-11-30", "mastery_level": 2}
    result = generate_revision_schedule(request_data, {"UE_A": 50, "UE_B": 25})
    assert result["status"] == "partial"
    assert result["remaining_minutes"] == {"UE_A": 0, "UE_B": 25}
    assert result["validation"]["status"] == "incomplete"


def test_short_sessions_at_ue_changes_still_require_breaks(request_data):
    request_data["exams"]["UE_B"] = dict(request_data["exams"]["UE_A"])
    request_data["availability"] = [slot(end="09:30")]
    result = generate_revision_schedule(request_data, {"UE_A": 10, "UE_B": 20})
    assert result["sessions"] == [session(end="09:10", minutes=10),
                                   session("UE_B", "09:15", "09:30", 15)]
    assert result["remaining_minutes"] == {"UE_A": 0, "UE_B": 5}


def test_long_break_and_daily_reset(request_data):
    request_data["availability"] = [slot(end="11:20"), slot(day="2026-12-01")]
    result = generate_revision_schedule(request_data, {"UE_A": 135})
    assert result["status"] == "complete"
    assert result["sessions"][4] == session(start="11:10", end="11:20", minutes=10)
    assert result["sessions"][5] == session(day="2026-12-01")


@pytest.mark.parametrize("gap_start,expected", [("09:27", "09:30"), ("09:35", "09:35")])
def test_break_can_be_satisfied_by_gap(request_data, gap_start, expected):
    request_data["availability"] = [slot(end="09:25"), slot(start=gap_start, end="10:00")]
    result = generate_revision_schedule(request_data, {"UE_A": 50})
    assert result["status"] == "complete"
    assert result["sessions"][1]["start"] == f"2026-11-30T{expected}"


def test_adjacent_slots_are_merged_before_placing_work(request_data):
    request_data["availability"] = [slot(start="09:10", end="09:30"), slot(end="09:10")]
    assert generate_revision_schedule(request_data, {"UE_A": 25})["sessions"] == [session()]


def test_daily_cap_is_shared_and_resets(request_data):
    request_data["session_parameters"] = {"max_daily_work_minutes": 30}
    request_data["availability"] = [slot(end="11:00"), slot(start="14:00", end="15:00"),
                                     slot(day="2026-12-01")]
    result = generate_revision_schedule(request_data, {"UE_A": 65})
    assert result["scheduled_minutes"] == 60
    assert result["remaining_minutes"] == {"UE_A": 5}


def test_huge_break_does_not_overflow(request_data):
    request_data["session_parameters"] = {
        "short_break_minutes": 10**400, "long_break_minutes": 10**400,
    }
    result = generate_revision_schedule(request_data, {"UE_A": 50})
    assert result["scheduled_minutes"] == 25
    assert result["validation"]["status"] == "incomplete"


@pytest.mark.parametrize("allocation", [{}, {"UE_A": True}, {"UE_A": -1},
                                         {"UE_A": 1.5}, {"UE_A": 25, "OTHER": 0}, None])
def test_invalid_allocations_rejected(request_data, allocation):
    assert generate_revision_schedule(request_data, allocation)["status"] == "invalid_input"


def test_budget_may_not_be_exceeded(request_data):
    request_data["total_minutes"] = 25
    assert generate_revision_schedule(request_data, {"UE_A": 26})["status"] == "invalid_input"


def test_missing_availability_has_structured_error(request_data):
    del request_data["availability"]
    request_data["total_minutes"] = 50
    assert generate_revision_schedule(request_data, {"UE_A": 50})["status"] == "missing_input"


@pytest.mark.parametrize("sessions,params", [
    ([session(minutes=True)], {}),
    ([session(end="09:20")], {}),
    ([session(end="09:30", minutes=30)], {}),
    ([session(code="UNKNOWN")], {}),
    ([session(start="08:30", end="08:55")], {}),
    ([session(day="2026-12-02")], {}),
    ([session(), session(start="09:20", end="09:45")], {}),
    ([session(), session(start="09:26", end="09:51")], {}),
    ([session(), session(start="09:30", end="09:55")], {"max_daily_work_minutes": 30}),
    ([session(), session(start="09:30", end="09:55")], {"sessions_before_long_break": 1}),
    ([session(start="9:00")], {}),
    ([{**session(), "extra": "ignored?"}], {}),
    ([session(start=None)], {}),
    ([None], {}),
    (None, {}),
])
def test_independent_validator_rejects_broken_sessions(request_data, sessions, params):
    request_data["session_parameters"] = params
    result = validate_revision_schedule(request_data, {"UE_A": 50}, sessions)
    assert result["status"] == "invalid"
    assert result["errors"]


def test_validator_distinguishes_unplaced_work_from_invalid_work(request_data):
    assert validate_revision_schedule(request_data, {"UE_A": 50}, [session()])["status"] == "incomplete"
    assert validate_revision_schedule(request_data, {"UE_A": 20}, [session()])["status"] == "invalid"
    assert validate_revision_schedule(request_data, {"UE_A": 0}, [])["status"] == "valid"


def test_manual_scores_do_not_claim_deadline_validation(request_data):
    del request_data["exams"]
    request_data["priority_scores"] = {"UE_A": 1}
    result = generate_revision_schedule(request_data, {"UE_A": 25})
    assert result["status"] == "complete"
    assert result["validation"]["deadlines_checked"] is False
    assert result["warnings"]


def test_integrated_response_contains_calendar_and_partial_remainder(request_data):
    request_data["availability"] = [slot(end="09:29")]
    request_data["exams"]["UE_B"] = dict(request_data["exams"]["UE_A"])
    result = process_planning_request(request_data, [])
    assert result["total_minutes"] == 25
    assert result["revision_schedule"]["status"] == "partial"
    response = format_exam_planning_response(result)
    assert "Planning partiel" in response
    assert "Reste à placer" in response
    assert "2026-11-30 09:00" in response


def test_old_budget_only_flow_has_no_calendar(request_data):
    del request_data["availability"]
    request_data["total_minutes"] = 50
    result = process_planning_request(request_data, [])
    assert result["revision_schedule"] is None
    assert "Planning" not in format_exam_planning_response(result)


def test_varied_requests_always_preserve_constraints_and_minutes(request_data):
    rng = Random(82)
    for _ in range(150):
        request_data["exams"] = {
            f"UE_{i}": {"exam_date": f"2026-12-0{rng.randint(1, 3)}", "mastery_level": 2}
            for i in range(rng.randint(1, 4))
        }
        request_data["availability"] = [slot(end="12:00"),
                                         slot(start="14:00", end="16:00"),
                                         slot(day="2026-12-01", end="12:00")]
        request_data["session_parameters"] = {
            "work_minutes": rng.randint(1, 40), "short_break_minutes": rng.randint(0, 5),
            "long_break_minutes": rng.randint(5, 20), "sessions_before_long_break": rng.randint(1, 5),
            "max_daily_work_minutes": rng.randint(40, 100),
        }
        allocation = {code: rng.randint(0, 100) for code in request_data["exams"]}
        result = generate_revision_schedule(request_data, allocation)
        assert result["validation"]["status"] in {"valid", "incomplete"}
        assert result["scheduled_minutes"] + sum(result["remaining_minutes"].values()) == sum(allocation.values())



@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_calendar_is_returned_even_when_rag_and_model_fail(store, model, request_data):
    store.side_effect = RuntimeError("RAG indisponible")
    model.return_value.invoke.side_effect = RuntimeError("SLM indisponible")
    result = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="Organise mes révisions")],
        "context_data": {"exam_planner": request_data},
        "current_agent": None, "next_agent": None,
    })
    response = result["messages"][0].content
    assert "Planning validé" in response
    assert "2026-11-30 09:00–09:25 : UE_A (25 min)" in response
    assert "2026-11-30 09:30–09:55 : UE_A (25 min)" in response



@patch("src.agents.exam_planner.scheduling.validate_revision_schedule")
def test_invalid_generated_sessions_are_not_published(validate, request_data):
    validate.return_value = {"status": "invalid", "errors": [{"message": "Contrainte violée"}]}
    result = generate_revision_schedule(request_data, {"UE_A": 25})
    assert result["status"] == "invalid_schedule"
    assert result["sessions"] == []
    assert result["remaining_minutes"] == {"UE_A": 25}

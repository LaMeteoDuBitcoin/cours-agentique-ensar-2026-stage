"""Contrat structuré : erreurs exploitables, invariants et raccordement réel."""

import json
from copy import deepcopy
from datetime import date
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from ..agent import ExamPlannerPlugin
from ..contracts import validate_planning_request
from ..tools import process_planning_request


@pytest.fixture
def request_data():
    return {
        "reference_date": "2026-11-30",
        "total_minutes": 480,
        "exams": {
            "UE_A": {"exam_date": "2026-12-02", "mastery_level": 4},
            "UE_B": {"exam_date": "2026-12-01", "mastery_level": 3},
            "UE_C": {"exam_date": "2026-12-01", "mastery_level": 2},
        },
    }


def test_json_contract_produces_independent_normalized_copy(request_data):
    request_data["availability"] = [
        {"start": "2026-11-30T09:00", "end": "2026-11-30T12:00"}
    ]
    original = deepcopy(request_data)
    result = validate_planning_request(json.loads(json.dumps(request_data)), require_availability=True)
    assert result["status"] == "valid"
    assert result["errors"] == []
    assert result["data"]["session_parameters"] == {
        "work_minutes": 25, "short_break_minutes": 5, "long_break_minutes": 15,
        "sessions_before_long_break": 4, "max_daily_work_minutes": 480,
    }
    result["data"]["exams"]["UE_A"]["mastery_level"] = 0
    assert request_data == original


def test_missing_fields_are_reported_together():
    result = validate_planning_request({"exams": {"UE_A": {}}})
    assert result["status"] == "missing_input"
    assert {error["field"] for error in result["errors"]} == {
        "total_minutes", "exams.UE_A.exam_date", "exams.UE_A.mastery_level"
    }
    assert result["data"] is None


def test_invalid_takes_precedence_over_missing_and_returns_no_partial_data():
    result = validate_planning_request({"total_minutes": True})
    assert result["status"] == "invalid_input"
    assert {error["code"] for error in result["errors"]} == {"invalid", "missing"}
    assert result["data"] is None


@pytest.mark.parametrize("request_value", [None, [], "480 minutes", 480])
def test_non_mapping_request_is_rejected(request_value):
    result = validate_planning_request(request_value)
    assert result["status"] == "invalid_input"
    assert result["errors"][0]["field"] == "request"


@pytest.mark.parametrize("field,value,error_field", [
    ("total_minutes", 0, "total_minutes"),
    ("total_minutes", -1, "total_minutes"),
    ("total_minutes", 480.0, "total_minutes"),
    ("total_minutes", "480", "total_minutes"),
    ("reference_date", "20261130", "reference_date"),
    ("reference_date", "2026-02-30", "reference_date"),
    ("reference_date", "2026-11-30T00:00", "reference_date"),
    ("exams", {}, "exams"),
    ("exams", {" UE_A": {}}, "exams. UE_A"),
    ("exams", {1: {}}, "exams.1"),
    ("exams", {"UE_A": {"exam_date": "2026-11-29", "mastery_level": 2}},
     "exams.UE_A.exam_date"),
    ("exams", {"UE_A": {"exam_date": "2026-12-01", "mastery_level": True}},
     "exams.UE_A.mastery_level"),
    ("exams", {"UE_A": {"exam_date": "2026-12-01", "mastery_level": 6}},
     "exams.UE_A.mastery_level"),
    ("exams", {"UE_A": {"exam_date": "2026-12-01", "mastery_level": "3"}},
     "exams.UE_A.mastery_level"),
])
def test_invalid_required_fields_have_precise_paths(request_data, field, value, error_field):
    request_data[field] = value
    result = validate_planning_request(request_data)
    assert result["status"] == "invalid_input"
    assert error_field in {error["field"] for error in result["errors"]}
    assert result["data"] is None


def test_python_reference_date_is_normalized_and_reaches_existing_calculations(request_data):
    request_data["reference_date"] = date(2026, 11, 30)
    result = process_planning_request(request_data, [])
    assert result["status"] == "success"
    assert result["reference_date"] == "2026-11-30"
    assert result["allocated_minutes"] == {"UE_A": 60, "UE_B": 180, "UE_C": 240}


def test_default_reference_is_local_today():
    result = validate_planning_request({"total_minutes": 10, "priority_scores": {"UE_A": 1}})
    assert result["data"]["reference_date"] == date.today().isoformat()


@pytest.mark.parametrize("scores", [{}, [], {"UE_A": True}, {"UE_A": "1"},
    {"UE_A": -1}, {"UE_A": float("nan")}, {"UE_A": float("inf")},
    {"UE_A": 0}, {"": 1}, {"UE_A": 10**400}])
def test_invalid_manual_scores_are_rejected(request_data, scores):
    del request_data["exams"]
    request_data["priority_scores"] = scores
    result = validate_planning_request(request_data)
    assert result["status"] == "invalid_input"
    assert result["data"] is None


def test_two_priority_sources_are_a_conflict(request_data):
    request_data["priority_scores"] = {"UE_A": 1}
    result = validate_planning_request(request_data)
    assert {error["code"] for error in result["errors"]} == {"conflict"}


@pytest.mark.parametrize("where", ["root", "exam", "slot", "parameters"])
def test_unknown_fields_are_not_silently_discarded(request_data, where):
    if where == "root":
        request_data["total_minute"] = 480
    elif where == "exam":
        request_data["exams"]["UE_A"]["mastery"] = 3
    elif where == "slot":
        request_data["availability"] = [{
            "start": "2026-11-30T09:00", "end": "2026-11-30T10:00", "finish": "10:00"
        }]
    else:
        request_data["session_parameters"] = {"work_minute": 25}
    result = validate_planning_request(request_data)
    assert any(error["code"] == "unknown" for error in result["errors"])
    assert result["data"] is None


def test_availability_is_optional_for_allocation_and_required_for_dated_planning(request_data):
    assert validate_planning_request(request_data)["status"] == "valid"
    result = validate_planning_request(request_data, require_availability=True)
    assert result["status"] == "missing_input"
    assert result["errors"][0]["field"] == "availability"


@pytest.mark.parametrize("slots", [
    [], "demain", [None], [{}],
    [{"start": "2026-11-30T10:00", "end": "2026-11-30T10:00"}],
    [{"start": "2026-11-30T11:00", "end": "2026-11-30T10:00"}],
    [{"start": "2026-11-30T23:00", "end": "2026-12-01T01:00"}],
    [{"start": "2026-11-29T09:00", "end": "2026-11-29T10:00"}],
    [{"start": "2026-11-30T09:00:00", "end": "2026-11-30T10:00"}],
    [{"start": "2026-11-30T09:00+01:00", "end": "2026-11-30T10:00+01:00"}],
    [{"start": "2026-11-30T9:00", "end": "2026-11-30T10:00"}],
])
def test_invalid_slots_are_rejected(request_data, slots):
    request_data["availability"] = slots
    result = validate_planning_request(request_data)
    assert result["status"] in {"invalid_input", "missing_input"}
    assert result["data"] is None


def test_overlap_is_detected_even_with_nested_unsorted_intervals(request_data):
    request_data["availability"] = [
        {"start": "2026-11-30T10:30", "end": "2026-11-30T11:00"},
        {"start": "2026-11-30T09:00", "end": "2026-11-30T12:00"},
        {"start": "2026-11-30T10:00", "end": "2026-11-30T10:15"},
    ]
    result = validate_planning_request(request_data)
    assert {error["field"] for error in result["errors"]} == {
        "availability.0", "availability.2"
    }
    assert all(error["code"] == "conflict" for error in result["errors"])


def test_adjacent_slots_are_valid_without_merging_or_changing_the_request(request_data):
    slots = [
        {"start": "2026-11-30T10:00", "end": "2026-11-30T11:00"},
        {"start": "2026-11-30T09:00", "end": "2026-11-30T10:00"},
    ]
    request_data["availability"] = slots
    result = validate_planning_request(request_data)
    assert result["status"] == "valid"
    assert result["data"]["availability"] == slots


@pytest.mark.parametrize("parameters", [
    [], {"work_minutes": 0}, {"work_minutes": True}, {"work_minutes": 25.0},
    {"short_break_minutes": -1}, {"long_break_minutes": 4},
    {"sessions_before_long_break": 0}, {"max_daily_work_minutes": 481},
    {"max_daily_work_minutes": 20}, {"work_minutes": None},
])
def test_session_limits_and_relationships_are_validated(request_data, parameters):
    request_data["session_parameters"] = parameters
    result = validate_planning_request(request_data)
    assert result["status"] in {"missing_input", "invalid_input"}
    assert result["data"] is None


def test_partial_session_parameters_are_filled_from_documented_defaults(request_data):
    request_data["session_parameters"] = {"work_minutes": 40, "max_daily_work_minutes": 240}
    data = validate_planning_request(request_data)["data"]
    assert data["session_parameters"]["work_minutes"] == 40
    assert data["session_parameters"]["max_daily_work_minutes"] == 240
    assert data["session_parameters"]["long_break_minutes"] == 15


@patch("src.agents.exam_planner.tools.allocate_revision_time")
@patch("src.agents.exam_planner.tools.compute_priority_scores")
def test_all_input_issues_stop_calculations(compute, allocate, request_data):
    request_data["availability"] = [{}]
    result = process_planning_request(request_data, [])
    assert result["status"] == "missing_input"
    assert len(result["errors"]) == 2
    compute.assert_not_called()
    allocate.assert_not_called()
    assert "allocated_minutes" not in result


@pytest.mark.parametrize("context", [None, {"exam_planner": None},
    {"exam_planner": []}, {"exam_planner": {"total_minute": 480}}])
@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_agent_rejects_malformed_context_before_rag_or_slm(store, model, context):
    output = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="Révisions")], "context_data": context,
        "current_agent": None, "next_agent": None,
    })
    assert output["current_agent"] == "exam_planner"
    store.assert_not_called()
    model.return_value.invoke.assert_not_called()
    assert output["messages"][0].content.startswith("[Agent exam_planner]")

"""Capacité, pauses, échéances et compatibilité avec tous les outils existants."""

from copy import deepcopy
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from ..agent import ExamPlannerPlugin
from ..availability import compute_availability_budget
from ..contracts import validate_planning_request
from ..tools import format_exam_planning_response, process_exam_planning, process_planning_request


def slot(day="2026-11-30", start="09:00", end="10:00"):
    return {"start": f"{day}T{start}", "end": f"{day}T{end}"}


@pytest.fixture
def planning_input():
    return {
        "reference_date": "2026-11-30",
        "exams": {"UE_A": {"exam_date": "2026-12-02", "mastery_level": 2}},
        "availability": [slot()],
    }


@pytest.mark.parametrize("end,work,pauses", [
    ("09:20", 20, 0), ("09:25", 25, 0), ("09:30", 25, 0),
    ("10:00", 50, 5), ("11:00", 100, 15), ("11:20", 110, 30),
])
def test_capacity_reserves_short_long_breaks_and_no_terminal_break(
    planning_input, end, work, pauses
):
    planning_input["availability"] = [slot(end=end)]
    result = compute_availability_budget(planning_input)
    assert result["status"] == "sufficient"
    assert result["usable_minutes"] == work
    assert result["reserved_break_minutes"] == pauses
    assert result["usable_minutes"] + pauses <= result["available_wall_minutes"]


def test_sorting_and_adjacent_merge_do_not_mutate_input(planning_input):
    planning_input["availability"] = [
        slot(start="09:25", end="09:50"), slot(end="09:25")
    ]
    original = deepcopy(planning_input)
    result = compute_availability_budget(planning_input)
    assert result["normalized_slots"] == [slot(end="09:50")]
    assert result["usable_minutes"] == 45
    assert planning_input == original


def test_gap_satisfies_rest_without_being_counted_as_available_work(planning_input):
    planning_input["availability"] = [
        slot(end="09:25"), slot(start="09:30", end="09:55")
    ]
    result = compute_availability_budget(planning_input)
    assert result["available_wall_minutes"] == 50
    assert result["usable_minutes"] == 50
    assert result["reserved_break_minutes"] == 0


def test_short_gap_does_not_reset_pause_requirement(planning_input):
    planning_input["availability"] = [
        slot(end="09:25"), slot(start="09:27", end="09:57")
    ]
    result = compute_availability_budget(planning_input)
    assert result["usable_minutes"] == 50
    assert result["reserved_break_minutes"] == 3


def test_long_break_cadence_is_carried_across_slots(planning_input):
    planning_input["availability"] = [
        slot(end="10:55"), slot(start="11:00", end="11:40")
    ]
    result = compute_availability_budget(planning_input)
    assert result["usable_minutes"] == 125
    assert result["reserved_break_minutes"] == 25


def test_daily_cap_is_shared_by_slots_and_resets_the_next_day(planning_input):
    planning_input["availability"] = [
        slot(end="12:00"), slot(start="14:00", end="18:00"),
        slot(day="2026-12-01", end="18:00"),
    ]
    planning_input["session_parameters"] = {"max_daily_work_minutes": 240}
    result = compute_availability_budget(planning_input)
    assert [day["work_minutes"] for day in result["daily_capacity"]] == [240, 240]
    assert result["usable_minutes"] == 480


def test_eight_hour_limit_is_work_time_excluding_pauses(planning_input):
    planning_input["availability"] = [slot(end="20:00")]
    result = compute_availability_budget(planning_input)
    assert result["available_wall_minutes"] == 660
    assert result["usable_minutes"] == 480
    assert result["reserved_break_minutes"] == 135


def test_explicit_budget_is_capped_without_overwriting_requested_amount(planning_input):
    planning_input["total_minutes"] = 480
    result = process_planning_request(planning_input, [])
    assert result["status"] == "success"
    assert result["requested_total_minutes"] == 480
    assert result["total_minutes"] == 50
    assert result["allocated_minutes"] == {"UE_A": 50}
    assert result["availability_budget"]["status"] == "limited"
    assert result["availability_budget"]["unavailable_minutes"] == 430
    assert "limité à 50" in format_exam_planning_response(result)


def test_smaller_requested_budget_does_not_use_all_capacity(planning_input):
    planning_input["total_minutes"] = 30
    result = compute_availability_budget(planning_input)
    assert result["requested_minutes"] == 30
    assert result["available_work_minutes"] == 50
    assert result["usable_minutes"] == 30


def test_budget_can_be_derived_from_availability(planning_input):
    assert validate_planning_request(planning_input)["status"] == "valid"
    result = process_planning_request(planning_input, [])
    assert result["requested_total_minutes"] is None
    assert result["total_minutes"] == 50
    assert result["allocated_minutes"] == {"UE_A": 50}


def test_exam_day_and_later_slots_are_excluded_without_exam_time(planning_input):
    planning_input["availability"] += [slot(day="2026-12-02"), slot(day="2026-12-03")]
    result = compute_availability_budget(planning_input)
    assert result["usable_minutes"] == 50
    assert len(result["excluded_slots"]) == 2
    assert result["capacity_by_ue"] == {"UE_A": 50}


@patch("src.agents.exam_planner.tools.allocate_revision_time")
def test_no_capacity_is_explicit_and_never_sent_to_positive_budget_allocator(allocate, planning_input):
    planning_input["availability"] = [slot(day="2026-12-02")]
    result = process_planning_request(planning_input, [])
    assert result["status"] == "insufficient_availability"
    assert result["total_minutes"] == 0
    assert "allocated_minutes" not in result
    allocate.assert_not_called()


def test_cumulative_deadlines_do_not_double_count_shared_capacity(planning_input):
    planning_input["exams"] = {
        "UE_A": {"exam_date": "2026-12-01", "mastery_level": 3},
        "UE_B": {"exam_date": "2026-12-01", "mastery_level": 3},
        "UE_C": {"exam_date": "2026-12-02", "mastery_level": 3},
    }
    planning_input["availability"] += [slot(day="2026-12-01")]
    result = process_planning_request(planning_input, [])
    assert result["total_minutes"] == 100
    assert result["availability_budget"]["capacity_by_ue"] == {
        "UE_A": 50, "UE_B": 50, "UE_C": 100
    }
    check = result["deadline_capacity_check"]
    assert check["status"] == "violated"
    assert check["checks"][0]["allocated_minutes"] == 80  # 40 + 40, capacité partagée = 50.
    assert check["checks"][0]["available_minutes"] == 50
    assert "répartition à revoir" in format_exam_planning_response(result)


def test_same_day_exam_has_no_capacity_even_though_priority_is_finite(planning_input):
    planning_input["exams"]["UE_A"]["exam_date"] = "2026-11-30"
    result = process_planning_request(planning_input, [])
    assert result["status"] == "insufficient_availability"


def test_manual_priority_mode_without_deadlines_is_explicitly_unchecked(planning_input):
    del planning_input["exams"]
    planning_input["priority_scores"] = {"UE_A": 1}
    result = process_planning_request(planning_input, [])
    assert result["status"] == "success"
    assert result["deadline_capacity_check"]["status"] == "not_checked"
    assert any("Échéances absentes" in warning for warning in result["warnings"])


def test_old_keyword_interface_accepts_new_availability_and_session_parameters():
    result = process_exam_planning(
        "", [], reference_date="2026-11-30", priority_scores={"UE_A": 1},
        availability=[slot()], session_parameters={"short_break_minutes": 0},
    )
    assert result["status"] == "success"
    assert result["total_minutes"] == 60


@pytest.mark.parametrize("updates", [
    {"availability": []},
    {"availability": [slot(), slot()]},
    {"availability": [slot(start="11:00", end="10:00")]},
    {"session_parameters": {"max_daily_work_minutes": 481}},
    {"total_minutes": False},
])
def test_invalid_inputs_use_existing_structured_errors(planning_input, updates):
    result = compute_availability_budget({**planning_input, **updates})
    assert result["status"] == "invalid_input"
    assert result["errors"]
    assert "usable_minutes" not in result


def test_budget_and_availability_cannot_both_be_missing(planning_input):
    del planning_input["availability"]
    result = process_planning_request(planning_input, [])
    assert result["status"] == "missing_input"
    assert any(error["field"] == "total_minutes" for error in result["errors"])


def test_valid_long_pauses_cannot_overflow_datetime(planning_input):
    planning_input["session_parameters"] = {"long_break_minutes": 10**400,
                                              "short_break_minutes": 10**400}
    planning_input["availability"] = [slot(end="09:25"), slot(start="10:00", end="11:00")]
    result = compute_availability_budget(planning_input)
    assert result["usable_minutes"] == 25


def test_all_existing_tools_remain_compatible_with_capacity(planning_input):
    doc = Document(page_content="- Projet : 50%\n- Écrit : 50%", metadata={
        "code_ue": "UE_A", "source": "UE_A.md", "section_title": "Modalités d'Évaluation"
    })
    result = process_planning_request(planning_input, [doc])
    assert result["priority_scores"] == {"UE_A": 2}
    assert result["allocated_minutes"] == {"UE_A": 50}
    assert result["deadline_capacity_check"]["status"] == "passed"
    assert result["evaluation_requirements"]["UE_A"]["status"] == "complete"


@pytest.mark.parametrize("budget,scores", [
    (480, {"UE_A": 1e308}), (480, {"UE_A": 1e308, "UE_B": 1e308}),
    (10**400, {"UE_A": 1}),
])
def test_valid_contract_cannot_overflow_allocator(budget, scores):
    result = process_planning_request({"total_minutes": budget, "priority_scores": scores}, [])
    assert result["status"] == "success"
    assert sum(result["allocated_minutes"].values()) == budget


@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_agent_receives_capacity_and_evaluations_in_same_flow(store, model, planning_input):
    doc = Document(page_content="- Projet : 100%", metadata={
        "code_ue": "UE_A", "source": "UE_A.md", "section_title": "Modalités d'Évaluation"
    })
    store.return_value.as_retriever.return_value.invoke.return_value = [doc]
    model.return_value.invoke.return_value = AIMessage(content="Répartition calculée.")
    result = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="Révisions")], "context_data": {"exam_planner": planning_input},
        "current_agent": None, "next_agent": None,
    })
    prompt = model.return_value.invoke.call_args.args[0][0].content
    assert "'availability_budget':" in prompt
    assert "'usable_minutes': 50" in prompt
    assert "'evaluation_requirements':" in prompt
    assert "'modalities': ['project']" in prompt
    assert "UE_A : 50 min" in result["messages"][0].content


@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_initialization_failure_of_rag_preserves_deterministic_fallback(store, model, planning_input):
    store.side_effect = RuntimeError("RAG indisponible")
    model.return_value.invoke.side_effect = RuntimeError("SLM indisponible")
    result = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="Révisions")], "context_data": {"exam_planner": planning_input},
        "current_agent": None, "next_agent": None,
    })
    assert "UE_A : 50 min" in result["messages"][0].content

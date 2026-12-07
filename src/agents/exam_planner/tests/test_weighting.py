"""Pondération traçable et compatibilité avec tout le flux du planificateur."""

from copy import deepcopy
from datetime import date
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from ..agent import ExamPlannerPlugin
from ..contracts import validate_planning_request
from ..priorities import compute_priority_scores
from ..tools import process_planning_request


def evaluation(code, text, source=None):
    return Document(page_content=text, metadata={
        "code_ue": code, "source": source or f"{code}.md",
        "section_title": "Modalités d'Évaluation", "chunk_id": f"{code}_4",
    })


@pytest.fixture
def inputs():
    return {
        "reference_date": "2026-11-30", "total_minutes": 480,
        "exams": {
            "UE_A": {"exam_date": "2026-12-02", "mastery_level": 2, "assessment_label": "Écrit"},
            "UE_B": {"exam_date": "2026-12-02", "mastery_level": 2, "assessment_label": "Oral"},
        },
    }


@pytest.fixture
def documents():
    return [
        evaluation("UE_A", "- Écrit : 25%\n- Projet : 75%"),
        evaluation("UE_B", "- Oral : 75%\n- Projet : 25%"),
    ]


def test_selected_percentages_change_real_priorities_and_allocation(inputs, documents):
    original = deepcopy(inputs)
    result = process_planning_request(inputs, documents)
    assert result["status"] == "success"
    assert result["priority_weighting"]["status"] == "applied"
    assert result["priority_scores"] == {"UE_A": 0.5, "UE_B": 1.5}
    assert result["allocated_minutes"] == {"UE_A": 120, "UE_B": 360}
    assert sum(result["allocated_minutes"].values()) == 480
    detail = result["priority_weighting"]["details"]["UE_A"]
    assert detail["documented_factor"] == detail["applied_factor"] == 0.25
    assert detail["basis"] == "percent"
    assert detail["selected_assessment"]["sources"][0]["source"] == "UE_A.md"
    assert inputs == original


def test_complete_coefficients_are_normalized_within_each_ue(inputs):
    docs = [
        evaluation("UE_A", "- Écrit (coefficient 1)\n- Projet (coefficient 3)"),
        evaluation("UE_B", "- Oral (coefficient 30)\n- Projet (coefficient 10)"),
    ]
    result = process_planning_request(inputs, docs)
    assert result["priority_weighting"]["status"] == "applied"
    assert result["allocated_minutes"] == {"UE_A": 120, "UE_B": 360}
    assert result["priority_weighting"]["details"]["UE_A"]["basis"] == "coefficient_share"
    # L'extracteur ne change pas les faits : la part calculée est dans le diagnostic.
    assert result["evaluation_requirements"]["UE_A"]["assessments"][0]["weight_percent"] is None


def test_percentages_and_coefficients_must_agree(inputs, documents):
    documents[0] = evaluation("UE_A", "- Écrit (coefficient 3) : 25%\n- Projet (coefficient 1) : 75%")
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert result["allocated_minutes"] == {"UE_A": 240, "UE_B": 240}
    assert any("contredisent" in warning for warning in result["warnings"])


def test_consistent_percentages_and_coefficients_use_percentages(inputs, documents):
    documents[0] = evaluation("UE_A", "- Écrit (coefficient 1) : 25%\n- Projet (coefficient 3) : 75%")
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"]["status"] == "applied"
    assert result["priority_weighting"]["details"]["UE_A"]["basis"] == "percent"


def test_missing_document_for_one_ue_preserves_neutral_weights_for_all(inputs, documents):
    result = process_planning_request(inputs, documents[:1])
    weighting = result["priority_weighting"]
    assert weighting["status"] == "neutral_fallback"
    assert weighting["weights"] == {"UE_A": 1, "UE_B": 1}
    assert weighting["details"]["UE_A"]["documented_factor"] == 0.25
    assert weighting["details"]["UE_A"]["applied_factor"] == 1
    assert result["priority_scores"] == {"UE_A": 2, "UE_B": 2}
    assert result["allocated_minutes"] == {"UE_A": 240, "UE_B": 240}


def test_multiple_assessments_require_explicit_selection(inputs, documents):
    del inputs["exams"]["UE_A"]["assessment_label"]
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert result["priority_weighting"]["details"]["UE_A"]["candidate_labels"] == ["Écrit", "Projet"]
    assert any("assessment_label" in warning for warning in result["warnings"])


def test_single_main_assessment_can_be_selected_without_a_label(inputs):
    for exam in inputs["exams"].values():
        del exam["assessment_label"]
    docs = [evaluation(code, "- Projet : 100%") for code in inputs["exams"]]
    result = process_planning_request(inputs, docs)
    assert result["priority_weighting"]["status"] == "applied"
    assert result["priority_weighting"]["weights"] == {"UE_A": 1, "UE_B": 1}


@pytest.mark.parametrize("text", [
    "- Écrit : 25%",  # Pas de renormalisation d'un extrait incomplet.
    "- Écrit (coefficient 1)\n- Projet",  # Coefficient du projet absent.
    "- Écrit : 25%\n- Projet sans soutenance : 75%",  # Ambiguïté signalée.
    "- Écrit : 25%\n- Écrit : 50%",  # Versions contradictoires.
])
def test_partial_or_conflicting_weights_do_not_modify_scores(inputs, documents, text):
    documents[0] = evaluation("UE_A", text)
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert result["allocated_minutes"] == {"UE_A": 240, "UE_B": 240}


def test_selection_in_other_session_is_not_used_implicitly(inputs, documents):
    inputs["exams"]["UE_A"]["assessment_label"] = "Rattrapage : Oral"
    documents[0] = evaluation("UE_A", "- Écrit : 100%\n- Rattrapage : Oral : 100%")
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert result["priority_weighting"]["details"]["UE_A"]["selected_assessment"] is None


def test_resit_weight_is_not_compared_to_main_grade_weights(inputs, documents):
    inputs["exams"]["UE_A"].update(assessment_label="Rattrapage : Oral", assessment_session="resit")
    documents[0] = evaluation("UE_A", "- Écrit : 100%\n- Rattrapage : Oral : 100%")
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert any("rattrapage" in warning for warning in result["warnings"])


@pytest.mark.parametrize("field,value", [
    ("assessment_label", ""), ("assessment_label", " Écrit"),
    ("assessment_label", 1), ("assessment_session", "exam"), ("assessment_session", True),
])
def test_invalid_selection_is_rejected_by_existing_contract(inputs, field, value):
    inputs["exams"]["UE_A"][field] = value
    result = validate_planning_request(inputs)
    assert result["status"] == "invalid_input"
    assert f"exams.UE_A.{field}" in {e["field"] for e in result["errors"]}


@pytest.mark.parametrize("weights", [
    {}, {"UE_A": True, "UE_B": 1}, {"UE_A": -1, "UE_B": 1},
    {"UE_A": 2, "UE_B": 1}, {"UE_A": float("nan"), "UE_B": 1},
])
def test_score_tool_rejects_incompatible_weights(inputs, weights):
    with pytest.raises(ValueError):
        compute_priority_scores(inputs["exams"], date(2026, 11, 30), evaluation_weights=weights)


def test_manual_scores_are_not_reweighted(inputs, documents):
    del inputs["exams"]
    inputs["priority_scores"] = {"UE_A": 1, "UE_B": 1}
    result = process_planning_request(inputs, documents)
    assert result["priority_weighting"] is None
    assert result["allocated_minutes"] == {"UE_A": 240, "UE_B": 240}


def test_budget_and_deadline_checks_use_weighted_allocation(inputs, documents):
    inputs["availability"] = [{"start": "2026-11-30T09:00", "end": "2026-11-30T10:00"}]
    result = process_planning_request(inputs, documents)
    assert result["total_minutes"] == 50
    assert result["allocated_minutes"] == {"UE_A": 13, "UE_B": 37}
    assert result["deadline_capacity_check"]["checks"][0]["allocated_minutes"] == 50
    assert result["deadline_capacity_check"]["status"] == "passed"


@patch("src.agents.exam_planner.tools.allocate_revision_time")
def test_all_selected_weights_zero_is_handled_without_calling_allocator(allocate, inputs):
    inputs["exams"]["UE_B"]["assessment_label"] = "Écrit"
    docs = [evaluation(code, "- Écrit : 0%\n- Projet : 100%") for code in inputs["exams"]]
    result = process_planning_request(inputs, docs)
    assert result["status"] == "no_revision_priority"
    assert "allocated_minutes" not in result
    allocate.assert_not_called()


def test_zero_weight_does_not_receive_a_revision_share(inputs, documents):
    documents[0] = evaluation("UE_A", "- Écrit : 0%\n- Projet : 100%")
    result = process_planning_request(inputs, documents)
    assert result["allocated_minutes"] == {"UE_A": 0, "UE_B": 480}


@pytest.mark.parametrize("slm_available", [True, False])
@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_node_retrieves_before_weighting_real_calculations(
    store, model, slm_available, inputs, documents
):
    store.return_value.as_retriever.return_value.invoke.return_value = documents
    if slm_available:
        model.return_value.invoke.return_value = AIMessage(content="Répartition pondérée.")
    else:
        model.return_value.invoke.side_effect = RuntimeError("SLM indisponible")
    result = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="Mes révisions")],
        "context_data": {"exam_planner": inputs}, "current_agent": None, "next_agent": None,
    })
    text = result["messages"][0].content
    assert "UE_A : 120 min; UE_B : 360 min" in text
    prompt = model.return_value.invoke.call_args.args[0][0].content
    assert "'priority_weighting': {'status': 'applied'" in prompt
    assert "'priority_scores': {'UE_A': 0.5, 'UE_B': 1.5}" in prompt


def test_tiny_documentary_weight_falls_back_instead_of_crashing(inputs, documents):
    inputs["exams"]["UE_A"]["exam_date"] = "9999-12-31"
    documents[0] = evaluation(
        "UE_A", "- Écrit (coefficient " + "0." + "0" * 320 + "1)\n- Projet (coefficient 1)"
    )
    result = process_planning_request(inputs, documents)
    assert result["status"] == "success"
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert result["priority_scores"]["UE_A"] > 0
    assert sum(result["allocated_minutes"].values()) == 480
    assert any("précision numérique" in warning for warning in result["warnings"])


def test_positive_percentage_underflow_is_not_interpreted_as_explicit_zero(inputs, documents):
    tiny = "0." + "0" * 322 + "1"
    documents[0] = evaluation("UE_A", f"- Écrit : {tiny}%\n- Projet : 100%")
    result = process_planning_request(inputs, documents)
    assert result["status"] == "success"
    assert result["priority_weighting"]["status"] == "neutral_fallback"
    assert result["allocated_minutes"] == {"UE_A": 240, "UE_B": 240}



def test_documented_priority_allocation_is_preserved_by_single_schedule(inputs, documents):
    inputs["availability"] = [{"start": "2026-11-30T09:00", "end": "2026-11-30T20:00"}]
    result = process_planning_request(inputs, documents)
    assert result["priority_scores"] == {"UE_A": 0.5, "UE_B": 1.5}
    assert result["allocated_minutes"] == {"UE_A": 120, "UE_B": 360}
    schedule = result["revision_schedule"]
    assert schedule["status"] == "complete"
    assert schedule["validation"]["scheduled_by_ue"] == result["allocated_minutes"]
    assert "alternatives" not in schedule

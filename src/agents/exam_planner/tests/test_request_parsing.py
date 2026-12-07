"""Helpers repris du binôme et adaptés au contrat unique, sans modèle ni réseau."""

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from ..agent import ExamPlannerPlugin
from ..tools import (
    extract_evaluations,
    find_syllabus_file,
    format_duration,
    load_ue_info,
    parse_budget_minutes,
    parse_student_request,
    process_exam_planning,
    structure_student_request,
)


def test_original_binome_mastery_formats_remain_available():
    parsed = parse_student_request(
        "SD_212 maîtrise 2, SSI_107 : 4/5, TC_101 (3) poids 40%, MGT_211"
    )
    assert parsed["SD_212"]["maitrise"] == 2
    assert parsed["SSI_107"]["maitrise"] == 4
    assert parsed["TC_101"] == {"maitrise": 3, "poids_epreuve": 0.4}
    assert parsed["MGT_211"]["maitrise"] is None


@pytest.mark.parametrize("query,expected", [
    ("j'ai 10h", 600), ("il me reste 2h30 avant l'examen", 150),
    ("1,5 heure", 90), ("3 heures de libre", 180), ("600 minutes", 600),
    ("90 min", 90), ("2h30 min", 150), ("SD_212 maîtrise 2", None),
])
def test_original_binome_budget_formats_are_preserved(query, expected):
    assert parse_budget_minutes(query) == expected


@pytest.mark.parametrize("query", ["10h ou 90 min", "2h99", "0,001h", "1,5h30"])
def test_ambiguous_or_imprecise_budgets_are_not_silently_rounded(query):
    with pytest.raises(ValueError):
        parse_budget_minutes(query)


@pytest.mark.parametrize("query", [
    "SD_212 maîtrise 2, SD_212 maîtrise 4, 10h",
    "SD_212 le 2026-12-10, SD_212 le 2026-12-11, 10h",
    "SD_212 le 2026-12-10 ou 2026-12-11, 10h",
])
def test_conflicting_declarations_are_reported(query):
    result = process_exam_planning(query, [], reference_date="2026-11-30")
    assert result["status"] == "invalid_input"
    assert result["errors"][0]["field"] == "query"
    assert "allocated_minutes" not in result


def test_missing_deadlines_are_requested_instead_of_using_another_formula():
    result = process_exam_planning("SD_212 maîtrise 2 et SSI_107 maîtrise 4, 10h", [])
    assert result["status"] == "missing_input"
    assert {e["field"] for e in result["errors"]} == {
        "exams.SD_212.exam_date", "exams.SSI_107.exam_date"
    }
    assert "allocated_minutes" not in result


def test_negative_mastery_is_not_parsed_as_positive():
    result = process_exam_planning("SD_212 maîtrise -2 le 2026-12-02, 10h", [],
                                   reference_date="2026-11-30")
    assert result["status"] == "invalid_input"
    assert any(e["field"] == "exams.SD_212.mastery_level" for e in result["errors"])


def test_date_after_colon_is_not_mistaken_for_mastery():
    request = structure_student_request("SD_212 : 2026-12-02, 10h")["request"]
    assert request["exams"]["SD_212"]["mastery_level"] is None
    assert request["exams"]["SD_212"]["exam_date"] == "2026-12-02"


def test_lowercase_codes_and_repeated_consistent_fields_can_be_combined():
    parsed = structure_student_request("sd_212 maîtrise 2, SD_212 le 2026-12-02, 10h")
    assert parsed["request"]["exams"] == {
        "SD_212": {"mastery_level": 2, "exam_date": "2026-12-02"}
    }


def test_explicit_dates_route_to_canonical_deadline_priority_and_allocator():
    result = process_exam_planning(
        "SD_212 maîtrise 2 le 2026-12-02, SSI_107 maîtrise 4 le 2026-12-01, 10h",
        [], reference_date=date(2026, 11, 30),
    )
    assert result["status"] == "success"
    assert result["priority_scores"] == {"SD_212": 2, "SSI_107": 2}
    assert result["allocated_minutes"] == {"SD_212": 300, "SSI_107": 300}
    assert result["revision_schedule"] is None


def test_free_text_weight_does_not_override_documented_weight():
    doc = Document(page_content="## 4. Modalités d'Évaluation\n- Écrit : 100%", metadata={
        "code_ue": "SD_212", "source": "SD_212.md"
    })
    result = process_exam_planning(
        'SD_212 maîtrise 2 le 2026-12-02 épreuve "Écrit" poids 20%, 10h',
        [doc], reference_date="2026-11-30",
    )
    assert result["priority_weighting"]["weights"] == {"SD_212": 1}
    assert result["request_extraction"]["declared"]["SD_212"]["poids_epreuve"] == 0.2
    assert any("poids déclaré" in message for message in result["warnings"])


def test_syllabus_adapter_uses_common_extractor_and_excludes_bibliography():
    content = ("# Syllabus : Test\n\n## 4. Modalités d'Évaluation\n"
               "- Projet : 50%\n- Épreuve écrite : 50%\n\n## 5. Biblio\n- Livre : 10%\n")
    assessments = extract_evaluations(content)
    assert [a["poids"] for a in assessments] == [0.5, 0.5]
    assert assessments[0]["sources"][0]["source"] is None


def test_optional_local_loader_preserves_real_facts_and_provenance():
    root = Path(__file__).resolve().parents[4]
    directory = str(root / "data/syllabus")
    info = load_ue_info("SD_212", directory)
    assert info["ects"] == 7
    assert [a["poids"] for a in info["evaluations"]] == [0.5, 0.5]
    assert info["evaluations"][0]["sources"][0]["source"] == "SD_212_Modelisation_Statistique.md"
    assert find_syllabus_file("../SD_212", directory) is None


def test_local_syllabus_ambiguity_is_not_resolved_by_filename_order(tmp_path):
    (tmp_path / "SD_212_A.md").write_text("A")
    (tmp_path / "SD_212_B.md").write_text("B")
    with pytest.raises(ValueError, match="Plusieurs syllabus"):
        find_syllabus_file("SD_212", str(tmp_path))


@pytest.mark.parametrize("minutes,expected", [(45, "45 min"), (60, "1h"), (270, "4h30")])
def test_binome_duration_formatter_is_preserved(minutes, expected):
    assert format_duration(minutes) == expected


@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_raw_french_request_with_explicit_future_date_reaches_same_agent_flow(store, model):
    store.side_effect = RuntimeError("RAG indisponible")
    model.return_value.invoke.side_effect = RuntimeError("SLM indisponible")
    result = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="SD_212 maîtrise 2 le 2099-12-02, 90 min")],
        "context_data": {}, "current_agent": None, "next_agent": None,
    })
    assert "SD_212 : 90 min" in result["messages"][0].content


@pytest.mark.parametrize("query", [
    "SD_212 maîtrise 2 niveau 4, 10h",
    "SD_212 poids 40% poids 60%, 10h",
])
def test_contradictions_within_one_segment_are_also_rejected(query):
    assert process_exam_planning(query, [])["status"] == "invalid_input"

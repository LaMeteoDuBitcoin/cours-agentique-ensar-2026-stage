"""Extraction locale des évaluations et raccordement, sans RAG/SLM réels."""

from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from src.core.ingestion import load_and_chunk_syllabus

from ..agent import ExamPlannerPlugin
from ..evaluations import extract_exam_requirements
from ..tools import format_exam_planning_response, process_exam_planning


@pytest.fixture
def make_doc():
    def build(text, code="UE_A", source="syllabus.md", chunk_id="UE_A_4", **metadata):
        return Document(page_content=text, metadata={
            "code_ue": code, "source": source, "chunk_id": chunk_id,
            "section_title": "4. Modalités d'Évaluation", **metadata,
        })
    return build


def test_project_and_written_exam_are_distinct_with_exact_sources(make_doc):
    doc = make_doc("- Projet sur données réelles : 50%\n- Épreuve terminale écrite : 50%")
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert result["warnings"] == []
    project, written = result["assessments"]
    assert project["modalities"] == ["project"]
    assert written["modalities"] == ["written"]
    assert [a["weight_percent"] for a in result["assessments"]] == [50, 50]
    assert project["coefficient"] is None
    assert project["sources"] == [{
        "source": "syllabus.md", "chunk_id": "UE_A_4",
        "section_title": "4. Modalités d'Évaluation",
        "excerpt": "- Projet sur données réelles : 50%",
    }]


def test_oral_practical_and_mixed_modalities_are_explicit(make_doc):
    doc = make_doc("- Projet et soutenance orale : 60%\n- TP noté : 40%")
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert result["assessments"][0]["modalities"] == ["oral", "project"]
    assert result["assessments"][1]["modalities"] == ["practical"]


def test_coefficients_and_decimal_percentages_are_kept_without_conversion(make_doc):
    doc = make_doc("- Oral (coefficient 2,5) : 37,5 %\n- Projet (coeff. 4) : 62,5%")
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert [a["coefficient"] for a in result["assessments"]] == [2.5, 4]
    assert [a["weight_percent"] for a in result["assessments"]] == [37.5, 62.5]


def test_coefficient_does_not_imply_a_percentage(make_doc):
    result = extract_exam_requirements([make_doc("- Projet, coefficient 2")], ["UE_A"])["UE_A"]
    assert result["status"] == "partial"
    assert result["assessments"][0]["coefficient"] == 2
    assert result["assessments"][0]["weight_percent"] is None


def test_resit_is_separate_and_excluded_from_main_weights(make_doc):
    doc = make_doc("- Projet : 50%\n- Écrit : 50%\n- Rattrapage : écrit : 100%")
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert [a["session"] for a in result["assessments"]] == ["main", "main", "resit"]


def test_missing_resit_weight_is_not_inferred(make_doc):
    doc = make_doc("- Écrit : 100%\n- Rattrapage : oral")
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert result["assessments"][1]["weight_percent"] is None


def test_other_ues_and_other_sections_cannot_fill_missing_evaluations(make_doc):
    docs = [
        make_doc("- Projet : 100%", code="UE_B"),
        make_doc("- Écrit : 100%", section_title="3. Compétences Visées"),
        Document(page_content="- Écrit : 100%", metadata={}),
    ]
    result = extract_exam_requirements(docs, ["UE_A"])
    assert set(result) == {"UE_A"}
    assert result["UE_A"]["status"] == "missing"
    assert result["UE_A"]["assessments"] == []
    assert result["UE_A"]["warnings"]


def test_full_markdown_only_uses_evaluation_section(make_doc):
    doc = make_doc("""# Syllabus
## 1. Description
Projet : 80%
## 4. Modalités d’Évaluation
- Écrit : 100%
## 5. Bibliographie
- Projet : 50%
""", section_title="En-tête & Informations Générales")
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert len(result["assessments"]) == 1
    assert result["assessments"][0]["modalities"] == ["written"]


def test_duplicates_merge_provenance_without_counting_weights_twice(make_doc):
    first = make_doc("- Projet : 100%")
    second = make_doc("- Projet : 100%", source="copie.md", chunk_id="copie_4")
    result = extract_exam_requirements([first, first, second], ["UE_A"])["UE_A"]
    assert result["status"] == "complete"
    assert len(result["assessments"]) == 1
    assert len(result["assessments"][0]["sources"]) == 2


def test_conflicting_versions_are_kept_and_not_arbitrated(make_doc):
    first = make_doc("- Projet : 50%", source="v1.md")
    second = make_doc("- Projet : 60%", source="v2.md")
    result = extract_exam_requirements([first, second], ["UE_A"])["UE_A"]
    assert result["status"] == "conflict"
    assert {a["weight_percent"] for a in result["assessments"]} == {50, 60}
    assert all(a["sources"] for a in result["assessments"])


def test_total_above_100_is_a_conflict(make_doc):
    doc = make_doc("- Projet : 70%\n- Oral : 50%")
    assert extract_exam_requirements([doc], ["UE_A"])["UE_A"]["status"] == "conflict"


@pytest.mark.parametrize("line", [
    "- Projet : -20%", "- Projet : 120%", "- Projet : 50% ou 100%", "- Projet : 50%",
    "- Évaluation spécifique : 100%", "- Examen de réglementation : 100%",
    "- Projet (coefficient -2) : 100%", "- Projet (coefficient inconnu) : 100%",
    "- Projet (coefficient 2 et coefficient 3) : 100%",
])
def test_ambiguous_or_incomplete_information_is_flagged(make_doc, line):
    result = extract_exam_requirements([make_doc(line)], ["UE_A"])["UE_A"]
    assert result["status"] == "partial"
    assert result["warnings"]


def test_missing_source_is_not_fabricated():
    doc = Document(page_content="- Projet : 100%", metadata={
        "code_ue": "UE_A", "section_title": "Modalités d'Évaluation"
    })
    result = extract_exam_requirements([doc], ["UE_A"])["UE_A"]
    assert result["status"] == "partial"
    assert result["assessments"][0]["sources"][0]["source"] is None
    assert result["assessments"][0]["sources"][0]["chunk_id"] is None


def test_empty_or_malformed_documents_do_not_invent_data():
    assert extract_exam_requirements([None, {}, object()], ["UE_A"])["UE_A"]["status"] == "missing"
    assert extract_exam_requirements([], []) == {}


def test_all_real_syllabus_evaluations_keep_their_main_weights_and_provenance():
    root = Path(__file__).resolve().parents[4]
    docs = load_and_chunk_syllabus(str(root / "data" / "syllabus"))
    codes = sorted({doc.metadata["code_ue"] for doc in docs})
    result = extract_exam_requirements(docs, codes)
    assert len(codes) >= 23
    for code, entry in result.items():
        assert entry["status"] in {"complete", "partial"}, code
        main = [a for a in entry["assessments"] if a["session"] == "main"]
        assert sum(a["weight_percent"] for a in main) == 100, code
        assert all(a["sources"][0]["source"] for a in main), code
    sd = result["SD_212"]["assessments"]
    assert [a["modalities"] for a in sd] == [["project"], ["written"]]
    assert any(a["session"] == "resit" for a in result["TC_101"]["assessments"])


def test_extraction_enriches_tools_without_reweighting_scores(make_doc):
    docs = [make_doc("- Projet : 100%")]
    result = process_exam_planning(
        "", docs, priority_scores={"UE_A": 1}, total_minutes=480
    )
    assert result["status"] == "success"
    assert result["allocated_minutes"] == {"UE_A": 480}
    assert result["priority_scores"] == {"UE_A": 1}
    assert result["evaluation_requirements"]["UE_A"]["status"] == "complete"


@patch("langchain_ollama.ChatOllama.invoke")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_node_returns_retrieved_evaluation_facts_and_sources_without_generation(store, model, make_doc):
    store.return_value.as_retriever.return_value.invoke.return_value = [
        make_doc("- Projet : 100%")
    ]
    model.return_value = AIMessage(content="Préparation du projet.")
    output = ExamPlannerPlugin().create_node()({
        "messages": [HumanMessage(content="Révisions")],
        "current_agent": None, "next_agent": None,
        "context_data": {"exam_planner": {"total_minutes": 480, "priority_scores": {"UE_A": 1}}},
    })
    model.assert_not_called()
    text = output["messages"][0].content
    assert "Évaluations documentées" in text
    assert "Projet ; 100 % de la note de l'UE ; source : syllabus.md" in text
    assert "UE_A : 480 min" in text


def test_deterministic_response_keeps_documentary_conflicts_visible(make_doc):
    result = process_exam_planning(
        "", [make_doc("- Projet : 50%"), make_doc("- Projet : 100%")],
        priority_scores={"UE_A": 1}, total_minutes=120,
    )
    response = format_exam_planning_response(result)
    assert "UE_A (conflict)" in response
    assert "contradictoires" in response
    assert "UE_A : 120 min" in response


def test_negated_oral_is_not_a_positive_modality(make_doc):
    result = extract_exam_requirements(
        [make_doc("- Projet sans soutenance : 100%")], ["UE_A"]
    )["UE_A"]
    assert result["status"] == "partial"
    assert result["assessments"][0]["modalities"] == ["project"]
    assert result["warnings"]


def test_scientific_notation_is_not_read_as_its_numeric_suffix(make_doc):
    result = extract_exam_requirements([make_doc("- Projet : 1e2%")], ["UE_A"])["UE_A"]
    assert result["status"] == "partial"
    assert result["assessments"][0]["weight_percent"] is None


def test_total_is_not_an_additional_assessment(make_doc):
    result = extract_exam_requirements(
        [make_doc("- Écrit : 100%\nTotal : 100%")], ["UE_A"]
    )["UE_A"]
    assert result["status"] == "complete"
    assert len(result["assessments"]) == 1

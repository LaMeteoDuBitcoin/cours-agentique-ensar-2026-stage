"""Tests du squelette exam_planner avec simulation du modèle et du RAG.

Ces tests s'exécutent en < 100 ms via pytest, sans GPU ni connexion réseau.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from ..agent import ExamPlannerPlugin
from ..tools import (
    extract_evaluations,
    format_exam_planning_response,
    parse_budget_minutes,
    parse_student_request,
    process_exam_planning,
)


@pytest.fixture
def agent():
    return ExamPlannerPlugin()


def test_exam_planner_properties(agent):
    """Vérifie le respect du contrat BaseAgentPlugin."""
    assert agent.name == "exam_planner"
    assert agent.name == agent.name.lower(), "Le nom doit être en minuscules"
    assert " " not in agent.name, "Le nom ne doit pas contenir d'espaces"
    assert len(agent.description) >= 15, "La description doit comporter au moins 15 caractères"
    assert callable(agent.create_node()), "create_node() doit retourner une fonction"


def test_exam_planning_placeholder():
    """Vérifie le comportement de l'outil déterministe."""
    mock_docs = [MagicMock(page_content="Cours IA")]
    res = process_exam_planning("requête test", mock_docs)
    assert isinstance(res, dict)
    assert res["status"] == "success"
    assert res["documents_analyzed"] == 1
    fallback = format_exam_planning_response(res)
    assert "1 document(s)" in fallback


@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_exam_planner_node_execution(mock_get_vector_store, mock_chat_ollama, agent):
    """Vérifie le flux d'exécution du nœud LangGraph avec mock du SLM et de ChromaDB."""
    # Mocking du Document ChromaDB
    mock_doc = MagicMock()
    mock_doc.metadata = {"code_ue": "SD_212", "section_title": "4. Modalités d’Évaluation"}
    mock_doc.page_content = "Épreuve terminale écrite : 50%."

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [mock_doc]

    mock_vector_store = MagicMock()
    mock_vector_store.as_retriever.return_value = mock_retriever
    mock_get_vector_store.return_value = mock_vector_store

    # Mocking du LLM Ollama
    mock_llm_instance = MagicMock()
    mock_llm_instance.invoke.return_value = AIMessage(content="Réponse synthétisée par l'agent.")
    mock_chat_ollama.return_value = mock_llm_instance

    node = agent.create_node()
    state = {
        "messages": [HumanMessage(content="Aide-moi à organiser mes révisions pour SD_212.")],
        "next_agent": None,
        "current_agent": None,
        "context_data": {},
    }

    output = node(state)

    assert "messages" in output
    assert len(output["messages"]) == 1
    assert output["current_agent"] == agent.name
    assert f"[{agent.name}]" in output["messages"][0].content


# --- Branchement du calcul de priorités dans process_exam_planning -------------


def test_parse_student_request_formats():
    parsed = parse_student_request(
        "Révisions : SD_212 maîtrise 2, SSI_107 : 4/5, TC_101 (3) poids 40%, MGT_211"
    )
    assert parsed["SD_212"]["maitrise"] == 2
    assert parsed["SSI_107"]["maitrise"] == 4
    assert parsed["TC_101"] == {"maitrise": 3, "poids_epreuve": 0.4}
    assert parsed["MGT_211"]["maitrise"] is None


def test_extract_evaluations_from_syllabus():
    content = (
        "# Syllabus : Test\n\n## 4. Modalités d'Évaluation\n"
        "- Projet : 50%\n- Épreuve terminale écrite (2h00) : 50%\n\n## 5. Biblio\n- Livre : 10%\n"
    )
    evals = extract_evaluations(content)
    assert [e["poids"] for e in evals] == [0.5, 0.5]


def test_process_exam_planning_ranks_real_syllabi():
    # SD_212 : 7 ECTS, épreuve 50 %  -> 7 × 0.5 × (6 − 2) = 14
    # SSI_107 : 5 ECTS, examen 50 %  -> 5 × 0.5 × (6 − 4) = 5
    res = process_exam_planning("Planning pour SD_212 maîtrise 2 et SSI_107 maîtrise 4", [])
    assert res["complete"] is True
    assert [p["code_ue"] for p in res["priorities"]] == ["SD_212", "SSI_107"]
    assert res["priorities"][0]["score"] == 14.0
    assert res["priorities"][1]["score"] == 5.0


def test_process_exam_planning_reports_missing_information():
    res = process_exam_planning("SD_212 et XX_999 maîtrise 3 et SSI_107 maîtrise 9", [])
    assert res["complete"] is False
    assert any("Maîtrise déclarée manquante" in m for m in res["errors"]["SD_212"])
    assert any("introuvable" in m for m in res["errors"]["XX_999"])
    assert any("hors limites" in m for m in res["errors"]["SSI_107"])


def test_process_exam_planning_no_exam_requires_explicit_weight():
    # SD_106 n'a qu'un TP noté et un mini-projet : aucun examen identifiable
    res = process_exam_planning("SD_106 maîtrise 2", [])
    assert "SD_106" in res["errors"]
    res = process_exam_planning("SD_106 maîtrise 2 poids 50%", [])
    assert res["priorities"][0]["score"] == 5 * 0.5 * 4


# --- Branchement de la répartition du temps (allocation.py) --------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("j'ai 10h", 600),
        ("il me reste 2h30 avant l'examen", 150),
        ("1,5 heure", 90),
        ("3 heures de libre", 180),
        ("600 minutes", 600),
        ("90 min", 90),
        ("SD_212 maîtrise 2", None),
    ],
)
def test_parse_budget_minutes(query, expected):
    assert parse_budget_minutes(query) == expected


def test_process_exam_planning_allocates_budget():
    # Scores 14 et 5 -> 600 × 14/19 = 442,1 et 600 × 5/19 = 157,9 -> 442 + 158
    res = process_exam_planning("SD_212 maîtrise 2 et SSI_107 maîtrise 4, j'ai 10h", [])
    assert res["budget_minutes"] == 600
    minutes = {a["code_ue"]: a["minutes"] for a in res["allocation"]}
    assert minutes == {"SD_212": 442, "SSI_107": 158}
    assert sum(minutes.values()) == 600
    assert "Répartition de 10h" in res["summary"]


def test_process_exam_planning_without_budget_asks_for_it():
    res = process_exam_planning("SD_212 maîtrise 2 et SSI_107 maîtrise 4", [])
    assert res["budget_minutes"] is None
    assert res["allocation"] == []
    assert "Temps de révision non indiqué" in res["summary"]

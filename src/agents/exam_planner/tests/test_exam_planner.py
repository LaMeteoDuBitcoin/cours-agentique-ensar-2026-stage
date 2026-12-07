"""Tests du squelette exam_planner avec simulation du modèle et du RAG.

Ces tests s'exécutent en < 100 ms via pytest, sans GPU ni connexion réseau.
"""

from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from ..agent import ExamPlannerPlugin
from ..allocation import allocate_revision_time
from ..tools import format_exam_planning_response, process_exam_planning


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


def test_exam_planning_requires_structured_input():
    """L'outil ne prétend pas avoir planifié sans budget ni priorités."""
    mock_docs = [MagicMock(page_content="Cours IA")]
    res = process_exam_planning("requête test", mock_docs)
    assert isinstance(res, dict)
    assert res["status"] == "missing_input"
    assert res["documents_analyzed"] == 1
    fallback = format_exam_planning_response(res)
    assert "1 document(s)" in fallback


@pytest.mark.parametrize("total_minutes,scores", [
    (0, {"UE_A": 1}),
    (480, {"UE_A": -1}),
    (480, {}),
    (480, [1, 3, 4]),
])
def test_exam_planning_reports_invalid_input(total_minutes, scores):
    result = process_exam_planning(
        "Répartis mon temps", [], priority_scores=scores, total_minutes=total_minutes
    )
    assert result["status"] == "invalid_input"
    assert "allocated_minutes" not in result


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
    mock_llm_instance.invoke.assert_not_called()
    assert "total_minutes" in output["messages"][0].content


@pytest.mark.parametrize("slm_available", [True, False])
@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
@pytest.mark.parametrize("use_exams", [False, True])
def test_agent_allocates_480_minutes(
    mock_get_vector_store, mock_chat_ollama, slm_available, use_exams, agent
):
    """Le vrai calcul est appelé depuis le nœud et ses minutes sont restituées."""
    mock_get_vector_store.return_value.as_retriever.return_value.invoke.return_value = []
    llm = mock_chat_ollama.return_value
    if slm_available:
        llm.invoke.return_value = AIMessage(content="Voici la répartition des révisions.")
    else:
        llm.invoke.side_effect = RuntimeError("SLM indisponible")

    scores = {"UE_A": 1, "UE_B": 3, "UE_C": 4}
    planning_input = {"total_minutes": 480, "priority_scores": scores}
    if use_exams:
        planning_input = {
            "total_minutes": 480,
            "reference_date": date(2026, 11, 30),
            "exams": {
                "UE_A": {"exam_date": "2026-12-02", "mastery_level": 4},
                "UE_B": {"exam_date": "2026-12-01", "mastery_level": 3},
                "UE_C": {"exam_date": "2026-12-01", "mastery_level": 2},
            },
        }
    state = {
        "messages": [HumanMessage(content="Répartis mes 480 minutes de révision.")],
        "next_agent": None,
        "current_agent": None,
        "context_data": {"exam_planner": planning_input},
    }
    with patch(
        "src.agents.exam_planner.tools.allocate_revision_time", wraps=allocate_revision_time
    ) as allocate:
        output = agent.create_node()(state)

    allocate.assert_called_once_with(scores, 480)
    llm.invoke.assert_called_once()
    # Vérifie aussi la transmission des résultats réels au prompt de synthèse.
    prompt = llm.invoke.call_args.args[0][0].content
    assert "'allocated_minutes': {'UE_A': 60, 'UE_B': 180, 'UE_C': 240}" in prompt
    text = output["messages"][0].content
    assert text.startswith("[exam_planner]")
    assert "Répartition sur 480 min : UE_A : 60 min; UE_B : 180 min; UE_C : 240 min." in text
    assert output["current_agent"] == "exam_planner"


@patch("src.agents.exam_planner.agent.ChatOllama")
@patch("src.agents.exam_planner.agent.get_vector_store")
def test_agent_rejects_past_exam_before_allocation(
    mock_get_vector_store, mock_chat_ollama, agent
):
    mock_get_vector_store.return_value.as_retriever.return_value.invoke.return_value = []
    state = {
        "messages": [HumanMessage(content="Organise mes révisions")],
        "next_agent": None,
        "current_agent": None,
        "context_data": {"exam_planner": {
            "total_minutes": 480,
            "reference_date": date(2026, 11, 30),
            "exams": {"UE_A": {"exam_date": "2026-11-29", "mastery_level": 2}},
        }},
    }
    with patch("src.agents.exam_planner.tools.allocate_revision_time") as allocate:
        output = agent.create_node()(state)

    allocate.assert_not_called()
    mock_chat_ollama.return_value.invoke.assert_not_called()
    assert "déjà passée" in output["messages"][0].content

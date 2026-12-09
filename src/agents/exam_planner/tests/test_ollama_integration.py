"""Vérifications opt-in avec Ollama et l'index réels (aucune réponse simulée).

Lancer depuis la racine :
EXAM_PLANNER_LIVE=1 .venv/bin/python -m pytest -s -q \
    src/agents/exam_planner/tests/test_ollama_integration.py
"""

import json
import os
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from src.core.ingestion import get_vector_store
from src.core.registry import AgentRegistry
from src.orchestrator.supervisor import build_multiagent_graph

from ..agent import ExamPlannerPlugin
from ..evaluations import extract_exam_requirements
from ..tools import format_exam_planning_response, process_planning_request

pytestmark = pytest.mark.skipif(
    os.getenv("EXAM_PLANNER_LIVE") != "1",
    reason="EXAM_PLANNER_LIVE=1 exige Ollama, les modèles et un index déjà alimenté.",
)


@pytest.fixture(scope="module")
def real_store():
    store = get_vector_store(reindex_if_empty=False)
    count = store._collection.count()
    assert count > 0, "Index vide : lancer l'ingestion avant le test réel."
    print(f"\nINDEX RÉEL : {count} segments déjà indexés.", flush=True)
    return store


@pytest.fixture
def real_model_calls():
    """Observe les appels réels : le générateur ne doit servir qu'au superviseur."""
    original = ChatOllama.invoke
    calls = []

    def invoke(model, messages, *args, **kwargs):
        response = original(model, messages, *args, **kwargs)
        calls.append({"messages": messages, "response": response})
        print("\nOLLAMA:", response.content, flush=True)
        return response

    with patch.object(ChatOllama, "invoke", autospec=True, side_effect=invoke):
        yield calls


def send(node, state, query):
    state["messages"].append(HumanMessage(content=query))
    output = node(state)
    state["messages"].extend(output["messages"])
    state["context_data"] = output.get("context_data", state["context_data"])
    text = output["messages"][0].content
    print("\nÉTUDIANT:", query, "\nAGENT:", text, flush=True)
    return text


def test_real_rag_retrieves_documented_assessments(real_store):
    retriever = real_store.as_retriever(search_kwargs={"k": 2, "filter": {"code_ue": "SD_212"}})
    docs = retriever.invoke("SD_212 modalités évaluation barème")
    assert docs and all(doc.metadata["code_ue"] == "SD_212" for doc in docs)
    entry = extract_exam_requirements(docs, ["SD_212"])["SD_212"]
    assert entry["status"] == "complete"
    assert sorted(a["weight_percent"] for a in entry["assessments"]) == [50, 50]
    assert {m for a in entry["assessments"] for m in a["modalities"]} >= {"written", "project"}
    print("\nRAG:", entry, flush=True)


def test_real_rag_allocation_and_date_correction_without_generation(real_store, real_model_calls):
    node = ExamPlannerPlugin().create_node()
    state = {"messages": [], "context_data": {}}
    response = send(node, state, "Répartis 120 min pour SD_212 maîtrise 2 le 2099-12-15")
    assert "SD_212 : 120 min" in response
    assert real_model_calls == []
    assert "Documentation absente" not in response
    assert "60 min" not in response
    assert "Planning validé" not in response
    docs = real_store.as_retriever(search_kwargs={
        "k": 2, "filter": {"code_ue": "SD_212"},
    }).invoke("SD_212 modalités évaluation barème")
    expected = process_planning_request(
        state["context_data"]["exam_planner_dialogue"]["request"], docs
    )
    assert response == "[Agent exam_planner] " + format_exam_planning_response(expected)

    assert "année" in send(node, state, "Corrige SD_212 : le 16 décembre")
    assert real_model_calls == []
    response = send(node, state, "SD_212 le 16 décembre 2099")
    assert "SD_212 : 120 min" in response
    assert real_model_calls == []
    assert "2099-12-16" not in response  # L'échéance ne devient pas une session.
    assert "16 décembre 2099" not in response
    assert state["context_data"]["exam_planner_dialogue"]["request"]["exams"]["SD_212"][
        "exam_date"
    ] == "2099-12-16"


def test_real_supervisor_complete_dialogue(real_store, real_model_calls):
    app = build_multiagent_graph(AgentRegistry())
    state = {"messages": [], "context_data": {}, "current_agent": None, "next_agent": None}
    queries = [
        "Quel est le barème des épreuves de SD_212 ?",
        ("Établis un calendrier de révision pour SD_212, examen le 2099-12-15. "
         "Je suis disponible le 2099-12-10T09:00 à 10:00."),
        "2/5",
        "Corrige SD_212 : le 16 décembre",
        "SD_212 le 16 décembre 2099",
        "Corrige mes créneaux de révision : 2099-12-11T14:00 à 15:00",
        "Nouvelle demande",
    ]
    failures = []
    for index, query in enumerate(queries):
        previous_calls = len(real_model_calls)
        state["messages"] = list(state["messages"]) + [HumanMessage(content=query)]
        state["current_agent"] = state["next_agent"] = None
        state["context_data"].pop("pending_agents", None)
        state["context_data"].pop("visited_agents", None)
        state = app.invoke(state, config={"recursion_limit": 10})
        text = state["messages"][-1].content
        print("\nÉTUDIANT:", query, "\nGRAPHE:", text, flush=True)
        try:
            if index > 0:
                assert text.startswith("[Agent exam_planner]"), "Le superviseur n'a pas routé vers l'agent."
            assert len(real_model_calls) > previous_calls, "Le superviseur doit appeler Ollama."
            if index == 0:
                assert "50%" in text or "50 %" in text, "Barème documentaire absent de la réponse."
                assert "précisez" not in text
            elif index == 1:
                assert "maîtrise" in text
                assert "Planning validé" not in text
            elif index in (2, 4):
                assert "Planning validé" in text
                assert "2099-12-10 09:00" in text
                assert "SD_212 : 50 min" in text
                if index == 4:
                    assert state["context_data"]["exam_planner_dialogue"]["request"]["exams"][
                        "SD_212"
                    ]["exam_date"] == "2099-12-16"
            elif index == 3:
                assert "année" in text
                assert "Planning validé" not in text
            elif index == 5:
                assert "Planning validé" in text
                assert "2099-12-11 14:00–14:25" in text
                assert "2099-12-11 14:30–14:55" in text
                assert "2099-12-10 09:00" not in text
            else:
                assert state["context_data"]["exam_planner_dialogue"]["request"] == {}
            if index > 0:
                assert all(str(call["messages"][0].content).startswith("Tu es le Superviseur")
                           for call in real_model_calls[previous_calls:])
        except AssertionError as exc:
            failures.append(f"Tour {index + 1} ({query}) : {exc}")
    print("\nMÉMOIRE:", json.dumps(state["context_data"], ensure_ascii=False), flush=True)
    assert not failures, "\n".join(failures)

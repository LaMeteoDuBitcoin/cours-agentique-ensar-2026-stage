"""Dialogue du nœud réel avec dépendances externes simulées."""

from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from ..agent import ExamPlannerPlugin


@pytest.fixture
def dialogue():
    with (
        patch("langchain_ollama.ChatOllama.invoke") as model,
        patch("src.agents.exam_planner.agent.get_vector_store") as store,
    ):
        store.return_value.as_retriever.return_value.invoke.return_value = []
        model.side_effect = RuntimeError("SLM indisponible")
        node = ExamPlannerPlugin().create_node()
        state = {"messages": [], "context_data": {"other_agent": {"keep": True}}}

        def send(query):
            state["messages"].append(HumanMessage(content=query))
            output = node(state)
            state["messages"].extend(output["messages"])
            state["context_data"] = output.get("context_data", state["context_data"])
            return output["messages"][0].content

        yield send, state, store, model

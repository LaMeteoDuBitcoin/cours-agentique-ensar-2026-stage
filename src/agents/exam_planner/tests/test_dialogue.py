"""Régressions des corrections et de la mémoire, sans réseau ni modèle réel."""

import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage

from ..dialogue import collect

INITIAL = "Répartis 120 min pour SD_212 maîtrise 2 le 2099-12-15"


def request_in(state):
    return state["context_data"]["exam_planner_dialogue"]["request"]


@pytest.mark.parametrize("history_only", [False, True])
def test_incomplete_date_correction_blocks_calculations_until_completed(dialogue, history_only):
    send, state, store, model = dialogue
    send(INITIAL)
    store.reset_mock()
    model.reset_mock()

    response = send("Corrige SD_212 : le 16 décembre")
    assert "année" in response
    assert "Répartition sur" not in response
    assert request_in(state)["exams"]["SD_212"]["exam_date"] == "16 décembre"
    if history_only:
        state["context_data"].pop("exam_planner_dialogue")
    # Un autre changement ne doit pas ressusciter l'ancienne échéance.
    assert "année" in send("Budget de 90 min")
    store.assert_not_called()
    model.assert_not_called()

    assert "SD_212 : 90 min" in send("SD_212 le 16 décembre 2099")
    exam = request_in(state)["exams"]["SD_212"]
    assert exam == {"exam_date": "2099-12-16", "mastery_level": 2}


def test_corrections_replace_only_supplied_values(dialogue):
    send, state, _, _ = dialogue
    send(INITIAL + "; SD_321 maîtrise 4 le 2099-12-18")
    second_exam = deepcopy(request_in(state)["exams"]["SD_321"])

    send("SD_212 maîtrise 3 le 2099-12-17")
    send("Budget de 90 min")
    request = request_in(state)
    assert request["total_minutes"] == 90
    assert request["exams"]["SD_212"] == {"exam_date": "2099-12-17", "mastery_level": 3}
    assert request["exams"]["SD_321"] == second_exam


def test_document_consultation_can_be_followed_by_score_allocation(dialogue):
    send, state, _, _ = dialogue
    send("Quel est le barème de SD_212 ?")

    response = send('{"total_minutes":120,"priority_scores":{"SD_212":1}}')
    assert "SD_212 : 120 min" in response
    assert "exams" not in request_in(state)
    assert state["context_data"]["exam_planner_dialogue"]["intent"] == "allocation"


def test_sources_can_be_switched_in_both_directions(dialogue):
    send, state, _, _ = dialogue
    send(INITIAL)
    assert "SD_321 : 120 min" in send('{"priority_scores":{"SD_321":1}}')
    assert "exams" not in request_in(state)

    send('{"exams":{"SD_212":{"exam_date":"2099-12-16","mastery_level":3}}}')
    request = request_in(state)
    assert "priority_scores" not in request
    assert set(request["exams"]) == {"SD_212"}
    assert "SD_212 : 90 min" in send("Budget de 90 min")


def test_budget_with_known_ue_does_not_replace_manual_scores_with_empty_exam(dialogue):
    send, state, _, _ = dialogue
    send('{"total_minutes":120,"priority_scores":{"SD_212":1}}')
    assert "SD_212 : 90 min" in send("Répartis 90 min pour SD_212")
    assert request_in(state)["priority_scores"] == {"SD_212": 1}
    assert "exams" not in request_in(state)


def test_same_source_partial_update_keeps_other_scores(dialogue):
    send, state, _, _ = dialogue
    send('{"total_minutes":120,"priority_scores":{"SD_212":1,"SD_321":1}}')
    response = send('{"priority_scores":{"SD_212":3}}')
    assert "SD_212 : 90 min" in response
    assert "SD_321 : 30 min" in response
    assert request_in(state)["priority_scores"] == {"SD_212": 3, "SD_321": 1}


def test_both_sources_in_one_update_still_produce_conflict(dialogue):
    send, state, store, model = dialogue
    response = send(json.dumps({
        "total_minutes": 120,
        "exams": {"SD_212": {"exam_date": "2099-12-15", "mastery_level": 2}},
        "priority_scores": {"SD_321": 1},
    }))
    assert "pas les deux" in response
    store.assert_not_called()
    model.assert_not_called()

    # L'utilisateur peut lever le conflit en redonnant une seule source.
    assert "SD_321 : 120 min" in send('{"priority_scores":{"SD_321":1}}')
    assert "exams" not in request_in(state)


def test_structured_context_can_replace_previous_source(dialogue):
    send, state, _, _ = dialogue
    send(INITIAL)
    state["context_data"]["exam_planner"] = {"priority_scores": {"SD_321": 1}}
    assert "SD_321 : 120 min" in send("Répartis mon budget de révision")
    assert "exams" not in request_in(state)
    assert "exams" not in state["context_data"]["exam_planner"]


@pytest.mark.parametrize("bad", [None, [], "invalide", {"request": None, "intent": "allocation"}])
def test_malformed_context_snapshot_falls_back_to_valid_history(dialogue, bad):
    send, state, _, _ = dialogue
    send(INITIAL)
    state["context_data"]["exam_planner_dialogue"] = bad
    state["messages"].append(AIMessage(content="Autre réponse", additional_kwargs={
        "exam_planner_dialogue": {"request": [], "intent": "allocation"},
    }))
    assert "SD_212 : 90 min" in send("Budget de 90 min")
    assert request_in(state)["exams"]["SD_212"]["exam_date"] == "2099-12-15"


def test_no_valid_snapshot_starts_empty_instead_of_crashing(dialogue):
    send, state, store, _ = dialogue
    state["context_data"]["exam_planner_dialogue"] = {"request": None, "intent": "bogus"}
    assert "précisez" in send("Répartis 90 min")
    assert request_in(state) == {"total_minutes": 90}
    store.assert_not_called()


def test_reset_works_even_with_invalid_structured_context(dialogue):
    send, state, _, _ = dialogue
    send(INITIAL)
    state["context_data"]["exam_planner"] = "invalide"
    assert "Données à corriger" not in send("Nouvelle demande")
    assert request_in(state) == {}
    assert state["context_data"]["exam_planner"] == {}


def test_context_and_message_snapshots_are_independent(dialogue):
    send, state, _, _ = dialogue
    state["context_data"]["exam_planner"] = {}
    send(INITIAL)
    previous_message = state["messages"][-1]
    snapshot = deepcopy(previous_message.additional_kwargs["exam_planner_dialogue"])
    state["context_data"]["exam_planner"]["exams"]["SD_212"]["mastery_level"] = 4
    assert request_in(state)["exams"]["SD_212"]["mastery_level"] == 2
    send("Budget de 90 min")
    assert request_in(state)["exams"]["SD_212"]["mastery_level"] == 4
    assert previous_message.additional_kwargs["exam_planner_dialogue"] == snapshot


def test_same_node_does_not_share_dialogue_between_users(dialogue):
    send, state, store, model = dialogue
    send(INITIAL)
    state["messages"] = []
    state["context_data"] = {}
    store.reset_mock()
    model.reset_mock()
    assert "précisez" in send("Répartis 90 min")
    assert request_in(state) == {"total_minutes": 90}
    store.assert_not_called()
    model.assert_not_called()


def test_uncoded_mastery_for_multiple_ues_requests_target(dialogue):
    send, state, _, _ = dialogue
    send("Répartis 120 min pour SD_212 le 2099-12-15 et SD_321 le 2099-12-18")
    before = deepcopy(request_in(state))
    assert "Pour quelle UE" in send("2/5")
    assert request_in(state) == before


def test_collect_does_not_mutate_input_state():
    state = {"messages": [], "context_data": {"exam_planner_dialogue": {
        "request": {"total_minutes": 120, "priority_scores": {"SD_212": 1}},
        "intent": "allocation",
    }}}
    before = deepcopy(state)
    request, _, error = collect(state, '{"priority_scores":{"SD_212":3}}')
    assert error is None
    assert request["priority_scores"] == {"SD_212": 3}
    assert state == before

"""Squelette de l'agent exam_planner (LangGraph + RAG + SLM).

Priorités et répartition calculées en Python à partir d'entrées structurées.
À compléter : extraction de la demande, RAG ciblé.
"""

import os
import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.core.base_agent import BaseAgentPlugin
from src.core.ingestion import get_vector_store
from src.core.state import AgentState

from .dialogue import clarify, collect
from .evaluations import extract_exam_requirements
from .scope import request_scope_refusal
from .tools import (
    format_exam_planning_response,
    process_planning_request,
)


class ExamPlannerPlugin(BaseAgentPlugin):
    """Planificateur de révisions respectant le contrat BaseAgentPlugin."""

    @property
    def name(self) -> str:
        """Identifiant utilisé par le superviseur LangGraph."""
        return "exam_planner"

    @property
    def description(self) -> str:
        """Intentions prises en charge par le planificateur de révisions."""
        return (
            "Planificateur d'emploi du temps de révision et de préparation aux examens. "
            "Organise les créneaux d'étude selon les échéances, les disponibilités, "
            "les modalités d'évaluation et le niveau de maîtrise de l'étudiant."
        )

    def create_node(self) -> Callable[[AgentState], dict[str, Any]]:
        """Retourne le nœud de l'agent.

        Collecte progressive dans context_data["exam_planner_dialogue"], copiée
        dans les métadonnées des réponses pour résister au nettoyage du contexte.
        Contrats distincts : documentation, priorités, répartition, calendrier.
        Entrées structurées dans context_data["exam_planner"] :
        total_minutes (entier) et exams (UE -> exam_date et mastery_level),
        ou priority_scores (UE -> score) pour des priorités déjà calculées.
        availability et session_parameters permettent de calculer le budget et les sessions.
        Sans disponibilité, fournir total_minutes ; avec disponibilités, c'est un plafond.
        reference_date (chaîne ISO ou objet date facultatif) fixe le jour de référence.
        Sans contexte structuré, le parsing FR accepte les formats explicites
        (codes, maîtrise, dates ISO, budget) ; le langage libre reste à développer.
        """
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model_name = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")

        llm = ChatOllama(base_url=ollama_url, model=model_name, temperature=0.1, num_predict=400)
        vector_store = None

        def reply(text: str) -> dict[str, Any]:
            return {
                "messages": [AIMessage(content=f"[Agent {self.name}] {text}")],
                "current_agent": self.name,
            }

        def node(state: AgentState) -> dict[str, Any]:
            nonlocal vector_store
            # Un autre agent peut avoir ajouté sa réponse depuis la question.
            last_message = next((message for message in reversed(state["messages"])
                                 if isinstance(message, HumanMessage)), None)
            if last_message is None:
                return reply("Aucune question de l'étudiant trouvée. Précisez votre demande de révision.")
            user_query = str(last_message.content)
            context = dict(state.get("context_data") or {})
            followup = bool(context.get("exam_planner_dialogue")) or any(
                isinstance(m, AIMessage) and str(m.content).startswith("[Agent exam_planner]")
                for m in state["messages"]
            )
            followup = followup and bool(re.search(
                r"maîtrise|maitrise|niveau|\d{4}-\d{2}-\d{2}|"
                r"\d+\s*(?:min|h|janvier|février|mars|avril|mai|juin|juillet|août|"
                r"septembre|octobre|novembre|décembre)|^\s*\{",
                user_query,
            ))
            refusal = request_scope_refusal(user_query, allow_followup=followup)
            if refusal is not None:
                return reply(refusal)

            request, intent, extraction_error = collect(state, user_query)

            def answer(text: str) -> dict[str, Any]:
                output = reply(text)
                context["exam_planner_dialogue"] = {"request": request, "intent": intent}
                if "exam_planner" in context:
                    context["exam_planner"] = request
                output["messages"][0].additional_kwargs["exam_planner_dialogue"] = deepcopy(
                    context["exam_planner_dialogue"]
                )
                output["context_data"] = context
                return output

            if extraction_error:
                return answer("Données à corriger : " + extraction_error)
            clarification = clarify(request, intent)
            if clarification:
                return answer(clarification)

            # Étape 1 : RAG ciblé avec filtres de métadonnées (k <= 2 pour SLM 3B)
            relevant_docs = []
            try:
                if vector_store is None:
                    vector_store = get_vector_store(reindex_if_empty=False)
                codes = list(request.get("exams") or request.get("priority_scores") or {})
                for code in codes:
                    retriever = vector_store.as_retriever(search_kwargs={
                        "k": 2, "filter": {"code_ue": code},
                    })
                    relevant_docs.extend(retriever.invoke(f"{code} modalités évaluation barème"))
            except Exception:
                relevant_docs = []

            rag_context = (
                "\n---\n".join([doc.page_content for doc in relevant_docs])
                if relevant_docs
                else "Aucun document spécifique trouvé."
            )

            # La récupération précède la pondération et l'allocation : les faits
            # documentaires doivent modifier le vrai calcul, pas seulement le prompt.
            if intent == "document":
                requirements = extract_exam_requirements(relevant_docs, list(request["exams"]))
                lines = []
                for code, requirement in requirements.items():
                    lines.append(f"{code} — modalités et barème ({requirement['status']}) :")
                    for assessment in requirement["assessments"]:
                        lines.append(assessment["label"] + " ; " + "; ".join(
                            source["excerpt"] for source in assessment["sources"]
                        ))
                    lines.extend(requirement["warnings"])
                if not relevant_docs:
                    lines.append("Aucun document spécifique trouvé ; documentation absente ou inaccessible.")
                return answer("\n".join(lines))
            tool_results = process_planning_request(request, relevant_docs, intent=intent)
            if not relevant_docs:
                tool_results.setdefault("warnings", []).append(
                    "Documentation absente ou inaccessible ; aucun barème documentaire appliqué."
                )
            if intent == "calendar":
                tool_results.setdefault("warnings", []).append(
                    "Paramètres de session : " + str(request.get("session_parameters") or
                    "25 min de travail, pauses 5/15 min, pause longue après 4 sessions, plafond 480 min/jour")
                )
            if tool_results["status"] != "success":
                return answer(format_exam_planning_response(tool_results))

            # Étape 3 : Synthèse par le SLM avec Prompt Système défensif
            system_prompt = (
                f"Tu es l'agent spécialisé '{self.name}'.\n"
                "Ton rôle est d'apporter une réponse rigoureuse, concise et factuelle à l'étudiant.\n\n"
                "RÈGLES STRICTES :\n"
                "1. Base-toi EXCLUSIVEMENT sur les éléments du Contexte RAG et les Résultats des Outils fournis ci-dessous.\n"
                "2. N'invente aucun cours, code d'UE ou prérequis non présent dans les données.\n"
                "3. Si l'information est absente ou insuffisante, reconnais-le explicitement.\n"
                "4. Reste concis (maximum 3 à 5 phrases claires).\n"
                "5. Ne recopie pas et ne recalcule pas les durées : "
                "la répartition chiffrée sera ajoutée automatiquement à ta réponse.\n"
                "6. Distingue écrit, oral, projet et pratique selon les évaluations extraites. "
                "Ne choisis pas automatiquement une épreuve parmi plusieurs et signale les "
                "modalités absentes ou contradictoires.\n"
                "7. Signale les contraintes de capacité indiquées par les outils. "
                "Ne présente un planning comme validé que si revision_schedule.status vaut complete ; "
                "signale les minutes restantes si le planning est partiel. "
                "Les sessions datées seront ajoutées automatiquement, ne les recopie pas.\n\n"
                f"CONTEXTE RAG :\n{rag_context}\n\n"
                f"RÉSULTATS DES OUTILS PYTHON :\n{tool_results}"
            )

            messages = [
                SystemMessage(content=system_prompt),
                last_message,
            ]

            # Les durées sont toujours ajoutées par Python, y compris sans SLM.
            response_text = format_exam_planning_response(tool_results)
            if tool_results["status"] == "success":
                try:
                    response = llm.invoke(messages)
                    if isinstance(response.content, str) and response.content.strip():
                        response_text = f"{response.content.strip()}\n{response_text}"
                except Exception:
                    response_text = format_exam_planning_response(tool_results)

            return answer(response_text)

        return node

"""Squelette de l'agent exam_planner (LangGraph + RAG + SLM).

Priorités et répartition calculées en Python à partir d'entrées structurées.
À compléter : extraction de la demande, RAG ciblé.
"""

import os
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.core.base_agent import BaseAgentPlugin
from src.core.ingestion import get_vector_store
from src.core.state import AgentState

from .contracts import validate_planning_request
from .tools import (
    format_exam_planning_response,
    process_exam_planning,
    process_planning_request,
    structure_student_request,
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

        def node(state: AgentState) -> dict[str, Any]:
            nonlocal vector_store
            # Extraction du dernier message reçu
            last_message = state["messages"][-1]
            user_query = str(last_message.content)

            # Le contrat est vérifié avant tout accès au RAG ou au modèle.
            context_data = state.get("context_data", {})
            planning_input = (
                context_data.get("exam_planner", {})
                if isinstance(context_data, dict) else context_data
            )
            extraction = None
            if isinstance(context_data, dict) and "exam_planner" not in context_data:
                try:
                    extraction = structure_student_request(user_query)
                    planning_input = extraction["request"]
                except ValueError:
                    error = process_exam_planning(user_query, [])
                    return {
                        "messages": [AIMessage(content=(
                            f"[{self.name}] {format_exam_planning_response(error)}"
                        ))],
                        "current_agent": self.name,
                    }
            validation = validate_planning_request(planning_input)
            if validation["data"] is None:
                tool_results = process_planning_request(planning_input, [])
                return {
                    "messages": [AIMessage(content=(
                        f"[{self.name}] {format_exam_planning_response(tool_results)}"
                    ))],
                    "current_agent": self.name,
                }

            # Étape 1 : RAG ciblé avec filtres de métadonnées (k <= 2 pour SLM 3B)
            # TODO: Ajuster vos filtres ChromaDB (ex: {"code_ue": "..."}, {"semestre": "S8"})
            relevant_docs = []
            try:
                if vector_store is None:
                    vector_store = get_vector_store(reindex_if_empty=False)
                retriever = vector_store.as_retriever(search_kwargs={"k": 2})
                relevant_docs = retriever.invoke(user_query)
            except Exception:
                relevant_docs = []

            rag_context = (
                "\n---\n".join([doc.page_content for doc in relevant_docs])
                if relevant_docs
                else "Aucun document spécifique trouvé."
            )

            # La récupération précède la pondération et l'allocation : les faits
            # documentaires doivent modifier le vrai calcul, pas seulement le prompt.
            tool_results = process_planning_request(validation["data"], relevant_docs)
            if extraction is not None:
                tool_results["request_extraction"] = extraction
                tool_results.setdefault("warnings", []).extend(extraction["warnings"])
            if tool_results["status"] != "success":
                return {
                    "messages": [AIMessage(content=(
                        f"[{self.name}] {format_exam_planning_response(tool_results)}"
                    ))],
                    "current_agent": self.name,
                }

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
                    response_text = f"{response.content}\n{response_text}"
                except Exception:
                    response_text = format_exam_planning_response(tool_results)

            # Préfixage obligatoire avec l'identifiant pour la traçabilité
            final_message = AIMessage(content=f"[{self.name}] {response_text}")

            return {
                "messages": [final_message],
                "current_agent": self.name,
            }

        return node

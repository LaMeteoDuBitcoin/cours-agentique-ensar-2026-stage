"""Starter Code Générique d'Agent Étudiant (LangGraph + RAG + SLM).

Ce fichier sert de point de départ universel pour TOUS les archétypes :
- advisor, auditor, quiz_gen, internship_matcher, workload_estimator, exam_planner.

Directives pour votre équipe :
1. Personnalisez les propriétés 'name' et 'description' ci-dessous.
2. Branchez vos filtres RAG ou vos outils Python déterministes (tools.py).
3. Soignez le prompt système envoyé au SLM local (Ollama 3B).
"""
"""
Agent de Référence : Generateur de QCM.
"""
import os
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.core.base_agent import BaseAgentPlugin
from src.core.ingestion import get_vector_store
from src.core.state import AgentState

from .tools import (
    NB_QUESTIONS_MAX,
    extract_code_ue,
    format_correction,
    format_domain_response,
    format_quiz_for_student,
    is_new_quiz_request,
    parse_quiz_output,
    parse_user_answers,
    process_domain_logic,
    select_course_content,
)

# Clé de context_data où est gardé le quiz en attente de réponses (avec son corrigé)
CLE_QUIZ_EN_COURS = "quiz_gen_quiz_en_cours"
# Nombre d'appels au SLM si sa sortie n'est pas un QCM valide
NB_TENTATIVES = 2

# Nombre max d'extraits envoyés au SLM 3B (au-delà, il perd le fil)
MAX_EXTRAITS = 3
# Budget de tokens par question JSON (énoncé + 4 options) : 400 au total tronquait le JSON
TOKENS_PAR_QUESTION = 160


class CustomAgentPlugin(BaseAgentPlugin):
    """Agent spécialisé conçu et développé par l'équipe d'étudiants.

    Hérite obligatoirement du contrat d'interface BaseAgentPlugin.
    """

    @property
    def name(self) -> str:
        return "quiz_gen"

    @property
    def description(self) -> str:
        return (
            "Générateur de QCM, quiz et questions d'entraînement. À choisir dès que "
            "l'étudiant demande de GÉNÉRER, créer ou poser des questions, un quiz, un QCM "
            "ou un test de révision sur une UE (ex : 'Génère 3 questions sur SD_106', "
            "'Interroge-moi sur QSE_212'). Les questions portent sur les notions du cours. "
            "À choisir AUSSI quand l'étudiant envoie ses réponses au QCM précédent "
            "(ex : '1-B, 2-C, 3-A' ou 'B C A') : l'agent corrige et donne le score."
        )

    def create_node(self) -> Callable[[AgentState], dict[str, Any]]:
        """Retourne la fonction exécutable (nœud LangGraph) de l'agent."""
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        # OLLAMA_QUIZ_MODEL permet de donner au quiz un modèle plus gros (ex : qwen2.5:7b),
        # qui invente moins, sans ralentir le superviseur ni les autres agents.
        model_name = os.getenv("OLLAMA_QUIZ_MODEL") or os.getenv("OLLAMA_LLM_MODEL") or "qwen2.5:3b"

        # num_predict dimensionné pour le quiz le plus long (sinon JSON tronqué -> quiz rejeté)
        llm = ChatOllama(
            base_url=ollama_url,
            model=model_name,
            temperature=0.3,
            num_predict=TOKENS_PAR_QUESTION * (NB_QUESTIONS_MAX + 1) + 100,
        )
        vector_store = None

        def node(state: AgentState) -> dict[str, Any]:
            nonlocal vector_store
            if vector_store is None:
                vector_store = get_vector_store(reindex_if_empty=False)

            # Extraction du dernier message reçu
            # Dernière demande de l'ÉTUDIANT : dans le graphe multi-agents, le dernier
            # message peut être la réponse d'un autre agent (ex : syllabus_explorer)
            last_message = next(
                (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
                state["messages"][-1],
            )
            user_query = str(last_message.content)

            # Étape 0 : l'étudiant répond-il au quiz en cours ? -> correction + score
            # Le quiz (avec son corrigé) est gardé dans context_data entre deux échanges.
            context = dict(state.get("context_data") or {})
            quiz_en_cours = context.get(CLE_QUIZ_EN_COURS)
            if quiz_en_cours and not is_new_quiz_request(user_query):
                user_answers = parse_user_answers(user_query, len(quiz_en_cours))
                if user_answers:
                    context.pop(CLE_QUIZ_EN_COURS)
                    correction = format_correction(quiz_en_cours, user_answers)
                    return {
                        "messages": [AIMessage(content=f"[{self.name}] {correction}")],
                        "current_agent": self.name,
                        "context_data": context,
                    }

            # Étape 1 : RAG ciblé sur le CONTENU du cours
            # - UE citée : filtre de métadonnées sur code_ue (toutes ses sections)
            # - sinon : recherche sémantique élargie
            # Puis on ne garde que les sections pédagogiques (description, compétences),
            # jamais l'en-tête (ECTS, heures) ni les modalités d'évaluation.
            code_ue = extract_code_ue(user_query)
            try:
                if code_ue:
                    candidates = vector_store.similarity_search(
                        "notions, concepts et méthodes enseignés", k=8, filter={"code_ue": code_ue}
                    )
                else:
                    candidates = vector_store.similarity_search(user_query, k=6)
                relevant_docs = select_course_content(candidates)[:MAX_EXTRAITS]
            except Exception:
                relevant_docs = []

            context_text = "\n\n".join(
                f"[{doc.metadata.get('code_ue', 'UE')} - {doc.metadata.get('section_title', '')}]\n"
                f"{doc.page_content}"
                for doc in relevant_docs
            )

            # Étape 2 : Exécution des outils Python déterministes (Règle d'or SLM)
            tool_results = process_domain_logic(user_query, relevant_docs)

            # Pas de contenu de cours : on répond sans appeler le SLM (évite un quiz inventé)
            if tool_results["status"] == "no_content":
                return {
                    "messages": [AIMessage(content=f"[{self.name}] {format_domain_response(tool_results)}")],
                    "current_agent": self.name,
                }


            # Étape 3 : Génération du QCM par le SLM (sortie JSON imposée)
            nb_questions = tool_results["nb_questions"]
            # Une question de réserve : Python en écarte parfois une (format, outil, admin)
            nb_a_generer = nb_questions + 1
            system_prompt = (
                f"Tu es l'agent '{self.name}', un enseignant qui rédige des QCM de révision.\n\n"
                f"CONTENU DU COURS :\n{context_text}\n\n"
                f"TÂCHE : rédige exactement {nb_a_generer} questions à choix multiples qui "
                "vérifient que l'étudiant a COMPRIS les notions techniques de ce cours.\n\n"
                "MÉTHODE :\n"
                "- Repère dans le contenu les CONCEPTS et MÉTHODES (modèles, principes, "
                "techniques, normes) puis consacre chaque question à un concept différent.\n"
                "- Demande une définition, le principe de fonctionnement, l'intérêt d'une méthode, "
                "une différence entre deux concepts ou l'application à un cas concret. "
                "Utilise tes connaissances de ces concepts.\n"
                "- Les 3 mauvaises options sont plausibles et du même domaine, mais fausses.\n\n"
                "- Options COURTES (une idée, moins de 15 mots), nettement différentes les unes "
                "des autres. Ne mélange pas les mêmes mots d'une option à l'autre.\n"
                "- Ne pose que des questions dont tu es SÛR de la réponse.\n\n"
                "INTERDIT :\n"
                "- Les questions sur la signification d'un sigle ou d'un acronyme.\n"
                "- Les questions dont la réponse est un nom d'outil, de logiciel ou de bibliothèque "
                "(« Quel outil permet… ? »).\n"
                "- Les questions sur l'organisation du cours (code, ECTS, heures, semestre, "
                "filière, responsable, prérequis, modalités d'évaluation, bibliographie).\n\n"
                "FORMAT :\n"
                "- Exactement 4 options différentes, UNE SEULE bonne réponse.\n"
                "- 'correct' = LETTRE de la bonne option (A = 1re, B = 2e, C = 3e, D = 4e) ; "
                "varie sa position.\n"
                "- Réponds UNIQUEMENT avec la liste JSON, sans texte avant ni après.\n\n"
                "EXEMPLE (pour un cours qui citerait les « arbres de défaillance ») :\n"
                '[{"question": "Dans un arbre de défaillance, que représente l\'événement '
                'placé au sommet ?", '
                '"options": ["Une cause élémentaire", "L\'événement redouté étudié", '
                '"Une barrière de sécurité", "Une porte logique ET"], '
                '"correct": "B"}]'
            )


            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_query),
            ]

            # Étape 4 : Python vérifie la sortie du SLM ; un SLM 3B rate parfois son JSON,
            # on retente alors une fois avant d'abandonner.
            quiz: list[dict[str, Any]] = []
            slm_indisponible = False
            for _ in range(NB_TENTATIVES):
                try:
                    response = llm.invoke(messages)
                except Exception:
                    slm_indisponible = True
                    break
                quiz = parse_quiz_output(str(response.content))[:nb_questions]
                if quiz:
                    break

            if quiz:
                # Le corrigé reste côté serveur : il sera donné après les réponses
                context[CLE_QUIZ_EN_COURS] = quiz
                response_text = format_quiz_for_student(quiz)
            elif slm_indisponible:
                # Fallback défensif en cas d'indisponibilité temporaire du SLM
                response_text = format_domain_response(tool_results)
            else:
                response_text = (
                    "Je n'ai pas réussi à générer un QCM valide à partir du cours. "
                    "Réessaie ou reformule ta demande."
                )

            # Préfixage obligatoire avec l'identifiant pour la traçabilité
            final_message = AIMessage(content=f"[{self.name}] {response_text}")

            return {
                "messages": [final_message],
                "current_agent": self.name,
                "context_data": context,
            }

        return node

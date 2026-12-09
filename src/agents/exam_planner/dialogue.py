"""Collecte progressive locale : aucune donnée académique n'est estimée par le modèle."""

import json
import re
import unicodedata
from copy import deepcopy
from typing import Any, cast

from langchain_core.messages import AIMessage

from src.core.state import AgentState

from .contracts import validate_planning_request
from .request_parsing import UE_CODE_PATTERN, structure_student_request
from .scope import is_reset_request


def plain(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c)
    )


def identify_intent(query: str, previous: str | None = None) -> str:
    # Les noms de champs JSON (priority_scores, assessment_label...) sont des
    # données, pas de nouvelles consignes de changement d'intention.
    if query.strip().startswith("{"):
        return previous or "allocation"
    text = plain(query)
    if re.search(r"\b(calendrier|planning|emploi du temps|pomodoro|creneaux?|sessions?)\b", text):
        return "calendar"
    if re.search(r"\b(repart\w*|allou\w*)\b", text):
        return "allocation"
    if re.search(r"\b(priorit\w*|prioris\w*|ordre|commencer|urgent\w*)\b", text):
        return "priorities"
    if re.search(
        r"\b(modalites?|baremes?|evaluations?|epreuves?|coefficients?|pourcentages?)\b", text
    ) and not re.search(r"\b(reviser|revisions?|prepare)\b", text):
        return "document"
    if re.search(r"\b(budget|minutes?|heures?)\b|\d\s*h\b", text):
        return "calendar" if previous == "calendar" else "allocation"
    return previous or "allocation"


def merge_request(previous: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Une correction entre tours remplace la valeur ; une absence ne l'efface pas."""
    result = deepcopy(previous)
    for key, value in update.items():
        if value is None:
            continue
        if isinstance(value, dict):
            result[key] = merge_request(
                result[key] if isinstance(result.get(key), dict) else {}, value
            )
        else:
            result[key] = deepcopy(value)
    return result


def merge_planning_request(previous: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Change de source uniquement si une seule alternative est explicitement fournie."""
    result = merge_request(previous, update)
    sources = [key for key in ("exams", "priority_scores") if update.get(key) is not None]
    if len(sources) == 1:
        other = "priority_scores" if sources[0] == "exams" else "exams"
        result.pop(other, None)
    return result


def restore_dialogue(state: AgentState) -> dict[str, Any]:
    """Restaure une copie valide ; ignore les instantanés mal formés."""
    context = state.get("context_data") or {}
    candidates = [context.get("exam_planner_dialogue")]
    candidates.extend(
        message.additional_kwargs.get("exam_planner_dialogue")
        for message in reversed(state.get("messages", [])) if isinstance(message, AIMessage)
    )
    for saved in candidates:
        if (isinstance(saved, dict) and isinstance(saved.get("request"), dict)
                and saved.get("intent") in ("document", "allocation", "priorities", "calendar")):
            return deepcopy(saved)
    return {"request": {}, "intent": None}


def extract_update(
    query: str, previous: dict[str, Any], *, intent: str = "allocation"
) -> dict[str, Any]:
    """Formats explicites FR/ISO et JSON pour les données structurées complexes."""
    if query.strip().startswith("{"):
        try:
            value = json.loads(query)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Le JSON est mal formé : vérifiez les guillemets, virgules et accolades."
            ) from exc
        if not isinstance(value, dict):
            raise ValueError("Fournissez un objet de données.")
        return value
    if intent == "document":
        codes = {code.upper() for code in UE_CODE_PATTERN.findall(query)}
        return {"exams": {code: {} for code in codes}} if codes else {}
    # Les durées des créneaux ne sont pas un budget supplémentaire.
    pattern = r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})\s*(?:à|a|–|->)\s*(?:(\d{4}-\d{2}-\d{2})[T ])?(\d{2}:\d{2})"
    slots = list(re.finditer(pattern, query))
    remaining = re.sub(pattern, "", query)
    codes = set(UE_CODE_PATTERN.findall(remaining.upper()))
    existing = previous.get("exams", {})
    if not isinstance(existing, dict):
        existing = {}
    # Une réponse sans UE n'est rattachée que si son destinataire est unique.
    if not codes and isinstance(existing, dict) and len(existing) == 1:
        remaining = next(iter(existing)) + " " + remaining
    extracted = structure_student_request(remaining)["request"]
    if slots:
        extracted["availability"] = [
            {"start": f"{m[1]}T{m[2]}", "end": f"{m[3] or m[1]}T{m[4]}"} for m in slots
        ]
    months = [
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
    ]
    french_dates = list(
        re.finditer(
            r"\b(\d{1,2})\s+(" + "|".join(months) + r")(?:\s+(\d{4}))?\b",
            remaining,
            re.IGNORECASE,
        )
    )
    if french_dates:
        for code, exam in extracted.get("exams", {}).items():
            # Ne jamais attribuer une date à plusieurs UE sans association explicite.
            segment = remaining
            if len(extracted["exams"]) > 1:
                match = re.search(
                    re.escape(code) + r"(.*?)(?=\b[A-Z]{2,3}_\d{3}\b|$)", remaining, re.IGNORECASE
                )
                segment = match[1] if match else ""
            matches = list(re.finditer(french_dates[0].re, segment))
            if len({m[0] for m in matches}) > 1:
                raise ValueError(f"Plusieurs dates pour {code} : précisez l'échéance.")
            if matches:
                m = matches[0]
                # Une correction sans année invalide l'ancienne date au lieu de
                # la réutiliser. Le contrat demandera une date complète avant calcul.
                value = (f"{m[3]}-{months.index(m[2].lower()) + 1:02d}-{int(m[1]):02d}"
                         if m[3] else m[0])
                if exam.get("exam_date") not in (None, value):
                    raise ValueError(f"Dates contradictoires pour {code}.")
                exam["exam_date"] = value
    # Les créneaux sont communs ; seules les données d'examen demandent une UE.
    ambiguous = re.search(
        r"maîtrise|maitrise|niveau|\d{4}-\d{2}-\d{2}|\d+(?:[.,]\d+)?\s*/\s*5\b",
        remaining, re.IGNORECASE,
    )
    if not codes and len(existing) > 1 and (ambiguous or french_dates):
        raise ValueError("Pour quelle UE donnez-vous ces précisions ? Indiquez son code.")
    # Mentionner une UE déjà couverte par les scores ne fournit pas un examen.
    scores = previous.get("priority_scores")
    if (isinstance(scores, dict) and codes and codes <= scores.keys()
            and all(value is None for exam in extracted.get("exams", {}).values()
                    for value in exam.values())):
        extracted.pop("exams", None)
    return cast(dict[str, Any], extracted)


def collect(state: AgentState, query: str) -> tuple[dict[str, Any], str, str | None]:
    context = state.get("context_data") or {}
    saved = restore_dialogue(state)
    request = saved["request"]
    intent = saved.get("intent")
    if is_reset_request(query):
        request, intent = {}, None
    elif "exam_planner" in context:
        supplied = context["exam_planner"]
        if not isinstance(supplied, dict):
            return request, intent or "allocation", "Les données de révision doivent être un objet."
        request = merge_planning_request(request, supplied)
    intent = identify_intent(query, intent)
    try:
        update = extract_update(query, request, intent=intent)
        # Un JSON de scores est une demande de calcul, même après une consultation.
        if query.strip().startswith("{") and "priority_scores" in update and intent == "document":
            intent = "allocation"
        request = merge_planning_request(request, update)
    except ValueError as exc:
        return request, intent, str(exc)
    return request, intent, None


def clarify(request: dict[str, Any], intent: str) -> str | None:
    if intent == "document":
        exams = request.get("exams")
        if not isinstance(exams, dict) or not exams:
            return "Quel code UE souhaitez-vous consulter pour les modalités et le barème ?"
        if any(not isinstance(code, str) or not code.strip() for code in exams):
            return "Corrigez le code UE : il doit être non vide."
        return None
    validation = validate_planning_request(request, intent=intent)
    if validation["data"] is not None:
        return None
    labels = {
        "total_minutes": "budget total de révision en minutes (total_minutes)",
        "exam_date": "date d'examen avec l'année (YYYY-MM-DD)",
        "mastery_level": "maîtrise entière de 0 à 5",
        "exams": "codes UE, échéances et maîtrise (ou scores explicites pour une répartition)",
        "availability": "disponibilités datées (ex. 2026-12-08T09:00 à 10:00)",
    }
    details = []
    for error in validation["errors"]:
        parts = error["field"].split(".")
        label = labels.get(parts[-1], error["field"])
        if len(parts) > 1 and parts[0] == "exams":
            label = f"{parts[1]} : {label}"
        if error["code"] != "missing":
            label += " — " + error["message"]
        details.append(label)
    purpose = {
        "priorities": "calculer vos priorités de révision",
        "calendar": "établir votre planning de révision (type Pomodoro)",
        "allocation": "répartir votre temps de révision",
    }[intent]
    prefix = (
        f"Pour {purpose}, précisez : "
        if validation["status"] == "missing_input"
        else "Données à corriger : "
    )
    return prefix + "; ".join(dict.fromkeys(details)) + "."

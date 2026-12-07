"""Outils Python déterministes pour l'agent exam_planner.

RÈGLE D'OR DE L'INGÉNIERIE SLM :
Tout calcul arithmétique, manipulation d'ensembles, algorithme de graphe,
validation de format JSON ou parsing par regex DOIT être exécuté en pur Python ici.
Ne laissez jamais le SLM faire des additions ou des détections de cycles.
"""

from datetime import date
from typing import Any

from .allocation import allocate_revision_time
from .availability import check_deadline_capacity, compute_availability_budget
from .contracts import validate_planning_request
from .evaluations import extract_exam_requirements
from .priorities import compute_priority_scores
from .request_parsing import (  # noqa: F401
    format_duration,
    parse_budget_minutes,
    parse_student_request,
    structure_student_request,
)
from .scheduling import generate_revision_schedule, validate_revision_schedule  # noqa: F401
from .syllabus import extract_evaluations, find_syllabus_file, load_ue_info  # noqa: F401
from .weighting import resolve_evaluation_weights


def process_exam_planning(
    query: str,
    retrieved_docs: list[Any],
    *,
    priority_scores: dict[str, float] | None = None,
    total_minutes: int | None = None,
    exams: dict[str, dict[str, Any]] | None = None,
    reference_date: date | str | None = None,
    availability: list[dict[str, str]] | None = None,
    session_parameters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Interface commune : arguments structurés ou extraction FR limitée du binôme.

    Les données extraites sont validées par le même contrat et passent dans le
    même moteur ; les échéances absentes ne sont pas remplacées par une valeur fictive.
    """
    extraction = None
    if exams is None and priority_scores is None:
        try:
            extraction = structure_student_request(query)
        except ValueError as exc:
            return {
                "status": "invalid_input", "documents_analyzed": len(retrieved_docs),
                "errors": [{"field": "query", "code": "conflict", "message": str(exc)}],
                "summary": str(exc),
            }
        request = extraction["request"].copy()
    else:
        request = {"exams": exams, "priority_scores": priority_scores}
    for key, value in {
        "total_minutes": total_minutes, "reference_date": reference_date,
        "availability": availability, "session_parameters": session_parameters,
    }.items():
        if value is not None:
            request[key] = value
    result = process_planning_request(request, retrieved_docs)
    if extraction is not None:
        result["request_extraction"] = extraction
        result.setdefault("warnings", []).extend(extraction["warnings"])
    return result


def process_planning_request(
    request: object, retrieved_docs: list[Any], *, intent: str = "allocation"
) -> dict[str, Any]:
    """Valide le contrat complet avant tout calcul de priorités ou de minutes.

    Les disponibilités fournies limitent le budget, pauses et plafond journalier
    compris. Les poids sont appliqués si toutes les épreuves ont une part fiable.
    Les disponibilités déclenchent le placement et la validation des sessions.
    """
    validation = validate_planning_request(request, intent=intent)
    data = validation["data"]
    if data is None:
        return {
            "status": validation["status"],
            "documents_analyzed": len(retrieved_docs),
            "errors": validation["errors"],
            "summary": " ".join(
                f"{error['field']} : {error['message']}" for error in validation["errors"]
            ),
        }

    budget = (compute_availability_budget(data)
              if "availability" in data and intent != "priorities" else None)
    usable_minutes = budget["usable_minutes"] if budget else data.get("total_minutes")
    if usable_minutes == 0:
        return {
            "status": "insufficient_availability",
            "documents_analyzed": len(retrieved_docs),
            "requested_total_minutes": data.get("total_minutes"),
            "total_minutes": 0,
            "availability_budget": budget,
            "summary": "Aucun temps de révision utilisable avant les échéances fournies.",
        }

    exams = data.get("exams")
    codes = list(exams) if exams is not None else list(data["priority_scores"])
    requirements = extract_exam_requirements(retrieved_docs, codes)
    reference_date = date.fromisoformat(data["reference_date"])
    weighting = None
    if exams is not None:
        exam_data = {code: dict(exam) for code, exam in exams.items()}
        weighting = resolve_evaluation_weights(exam_data, requirements)
        try:
            priority_scores = compute_priority_scores(
                exam_data, reference_date, evaluation_weights=weighting["weights"]
            )
        except ValueError:
            # Les entrées sont déjà validées ; seul un poids documentaire trop
            # faible pour la précision des scores peut imposer le repli numérique.
            weighting["status"] = "neutral_fallback"
            weighting["weights"] = dict.fromkeys(codes, 1.0)
            for detail in weighting["details"].values():
                detail["applied_factor"] = 1.0
            weighting["warnings"].append(
                "Pondération non appliquée au lot : précision numérique insuffisante."
            )
            priority_scores = compute_priority_scores(exam_data, reference_date)
    else:
        priority_scores = data["priority_scores"]
    if intent == "priorities":
        return {
            "status": "priorities", "priority_scores": priority_scores,
            "evaluation_requirements": requirements,
            "warnings": weighting["warnings"] if weighting else [],
        }
    if not any(score > 0 for score in priority_scores.values()):
        return {
            "status": "no_revision_priority", "documents_analyzed": len(retrieved_docs),
            "total_minutes": usable_minutes, "availability_budget": budget,
            "priority_scores": priority_scores, "priority_weighting": weighting,
            "evaluation_requirements": requirements,
            "summary": "Les épreuves sélectionnées ont toutes un poids nul : aucune répartition calculée.",
        }
    assert usable_minutes is not None
    allocated_minutes = allocate_revision_time(priority_scores, usable_minutes)
    deadline_check = check_deadline_capacity(allocated_minutes, data, budget) if budget else None
    warnings = (
        budget["warnings"] + deadline_check["warnings"]
        if budget is not None and deadline_check is not None else []
    )
    if weighting is not None:
        warnings += weighting["warnings"]
    schedule = (generate_revision_schedule(data, allocated_minutes)
                if budget else None)
    if schedule is not None:
        warnings += schedule["warnings"]
    return {
        "status": "success",
        "documents_analyzed": len(retrieved_docs),
        "requested_total_minutes": data.get("total_minutes"),
        "total_minutes": usable_minutes,
        "availability_budget": budget,
        "deadline_capacity_check": deadline_check,
        "revision_schedule": schedule,
        "warnings": warnings,
        "priority_scores": priority_scores,
        "priority_weighting": weighting,
        "reference_date": reference_date.isoformat() if exams is not None else None,
        "allocated_minutes": allocated_minutes,
        "evaluation_requirements": requirements,
        "summary": "Répartition du temps de révision calculée en Python.",
    }


def format_exam_planning_response(tool_results: dict[str, Any]) -> str:
    """Restitue les résultats calculés et les preuves sans génération de texte."""
    evaluations = []
    for code, requirement in tool_results.get("evaluation_requirements", {}).items():
        for assessment in requirement["assessments"]:
            details = [assessment["label"]]
            if assessment["weight_percent"] is not None:
                details.append(f"{assessment['weight_percent']:g} % de la note de l'UE")
            if assessment["coefficient"] is not None:
                details.append(f"coefficient {assessment['coefficient']:g}")
            sources = list(dict.fromkeys(
                source["source"] or source["chunk_id"]
                for source in assessment["sources"] if source["source"] or source["chunk_id"]
            ))
            if sources:
                details.append("source : " + ", ".join(sources))
            evaluations.append(f"- {code} ({requirement['status']}) : " + " ; ".join(details))
        if requirement["assessments"]:
            evaluations.extend(f"- {code} : {warning}" for warning in requirement["warnings"])
    evidence = "\nÉvaluations documentées :\n" + "\n".join(evaluations) if evaluations else ""
    if tool_results.get("status") == "priorities":
        scores = sorted(tool_results["priority_scores"].items(), key=lambda item: -item[1])
        return "Priorités de révision : " + "; ".join(
            f"{code} : {score:g}" for code, score in scores
        ) + "." + evidence + "\n" + " ".join(tool_results.get("warnings", []))
    if tool_results.get("status") == "success":
        allocation = "; ".join(
            f"{code_ue} : {minutes} min"
            for code_ue, minutes in tool_results["allocated_minutes"].items()
        )
        response = f"Répartition sur {tool_results['total_minutes']} min : {allocation}."
        schedule = tool_results.get("revision_schedule")
        if schedule is not None:
            label = "Planning validé" if schedule["status"] == "complete" else "Planning partiel"
            response += f"\n{label} :"
            for session in schedule["sessions"]:
                response += (
                    f"\n- {session['start'][:10]} {session['start'][11:]}–"
                    f"{session['end'][11:]} : {session['code_ue']} ({session['minutes']} min)"
                )
            if schedule["status"] != "complete":
                remaining = "; ".join(
                    f"{code} : {minutes} min"
                    for code, minutes in schedule["remaining_minutes"].items() if minutes
                )
                response += f"\nReste à placer : {remaining}."
        response += evidence
        if tool_results.get("warnings"):
            response += "\n" + " ".join(tool_results["warnings"])
        return response
    summary = tool_results.get("summary", "")
    analyzed = tool_results.get("documents_analyzed", 0)
    return f"{summary} ({analyzed} document(s) analysé(s))."

"""Placement déterministe et contrôle indépendant des sessions de révision.

Un seul placement par échéance croissante. Les minutes allouées ne sont jamais
réattribuées. Chaque bloc, même court ou suivi d'un changement d'UE, compte
pour la cadence des pauses. Une sortie partielle ne prouve pas l'impossibilité
d'un autre ordonnancement.
"""

from datetime import datetime, timedelta
from typing import Any

from .availability import normalize_availability
from .contracts import PlanningRequest, validate_planning_request


def _inputs(
    request: object, allocation: object
) -> tuple[PlanningRequest | None, dict[str, Any] | None]:
    validation = validate_planning_request(request, require_availability=True)
    data = validation["data"]
    if data is None:
        return None, {"status": validation["status"], "errors": validation["errors"]}
    codes = set(data.get("exams", data.get("priority_scores", {})))
    if (not isinstance(allocation, dict) or set(allocation) != codes
            or any(type(value) is not int or value < 0 for value in allocation.values())):
        return None, {"status": "invalid_input", "errors": [{
            "field": "allocated_minutes", "code": "invalid",
            "message": "Fournissez un entier positif ou nul pour chaque UE, sans code supplémentaire.",
        }]}
    if "total_minutes" in data and sum(allocation.values()) > data["total_minutes"]:
        return None, {"status": "invalid_input", "errors": [{
            "field": "allocated_minutes", "code": "conflict",
            "message": "La somme attribuée dépasse le budget demandé.",
        }]}
    return data, None


def generate_revision_schedule(
    request: object, allocated_minutes: dict[str, int]
) -> dict[str, Any]:
    """Place les sessions par échéance croissante puis par code UE.

    Les allocations pondérées sont conservées. Une sortie partielle ne démontre
    pas qu'aucun autre placement ne pourrait remplir toutes les disponibilités.
    """
    data, error = _inputs(request, allocated_minutes)
    if error is not None:
        return error
    assert data is not None
    exams = data.get("exams", {})
    order = sorted(allocated_minutes, key=lambda code: (
        exams[code]["exam_date"] if exams else "", code
    ))
    params = data["session_parameters"]
    exams = data.get("exams", {})
    remaining = dict(allocated_minutes)
    sessions = []
    current_day = None
    completed = daily_work = 0
    previous_end = None
    for slot in normalize_availability(data["availability"]):
        cursor = datetime.fromisoformat(slot["start"])
        end = datetime.fromisoformat(slot["end"])
        day = cursor.date().isoformat()
        if day != current_day:
            current_day = day
            completed = daily_work = 0
            previous_end = None
        while cursor < end and daily_work < params["max_daily_work_minutes"]:
            eligible = [code for code in order if remaining[code] > 0 and (
                not exams or day < exams[code]["exam_date"]
            )]
            if not eligible:
                break
            if previous_end is not None:
                pause = (params["long_break_minutes"]
                         if completed % params["sessions_before_long_break"] == 0
                         else params["short_break_minutes"])
                gap = int((cursor - previous_end).total_seconds() // 60)
                available = int((end - cursor).total_seconds() // 60)
                # Comparer avant timedelta : les pauses acceptent de grands entiers.
                rest = max(0, pause - gap)
                if rest >= available:
                    break
                cursor += timedelta(minutes=rest)
            code = eligible[0]
            minutes = min(remaining[code], params["work_minutes"],
                          params["max_daily_work_minutes"] - daily_work,
                          int((end - cursor).total_seconds() // 60))
            finish = cursor + timedelta(minutes=minutes)
            sessions.append({"code_ue": code, "start": cursor.isoformat(timespec="minutes"),
                             "end": finish.isoformat(timespec="minutes"), "minutes": minutes})
            remaining[code] -= minutes
            daily_work += minutes
            completed += 1
            previous_end = cursor = finish
    validation = validate_revision_schedule(data, allocated_minutes, sessions)
    if validation["status"] == "invalid":
        return {
            "status": "invalid_schedule", "sessions": [], "scheduled_minutes": 0,
            "remaining_minutes": dict(allocated_minutes), "validation": validation,
            "warnings": ["Aucun planning validé : toutes les minutes restent à placer."],
        }
    warnings = []
    if any(remaining.values()):
        warnings.append(
            f"Planning partiel : {sum(remaining.values())} min restent à placer. "
            "Les allocations sont conservées ; un autre ordonnancement peut être nécessaire."
        )
    if not exams:
        warnings.append("Planning sans contrôle des échéances : dates d'examen absentes.")
    return {
        "status": ("complete" if validation["status"] == "valid" else
                   "partial" if validation["status"] == "incomplete" else "invalid_schedule"),
        "sessions": sessions, "scheduled_minutes": sum(s["minutes"] for s in sessions),
        "remaining_minutes": remaining, "validation": validation, "warnings": warnings,
    }


def validate_revision_schedule(
    request: object, allocated_minutes: dict[str, int], sessions: object
) -> dict[str, Any]:
    """Contrôle un planning sans faire confiance à son générateur.

    Vérifie les heures, durées, disponibilités, échéances, chevauchements,
    pauses, plafonds quotidiens et totaux par UE. Une minute non placée donne
    incomplete ; une contrainte violée donne invalid.
    """
    data, error = _inputs(request, allocated_minutes)
    if error is not None:
        return error
    assert data is not None
    errors = []

    def issue(field, message):
        errors.append({"field": field, "message": message})

    if not isinstance(sessions, list):
        return {"status": "invalid", "errors": [
            {"field": "sessions", "message": "Une liste de sessions est requise."}
        ]}
    params = data["session_parameters"]
    exams = data.get("exams", {})
    slots = normalize_availability(data["availability"])
    totals = dict.fromkeys(allocated_minutes, 0)
    parsed = []
    for index, session in enumerate(sessions):
        field = f"sessions.{index}"
        if not isinstance(session, dict) or set(session) != {"code_ue", "start", "end", "minutes"}:
            issue(field, "Champs requis : code_ue, start, end, minutes uniquement.")
            continue
        code = session["code_ue"]
        if not isinstance(code, str) or code not in totals:
            issue(field, "Code UE inconnu.")
            continue
        try:
            start, end = [datetime.strptime(session[key], "%Y-%m-%dT%H:%M")
                          for key in ("start", "end")]
            if any(value.isoformat(timespec="minutes") != session[key]
                   for key, value in (("start", start), ("end", end))):
                raise ValueError
        except (ValueError, TypeError):
            issue(field, "Dates/heures locales strictes YYYY-MM-DDTHH:MM requises.")
            continue
        minutes = session["minutes"]
        if (type(minutes) is not int or not 0 < minutes <= params["work_minutes"]
                or end <= start or end.date() != start.date()
                or (end - start).total_seconds() != minutes * 60):
            issue(field, "Durée de session incorrecte.")
            continue
        if not any(slot["start"] <= session["start"] and session["end"] <= slot["end"]
                   for slot in slots):
            issue(field, "Session hors disponibilités.")
        if exams and start.date().isoformat() >= exams[code]["exam_date"]:
            issue(field, "Session le jour de l'examen ou après son échéance.")
        totals[code] += minutes
        parsed.append((start, end, minutes, index))
    previous_end = None
    current_day = None
    completed = daily_work = 0
    for start, end, minutes, index in sorted(parsed):
        day = start.date()
        if day != current_day:
            current_day = day
            completed = daily_work = 0
            previous_end = None
        if previous_end is not None:
            pause = (params["long_break_minutes"]
                     if completed % params["sessions_before_long_break"] == 0
                     else params["short_break_minutes"])
            if (start - previous_end).total_seconds() // 60 < pause:
                issue(f"sessions.{index}", "Chevauchement ou pause insuffisante.")
        daily_work += minutes
        if daily_work > params["max_daily_work_minutes"]:
            issue(f"sessions.{index}", "Plafond quotidien de travail dépassé.")
        previous_end = max(previous_end, end) if previous_end else end
        completed += 1
    for code, total in totals.items():
        if total > allocated_minutes[code]:
            issue(f"allocated_minutes.{code}", "Minutes planifiées supérieures à l'allocation.")
    remaining = {code: max(0, allocated_minutes[code] - total) for code, total in totals.items()}
    return {
        "status": "invalid" if errors else "incomplete" if any(remaining.values()) else "valid",
        "errors": errors, "scheduled_by_ue": totals, "remaining_minutes": remaining,
        "deadlines_checked": bool(exams),
    }

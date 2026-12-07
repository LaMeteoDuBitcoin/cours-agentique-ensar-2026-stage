"""Capacité de révision dans les créneaux fournis, hors estimation académique.

Les pauses sont réservées pour un flux chronologique de sessions génériques.
Aucune session n'est affectée à une UE : le placement définitif reste à réaliser.
"""

from datetime import datetime, timedelta
from typing import Any, TypedDict

from .contracts import (
    AvailabilityInput,
    PlanningRequest,
    SessionParameters,
    validate_planning_request,
)


class DayCapacity(TypedDict):
    date: str
    wall_minutes: int
    work_minutes: int
    reserved_break_minutes: int


def normalize_availability(slots: list[AvailabilityInput]) -> list[AvailabilityInput]:
    """Trie et fusionne les créneaux adjacents d'une même journée, déjà validés."""
    normalized: list[AvailabilityInput] = []
    for slot in sorted(slots, key=lambda item: item["start"]):
        if (normalized and normalized[-1]["end"] == slot["start"]
                and normalized[-1]["start"][:10] == slot["start"][:10]):
            normalized[-1]["end"] = slot["end"]
        else:
            normalized.append({"start": slot["start"], "end": slot["end"]})
    return normalized


def _break_minutes(work: int, completed: int, params: SessionParameters) -> int:
    if work == 0:
        return 0
    sessions = (work + params["work_minutes"] - 1) // params["work_minutes"]
    breaks = sessions - 1  # Pas de pause terminale.
    cadence = params["sessions_before_long_break"]
    long_breaks = (completed + breaks) // cadence - completed // cadence
    return (
        long_breaks * params["long_break_minutes"]
        + (breaks - long_breaks) * params["short_break_minutes"]
    )


def _daily_capacity(
    slots: list[AvailabilityInput], params: SessionParameters
) -> list[DayCapacity]:
    days: list[DayCapacity] = []
    previous_end: datetime | None = None
    completed = 0
    for slot in slots:
        start = datetime.fromisoformat(slot["start"])
        end = datetime.fromisoformat(slot["end"])
        day = start.date().isoformat()
        if not days or days[-1]["date"] != day:
            days.append({"date": day, "wall_minutes": 0, "work_minutes": 0,
                         "reserved_break_minutes": 0})
            previous_end = None
            completed = 0
        capacity = days[-1]
        wall = int((end - start).total_seconds() // 60)
        capacity["wall_minutes"] += wall
        remaining_daily = params["max_daily_work_minutes"] - capacity["work_minutes"]
        if remaining_daily == 0:
            continue
        blocked = 0
        if previous_end is not None:
            pause = (
                params["long_break_minutes"]
                if completed % params["sessions_before_long_break"] == 0
                else params["short_break_minutes"]
            )
            gap = int((start - previous_end).total_seconds() // 60)
            blocked = min(wall, max(0, pause - gap))
        effective_start = start + timedelta(minutes=blocked)
        capacity["reserved_break_minutes"] += blocked
        available = max(0, wall - blocked)
        # La durée inclut les pauses internes ; chercher le plus grand travail
        # entier compatible avec ce créneau et le plafond journalier restant.
        low, high = 0, min(available, remaining_daily)
        while low < high:
            candidate = (low + high + 1) // 2
            elapsed = candidate + _break_minutes(candidate, completed, params)
            if elapsed <= available:
                low = candidate
            else:
                high = candidate - 1
        work = low
        if work:
            pauses = _break_minutes(work, completed, params)
            capacity["work_minutes"] += work
            capacity["reserved_break_minutes"] += pauses
            previous_end = effective_start + timedelta(minutes=work + pauses)
            completed += (work + params["work_minutes"] - 1) // params["work_minutes"]
    return days


def compute_availability_budget(request: object) -> dict[str, Any]:
    """Valide puis calcule le budget de travail utilisable, sans générer de planning.

    Le budget demandé est un plafond facultatif en présence de disponibilités.
    Sans heure d'examen, sa journée entière est exclue. Les capacités par UE
    partagent les mêmes créneaux et ne doivent jamais être additionnées.
    """
    validation = validate_planning_request(request, require_availability=True)
    data = validation["data"]
    if data is None:
        return {"status": validation["status"], "errors": validation["errors"]}
    return _budget_from_validated(data)


def _budget_from_validated(data: PlanningRequest) -> dict[str, Any]:
    slots = normalize_availability(data["availability"])
    params = data["session_parameters"]
    exams = data.get("exams", {})
    deadlines = sorted({exam["exam_date"] for exam in exams.values()})
    cutoff = deadlines[-1] if deadlines else None
    eligible = [slot for slot in slots if cutoff is None or slot["start"][:10] < cutoff]
    excluded = [slot for slot in slots if cutoff is not None and slot["start"][:10] >= cutoff]
    days = _daily_capacity(eligible, params)
    capacity = sum(day["work_minutes"] for day in days)
    requested = data.get("total_minutes")
    usable = capacity if requested is None else min(requested, capacity)
    unavailable = 0 if requested is None else max(0, requested - capacity)
    capacity_by_deadline = {
        deadline: sum(day["work_minutes"] for day in days if day["date"] < deadline)
        for deadline in deadlines
    }
    warnings = []
    if unavailable:
        warnings.append(
            f"Budget demandé de {requested} min limité à {usable} min de travail utilisable."
        )
    if not capacity:
        warnings.append("Aucune minute de travail utilisable dans les créneaux retenus.")
    if not exams:
        warnings.append("Échéances absentes : la capacité n'est pas contrôlée par date d'examen.")
    return {
        "status": "unavailable" if usable == 0 else "limited" if unavailable else "sufficient",
        "requested_minutes": requested,
        "available_work_minutes": capacity,
        "usable_minutes": usable,
        "unavailable_minutes": unavailable,
        "available_wall_minutes": sum(day["wall_minutes"] for day in days),
        "reserved_break_minutes": sum(day["reserved_break_minutes"] for day in days),
        "normalized_slots": eligible,
        "excluded_slots": excluded,
        "daily_capacity": days,
        "capacity_by_deadline": capacity_by_deadline,
        "capacity_by_ue": {
            code: capacity_by_deadline[exam["exam_date"]] for code, exam in exams.items()
        },
        "exam_day_policy": "excluded_without_exam_time",
        "warnings": warnings,
    }


def check_deadline_capacity(
    allocation: dict[str, int], data: PlanningRequest, budget: dict[str, Any]
) -> dict[str, Any]:
    """Vérifie une condition nécessaire par échéance, sans certifier un planning.

    Les demandes des UE ayant des échéances communes ou successives sont cumulées
    et comparées à la capacité partagée. Les pauses aux changements d'UE et le
    placement précis des futures sessions restent à contrôler par l'ordonnanceur.
    """
    exams = data.get("exams", {})
    checks = []
    warnings = []
    for deadline, capacity in budget["capacity_by_deadline"].items():
        codes = [code for code, exam in exams.items() if exam["exam_date"] <= deadline]
        demand = sum(allocation[code] for code in codes)
        checks.append({"deadline": deadline, "ues": codes,
                       "allocated_minutes": demand, "available_minutes": capacity})
        if demand > capacity:
            warnings.append(
                f"Avant le {deadline}, {demand} min attribuées pour {capacity} min disponibles "
                f"({', '.join(codes)}) : répartition à revoir avant placement des sessions."
            )
    return {
        "status": "violated" if warnings else "passed" if exams else "not_checked",
        "checks": checks,
        "warnings": warnings,
    }

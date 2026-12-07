"""Contrat et validation pure des données structurées du planificateur.

Aucune extraction en français, consultation de syllabus ou estimation de charge.
Les dates/heures sont locales, à la minute, sans conversion de fuseau horaire.
"""

from datetime import date, datetime
from math import isfinite
from typing import Any, Literal, TypedDict, cast


class ExamSelection(TypedDict, total=False):
    assessment_label: str
    assessment_session: Literal["main", "resit"]


class ExamInput(ExamSelection):
    exam_date: str
    mastery_level: int


class AvailabilityInput(TypedDict):
    start: str
    end: str


class SessionParameters(TypedDict):
    work_minutes: int
    short_break_minutes: int
    long_break_minutes: int
    sessions_before_long_break: int
    max_daily_work_minutes: int


class PlanningRequest(TypedDict, total=False):
    total_minutes: int
    reference_date: str
    exams: dict[str, ExamInput]
    priority_scores: dict[str, float]
    availability: list[AvailabilityInput]
    session_parameters: SessionParameters


class ValidationIssue(TypedDict):
    field: str
    code: Literal["missing", "invalid", "conflict", "unknown"]
    message: str


class ValidationResult(TypedDict):
    status: Literal["valid", "missing_input", "invalid_input"]
    errors: list[ValidationIssue]
    data: PlanningRequest | None


def validate_planning_request(
    request: object, *, require_availability: bool = False, intent: str = "allocation"
) -> ValidationResult:
    """Retourne toutes les erreurs détectables ou une copie normalisée du contrat.

    Une entrée incorrecte ne produit jamais de données partiellement utilisables.
    Les absences et None signifient « manquant » ; les champs inconnus sont rejetés.
    Les objets date de référence sont acceptés pour compatibilité Python et
    convertis en YYYY-MM-DD. Aucune autre conversion implicite n'est effectuée.
    """
    if intent == "calendar":
        require_availability = True
    errors: list[ValidationIssue] = []

    def issue(field: str, code: Literal["missing", "invalid", "conflict", "unknown"],
              message: str) -> None:
        errors.append({"field": field, "code": code, "message": message})

    def unknown_fields(value: dict, allowed: set[str], prefix: str = "") -> None:
        for key in value:
            if key not in allowed:
                issue(f"{prefix}{key}", "unknown", "Champ non reconnu.")

    def integer(value: Any, field: str, minimum: int, maximum: int | None = None) -> bool:
        if value is None:
            issue(field, "missing", "Valeur entière requise.")
        elif type(value) is not int or value < minimum or (
            maximum is not None and value > maximum
        ):
            bounds = f" entre {minimum} et {maximum}" if maximum is not None else f" >= {minimum}"
            issue(field, "invalid", f"Un entier{bounds} est requis, sans booléen.")
        else:
            return True
        return False

    def calendar_date(value: Any, field: str) -> date | None:
        if value is None:
            issue(field, "missing", "Date requise au format YYYY-MM-DD.")
            return None
        if isinstance(value, str):
            try:
                parsed = date.fromisoformat(value)
                if parsed.isoformat() == value:
                    return parsed
            except ValueError:
                pass
        issue(field, "invalid", "Date invalide : format YYYY-MM-DD requis.")
        return None

    data: PlanningRequest = {}
    if not isinstance(request, dict):
        issue("request", "invalid", "La demande doit être un dictionnaire.")
    else:
        unknown_fields(request, set(PlanningRequest.__annotations__))
        reference: date | None
        ref_value = request.get("reference_date")
        if ref_value is None:
            reference = date.today()
        elif type(ref_value) is date:
            reference = ref_value
        else:
            reference = calendar_date(ref_value, "reference_date")
        if reference is not None:
            data["reference_date"] = reference.isoformat()

        budget = request.get("total_minutes")
        # En présence de créneaux, le budget peut être calculé à l'étape capacité.
        needs_budget = intent not in {"priorities", "calendar"} and request.get("availability") is None
        if (budget is not None or needs_budget) and integer(
            budget, "total_minutes", 1
        ):
            data["total_minutes"] = cast(int, budget)

        exams = request.get("exams")
        scores = request.get("priority_scores")
        if intent == "calendar" and exams is None:
            issue("exams", "missing", "Fournissez les échéances et la maîtrise par UE pour le calendrier.")
        if exams is None and scores is None:
            issue("exams", "missing", "Fournissez les examens ou les scores de priorité.")
        if exams is not None and scores is not None:
            issue("priority_scores", "conflict", "Fournissez les examens ou les scores, pas les deux.")

        if exams is not None:
            normalized_exams: dict[str, ExamInput] = {}
            if not isinstance(exams, dict) or not exams:
                issue("exams", "invalid", "Au moins un examen doit être fourni par code UE.")
            else:
                for code, exam in exams.items():
                    path = f"exams.{code}"
                    if not isinstance(code, str) or not code.strip() or code != code.strip():
                        issue(path, "invalid", "Code UE non vide, sans espaces aux extrémités requis.")
                    if not isinstance(exam, dict):
                        issue(path, "invalid", "Les données de l'examen doivent être un dictionnaire.")
                        continue
                    unknown_fields(exam, {
                        "exam_date", "mastery_level", "assessment_label", "assessment_session"
                    }, f"{path}.")
                    deadline = calendar_date(exam.get("exam_date"), f"{path}.exam_date")
                    mastery = exam.get("mastery_level")
                    mastery_valid = integer(mastery, f"{path}.mastery_level", 0, 5)
                    if deadline is not None and reference is not None and deadline < reference:
                        issue(f"{path}.exam_date", "invalid", "La date d'examen est déjà passée.")
                    if deadline is not None and mastery_valid:
                        normalized_exams[code] = {
                            "exam_date": deadline.isoformat(), "mastery_level": cast(int, mastery)
                        }
                    label = exam.get("assessment_label")
                    if label is not None:
                        if not isinstance(label, str) or not label.strip() or label != label.strip():
                            issue(f"{path}.assessment_label", "invalid",
                                  "Le libellé doit être une chaîne non vide sans espaces aux extrémités.")
                        elif code in normalized_exams:
                            normalized_exams[code]["assessment_label"] = label
                    session = exam.get("assessment_session")
                    if session is not None:
                        if session not in ("main", "resit"):
                            issue(f"{path}.assessment_session", "invalid",
                                  "La session doit être main ou resit.")
                        elif code in normalized_exams:
                            normalized_exams[code]["assessment_session"] = session
            data["exams"] = normalized_exams

        if scores is not None:
            normalized_scores: dict[str, float] = {}
            if not isinstance(scores, dict) or not scores:
                issue("priority_scores", "invalid", "Un dictionnaire non vide de scores est requis.")
            else:
                for code, score in scores.items():
                    path = f"priority_scores.{code}"
                    if not isinstance(code, str) or not code.strip() or code != code.strip():
                        issue(path, "invalid", "Code UE non vide, sans espaces aux extrémités requis.")
                    try:
                        valid = type(score) in (int, float) and isfinite(score) and score >= 0
                    except OverflowError:
                        valid = False
                    if not valid:
                        issue(path, "invalid", "Le score doit être un nombre fini positif ou nul.")
                    else:
                        normalized_scores[code] = float(score)
                if normalized_scores and not any(normalized_scores.values()):
                    issue("priority_scores", "invalid", "Au moins un score doit être positif.")
            data["priority_scores"] = normalized_scores

        availability = request.get("availability")
        if availability is None and require_availability:
            issue("availability", "missing", "Fournissez les disponibilités pour un planning daté.")
        if availability is not None:
            slots: list[AvailabilityInput] = []
            intervals: list[tuple[datetime, datetime, int]] = []
            if not isinstance(availability, list) or not availability:
                issue("availability", "invalid", "Une liste non vide de créneaux est requise.")
            else:
                for index, slot in enumerate(availability):
                    path = f"availability.{index}"
                    if not isinstance(slot, dict):
                        issue(path, "invalid", "Un créneau doit être un dictionnaire start/end.")
                        continue
                    unknown_fields(slot, {"start", "end"}, f"{path}.")
                    endpoints = []
                    for key in ("start", "end"):
                        value = slot.get(key)
                        parsed_time = None
                        if isinstance(value, str):
                            try:
                                candidate = datetime.strptime(value, "%Y-%m-%dT%H:%M")
                                if candidate.isoformat(timespec="minutes") == value:
                                    parsed_time = candidate
                            except ValueError:
                                pass
                        if parsed_time is None:
                            issue(f"{path}.{key}", "missing" if value is None else "invalid",
                                  "Date/heure locale requise au format YYYY-MM-DDTHH:MM.")
                        endpoints.append(parsed_time)
                    start, end = endpoints
                    if start is None or end is None:
                        continue
                    if end <= start or end.date() != start.date():
                        issue(path, "invalid", "Le créneau doit commencer avant sa fin, le même jour.")
                    elif reference is not None and start.date() < reference:
                        issue(path, "invalid", "Le créneau est antérieur à la date de référence.")
                    else:
                        intervals.append((start, end, index))
                        slots.append({"start": slot["start"], "end": slot["end"]})
                latest_end: datetime | None = None
                for start, end, index in sorted(intervals):
                    if latest_end is not None and start < latest_end:
                        issue(f"availability.{index}", "conflict", "Ce créneau en chevauche un autre.")
                    latest_end = max(latest_end, end) if latest_end is not None else end
            data["availability"] = slots

        defaults: SessionParameters = {
            "work_minutes": 25, "short_break_minutes": 5, "long_break_minutes": 15,
            "sessions_before_long_break": 4, "max_daily_work_minutes": 480,
        }
        parameters = request.get("session_parameters")
        if parameters is not None and not isinstance(parameters, dict):
            issue("session_parameters", "invalid", "Les paramètres doivent être un dictionnaire.")
        else:
            supplied = parameters or {}
            unknown_fields(supplied, set(defaults), "session_parameters.")
            validated: dict[str, int] = {}
            for key, default in defaults.items():
                value = supplied.get(key, default)
                minimum = 0 if key in {"short_break_minutes", "long_break_minutes"} else 1
                maximum = 480 if key in {"work_minutes", "max_daily_work_minutes"} else None
                if integer(value, f"session_parameters.{key}", minimum, maximum):
                    validated[key] = value
            if {"work_minutes", "max_daily_work_minutes"} <= validated.keys() and (
                validated["work_minutes"] > validated["max_daily_work_minutes"]
            ):
                issue("session_parameters.work_minutes", "conflict",
                      "Une session ne peut pas dépasser la limite de travail quotidienne.")
            if {"short_break_minutes", "long_break_minutes"} <= validated.keys() and (
                validated["short_break_minutes"] > validated["long_break_minutes"]
            ):
                issue("session_parameters.long_break_minutes", "conflict",
                      "La pause longue doit être au moins aussi longue que la pause courte.")
            data["session_parameters"] = cast(SessionParameters, {**defaults, **validated})

    status: Literal["valid", "missing_input", "invalid_input"] = "valid"
    if errors:
        status = "missing_input" if all(e["code"] == "missing" for e in errors) else "invalid_input"
    return {"status": status, "errors": errors, "data": None if errors else data}

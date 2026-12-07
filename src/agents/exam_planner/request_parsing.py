"""Extraction FR limitée, adaptée des helpers du binôme.

Les données extraites sont des propositions : le contrat commun reste obligatoire.
Aucune date relative, disponibilité ou pondération documentaire n'est inventée.
"""

import re
from decimal import Decimal
from typing import Any

UE_CODE_PATTERN = re.compile(r"\b([A-Z]{2,3}_\d{3})\b", re.IGNORECASE)
NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
MASTERY_PATTERNS = [
    re.compile(r"(?:maîtrise|maitrise|niveau)[^\d+-]{0,5}(" + NUMBER + r")", re.IGNORECASE),
    re.compile(r"(" + NUMBER + r")\s*/\s*5\b"),
    re.compile(r"^\s*[:=(]\s*(?!\d{4}-\d{2}-\d{2})(" + NUMBER + r")"),
]
WEIGHT_PATTERN = re.compile(r"poids[^\d+-]{0,5}(" + NUMBER + r")\s*(%?)", re.IGNORECASE)
HOURS_PATTERN = re.compile(
    r"(?<![\w.,+-])(" + NUMBER + r")\s*(?:heures?\b|h)"
    r"(?:\s*(\d{1,2})(?:\s*(?:minutes?|min|mn)\b)?)?(?![^\W\d])", re.IGNORECASE,
)
MINUTES_PATTERN = re.compile(
    r"(?<![\w.,+-])(" + NUMBER + r")\s*(?:minutes?|min|mn)\b", re.IGNORECASE
)
DATE_PATTERN = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
LABEL_PATTERN = re.compile(r'(?:épreuve|epreuve|évaluation|evaluation)\s*[:=]?\s*["«]([^"»]+)["»]',
                           re.IGNORECASE)


def _segments(query: str) -> list[tuple[str, str]]:
    matches = list(UE_CODE_PATTERN.finditer(query))
    return [(match.group(1).upper(), query[match.end():matches[i + 1].start()
             if i + 1 < len(matches) else len(query)]) for i, match in enumerate(matches)]


def parse_student_request(query: str) -> dict[str, dict[str, float | None]]:
    """Reconnaît les codes et niveaux explicites, sans masquer les contradictions."""
    result: dict[str, dict[str, float | None]] = {}
    for code, segment in _segments(query):
        mastery_values = {
            float(match.group(1).replace(",", "."))
            for pattern in MASTERY_PATTERNS for match in pattern.finditer(segment)
        }
        if len(mastery_values) > 1:
            raise ValueError(f"Niveaux de maîtrise contradictoires pour {code}.")
        mastery = next(iter(mastery_values)) if mastery_values else None
        weight_values = set()
        for match in WEIGHT_PATTERN.finditer(segment):
            value = float(match.group(1).replace(",", "."))
            weight_values.add(value / 100 if match.group(2) else value)
        if len(weight_values) > 1:
            raise ValueError(f"Poids déclarés contradictoires pour {code}.")
        weight = next(iter(weight_values)) if weight_values else None
        values = {"maitrise": mastery, "poids_epreuve": weight}
        if code in result:
            for key, declared_value in values.items():
                if declared_value is not None and result[code][key] not in (None, declared_value):
                    raise ValueError(f"Valeurs contradictoires pour {code} : {key}.")
                if declared_value is not None:
                    result[code][key] = declared_value
        else:
            result[code] = values
    return result


def parse_budget_minutes(query: str) -> int | None:
    """Reconnaît une durée explicite à la minute, sans arrondi ni choix arbitraire."""
    durations = []
    hour_spans = []
    for match in HOURS_PATTERN.finditer(query):
        hours = Decimal(match.group(1).replace(",", "."))
        remainder = int(match.group(2) or 0)
        if remainder >= 60 or (match.group(2) and hours != hours.to_integral_value()):
            raise ValueError("Durée ambiguë : minutes après les heures attendues entre 0 et 59.")
        durations.append(hours * 60 + remainder)
        hour_spans.append(match.span())
    for match in MINUTES_PATTERN.finditer(query):
        if not any(start <= match.start() < end for start, end in hour_spans):
            durations.append(Decimal(match.group(1).replace(",", ".")))
    if not durations:
        return None
    if any(value != value.to_integral_value() for value in durations):
        raise ValueError("Le budget doit correspondre à un nombre entier de minutes.")
    if len(set(durations)) != 1:
        raise ValueError("Plusieurs budgets différents : précisez un budget total unique.")
    return int(durations[0])


def format_duration(minutes: int) -> str:
    """Format de durée repris du binôme, sans effet sur les calculs."""
    hours, rest = divmod(minutes, 60)
    if hours == 0:
        return f"{rest} min"
    return f"{hours}h{rest:02d}" if rest else f"{hours}h"


def structure_student_request(query: str) -> dict[str, Any]:
    """Propose les entrées du contrat et les limites de l'extraction.

    La date ISO et le libellé entre guillemets doivent suivre leur code UE.
    Les poids déclarés restent des indications non vérifiées et ne remplacent
    jamais les preuves documentaires. Les dates absentes restent à None.
    """
    parsed = parse_student_request(query)
    exams: dict[str, dict[str, Any]] = {}
    warnings = []
    for code, values in parsed.items():
        mastery = values["maitrise"]
        exams[code] = {
            "mastery_level": int(mastery) if mastery is not None and mastery.is_integer() else mastery,
            "exam_date": None,
        }
        if values["poids_epreuve"] is not None:
            warnings.append(f"{code} : poids déclaré conservé comme indication ; "
                            "la pondération nécessite l'épreuve et les sources documentaires.")
    for code, segment in _segments(query):
        dates = set(DATE_PATTERN.findall(segment))
        if len(dates) > 1:
            raise ValueError(f"Plusieurs dates pour {code} : précisez l'échéance.")
        if dates:
            value = next(iter(dates))
            if exams[code]["exam_date"] not in (None, value):
                raise ValueError(f"Dates contradictoires pour {code}.")
            exams[code]["exam_date"] = value
        labels = set(LABEL_PATTERN.findall(segment))
        if len(labels) > 1:
            raise ValueError(f"Plusieurs épreuves sélectionnées pour {code}.")
        if labels:
            label = next(iter(labels))
            if exams[code].get("assessment_label") not in (None, label):
                raise ValueError(f"Épreuves contradictoires pour {code}.")
            exams[code]["assessment_label"] = label
    request: dict[str, Any] = {}
    if exams:
        request["exams"] = exams
    budget = parse_budget_minutes(query)
    if budget is not None:
        request["total_minutes"] = budget
    return {"request": request, "warnings": warnings, "declared": parsed}

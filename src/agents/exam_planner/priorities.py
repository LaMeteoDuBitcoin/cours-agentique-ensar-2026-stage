"""Scores de révision fondés sur l'échéance et la maîtrise déclarée."""

from datetime import date
from math import isfinite
from typing import Any


def compute_priority_scores(
    exams: dict[str, dict[str, Any]],
    reference_date: date | None = None,
    *,
    evaluation_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Calcule (6 - mastery_level) / max(jours_restants, 1), puis applique le poids.

    evaluation_weights contient les parts d'évaluation résolues, entre 0 et 1,
    pour exactement les mêmes UE. Sans poids, le comportement initial est conservé.

    Chaque examen fournit exam_date (texte YYYY-MM-DD) et mastery_level
    (entier de 0 = aucune maîtrise à 5 = très bonne maîtrise).
    Le poids minimal de 1 conserve une révision même avec une maîtrise de 5.
    Les dates passées sont rejetées ; le jour de l'examen vaut un jour restant.
    reference_date vaut la date locale du jour par défaut et peut être fixée
    pour reproduire un calcul. Les entrées ne sont pas modifiées.

    Raises:
        ValueError: Structure, date ou niveau de maîtrise invalide.
        TypeError: Un examen n'est pas un dictionnaire ou sa date n'est pas du texte.
    """
    if reference_date is None:
        reference_date = date.today()
    if type(reference_date) is not date:
        raise ValueError("La date de référence doit être un objet date.")
    if not isinstance(exams, dict) or not exams:
        raise ValueError("Fournissez un dictionnaire contenant au moins un examen.")

    if evaluation_weights is not None and set(evaluation_weights) != set(exams):
        raise ValueError("Les poids doivent correspondre exactement aux UE des examens.")

    scores: dict[str, float] = {}
    for code_ue, exam in exams.items():
        if not isinstance(code_ue, str) or not code_ue.strip():
            raise ValueError("Chaque examen doit être associé à un code UE non vide.")
        if not isinstance(exam, dict):
            raise TypeError(f"Les données de {code_ue} doivent être un dictionnaire.")

        mastery = exam.get("mastery_level")
        if type(mastery) is not int or not 0 <= mastery <= 5:
            raise ValueError(f"La maîtrise de {code_ue} doit être un entier de 0 à 5.")

        exam_date_text = exam.get("exam_date")
        if not isinstance(exam_date_text, str):
            raise TypeError(f"La date d'examen de {code_ue} doit être au format YYYY-MM-DD.")
        try:
            exam_date = date.fromisoformat(exam_date_text)
        except ValueError as exc:
            raise ValueError(f"La date d'examen de {code_ue} est invalide (YYYY-MM-DD).") from exc
        if exam_date.isoformat() != exam_date_text:
            raise ValueError(f"La date d'examen de {code_ue} doit être au format YYYY-MM-DD.")

        days_remaining = (exam_date - reference_date).days
        if days_remaining < 0:
            raise ValueError(f"La date d'examen de {code_ue} est déjà passée.")
        weight = 1.0 if evaluation_weights is None else evaluation_weights[code_ue]
        if type(weight) not in (int, float) or not 0 <= weight <= 1 or not isfinite(weight):
            raise ValueError(f"Le poids d'évaluation de {code_ue} doit être fini entre 0 et 1.")
        scores[code_ue] = ((6 - mastery) / max(days_remaining, 1)) * weight
        if weight > 0 and scores[code_ue] == 0:
            raise ValueError(f"Le poids d'évaluation de {code_ue} est trop faible pour le calcul.")

    return scores

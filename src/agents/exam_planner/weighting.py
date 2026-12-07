"""Sélection d'épreuve et poids documentaires comparables entre les UE.

Les coefficients d'épreuve sont normalisés au sein de leur UE. Les ECTS et
l'estimation de charge restent hors du périmètre de cet outil.
"""

from fractions import Fraction
from math import isclose
from typing import Any, Literal, TypedDict

from .evaluations import Assessment, EvaluationRequirements


class WeightDetail(TypedDict):
    selected_assessment: Assessment | None
    candidate_labels: list[str]
    documented_factor: float | None
    applied_factor: float
    basis: str
    reason: str


class WeightResolution(TypedDict):
    status: Literal["applied", "neutral_fallback"]
    weights: dict[str, float]
    details: dict[str, WeightDetail]
    warnings: list[str]


def _documented_factor(
    selected: Assessment, entry: EvaluationRequirements
) -> tuple[float | None, str, str]:
    if entry["status"] == "conflict":
        return None, "neutral", "Versions ou pondérations contradictoires."
    if not selected["modalities"] or not any(
        source["source"] or source["chunk_id"] for source in selected["sources"]
    ):
        return None, "neutral", "Modalité ou provenance insuffisante."
    main = [a for a in entry["assessments"] if a["session"] == "main"]
    if selected["session"] == "resit":
        return None, "neutral", "Le poids du rattrapage n'est pas comparable au contrôle principal."
    coefficients = [a["coefficient"] for a in main]
    coefficient_share = None
    # Une part relative n'est calculable que si tous les coefficients sont connus.
    if main and all(c is not None for c in coefficients):
        denominator = sum((Fraction(c) for c in coefficients if c is not None), Fraction(0))
        if denominator > 0 and selected["coefficient"] is not None:
            coefficient_share = float(Fraction(selected["coefficient"]) / denominator)
            if coefficient_share == 0:
                return None, "neutral", "Rapport de coefficients trop faible pour un score fiable."

    if entry["status"] == "complete" and selected["weight_percent"] is not None:
        factor = selected["weight_percent"] / 100
        if selected["weight_percent"] > 0 and factor == 0:
            return None, "neutral", "Pourcentage trop faible pour un poids numérique fiable."
        # Vérifier l'ensemble, pas seulement la ligne de l'épreuve choisie.
        if coefficient_share is not None and any(
                a["weight_percent"] is None or a["coefficient"] is None or not isclose(
                    a["weight_percent"] / 100,
                    float(Fraction(a["coefficient"]) / denominator),
                    rel_tol=0, abs_tol=1e-6,
                ) for a in main
        ):
            return None, "neutral", "Les pourcentages et les coefficients se contredisent."
        return factor, "percent", "Pourcentage explicite dans une répartition principale complète."

    coefficient_only_warnings = {
        "Pondération absente ; aucune part n'est déduite.",
        "Répartition principale incomplète ; ne pas la renormaliser.",
    }
    if (coefficient_share is not None and all(a["weight_percent"] is None for a in main)
            and all(a["modalities"] for a in main)
            and set(entry["warnings"]) <= coefficient_only_warnings):
        return coefficient_share, "coefficient_share", "Coefficient / somme des coefficients de l'UE."
    return None, "neutral", "Répartition documentaire partielle ou ambiguë : poids non utilisé."


def resolve_evaluation_weights(
    exams: dict[str, dict[str, Any]],
    requirements: dict[str, EvaluationRequirements],
) -> WeightResolution:
    """Résout les poids depuis les données déjà validées et les évaluations extraites.

    La sélection utilise le libellé exact retourné par l'extracteur et la session
    principale par défaut. Sans libellé, une seule épreuve dans cette session
    peut être sélectionnée. S'il manque un poids fiable, le lot entier conserve
    le facteur neutre 1 : pas de mélange entre scores pondérés et non pondérés.
    """
    details: dict[str, WeightDetail] = {}
    warnings = []
    for code, exam in exams.items():
        entry = requirements.get(code)
        candidates = (
            [a for a in entry["assessments"]
             if a["session"] == exam.get("assessment_session", "main")]
            if entry is not None else []
        )
        label = exam.get("assessment_label")
        matches = [a for a in candidates if a["label"] == label] if label else candidates
        detail: WeightDetail = {
            "selected_assessment": None,
            "candidate_labels": list(dict.fromkeys(a["label"] for a in candidates)),
            "documented_factor": None, "applied_factor": 1.0, "basis": "neutral", "reason": "",
        }
        if entry is None or entry["status"] == "missing":
            detail["reason"] = "Aucune information d'évaluation récupérée."
        elif entry["status"] == "conflict":
            detail["reason"] = "Évaluations contradictoires : aucun choix automatique."
        elif len(matches) != 1:
            detail["reason"] = (
                "Épreuve sélectionnée introuvable dans les extraits."
                if not matches else "Plusieurs épreuves : précisez assessment_label."
            )
        else:
            selected = matches[0]
            factor, basis, reason = _documented_factor(selected, entry)
            detail["selected_assessment"] = selected
            detail["documented_factor"] = factor
            detail["basis"] = basis
            detail["reason"] = reason
        details[code] = detail
        if detail["documented_factor"] is None:
            warnings.append(f"{code} : {detail['reason']}")

    apply_weights = not warnings
    weights = {}
    for code, detail in details.items():
        factor = detail["documented_factor"]
        applied = factor if apply_weights and factor is not None else 1.0
        detail["applied_factor"] = applied
        weights[code] = applied
    if warnings:
        warnings.insert(0, "Pondération documentaire non appliquée au lot : "
                        "priorités fondées sur l'échéance et la maîtrise uniquement.")
    return {
        "status": "applied" if apply_weights else "neutral_fallback",
        "weights": weights, "details": details, "warnings": warnings,
    }

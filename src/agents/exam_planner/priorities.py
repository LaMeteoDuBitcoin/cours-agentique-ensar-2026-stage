"""Calcul déterministe des priorités de révision par UE.

Formule (version 1) :
    score = ECTS × poids_epreuve × (6 − maitrise)

- ECTS : nombre de crédits de l'UE (> 0).
- poids_epreuve : part de l'épreuve dans la note finale, entre 0 et 1.
- maitrise : niveau de maîtrise déclaré par l'étudiant, entier entre 1 et 5.

Le score est toujours positif ou nul. Toute entrée manquante ou invalide
lève une erreur explicite : on ne devine jamais une valeur à la place de l'étudiant.
"""

from dataclasses import dataclass
from typing import Any

MAITRISE_MIN = 1
MAITRISE_MAX = 5
POIDS_MIN = 0.0
POIDS_MAX = 1.0


class PriorityInputError(ValueError):
    """Entrée manquante ou invalide pour le calcul de priorité."""


@dataclass(frozen=True)
class UEPriority:
    """Résultat du calcul de priorité pour une UE."""

    code_ue: str
    ects: float
    poids_epreuve: float
    maitrise: int
    score: float


def _is_number(value: Any) -> bool:
    # bool est une sous-classe de int : on l'exclut explicitement.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_inputs(ects: Any, poids_epreuve: Any, maitrise: Any) -> list[str]:
    """Retourne la liste des erreurs détectées (vide si les entrées sont valides)."""
    errors: list[str] = []

    if ects is None:
        errors.append("ECTS manquant.")
    elif not _is_number(ects):
        errors.append(f"ECTS invalide ({ects!r}) : un nombre est attendu.")
    elif ects <= 0:
        errors.append(f"ECTS invalide ({ects}) : la valeur doit être strictement positive.")

    if poids_epreuve is None:
        errors.append("Poids de l'épreuve manquant.")
    elif not _is_number(poids_epreuve):
        errors.append(f"Poids de l'épreuve invalide ({poids_epreuve!r}) : un nombre est attendu.")
    elif not POIDS_MIN <= poids_epreuve <= POIDS_MAX:
        errors.append(
            f"Poids de l'épreuve hors limites ({poids_epreuve}) : "
            f"attendu entre {POIDS_MIN} et {POIDS_MAX}."
        )

    if maitrise is None:
        errors.append("Maîtrise déclarée manquante.")
    elif not _is_number(maitrise) or int(maitrise) != maitrise:
        errors.append(f"Maîtrise invalide ({maitrise!r}) : un entier est attendu.")
    elif not MAITRISE_MIN <= maitrise <= MAITRISE_MAX:
        errors.append(
            f"Maîtrise hors limites ({maitrise}) : attendu entre {MAITRISE_MIN} et {MAITRISE_MAX}."
        )

    return errors


def compute_priority_score(ects: Any, poids_epreuve: Any, maitrise: Any) -> float:
    """Calcule le score de priorité d'une UE.

    Raises:
        PriorityInputError: si une entrée est manquante ou invalide.
    """
    errors = validate_inputs(ects, poids_epreuve, maitrise)
    if errors:
        raise PriorityInputError(" ".join(errors))
    return float(ects) * float(poids_epreuve) * (MAITRISE_MAX + 1 - int(maitrise))


def compute_priorities(ues: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les priorités de plusieurs UE et les trie par score décroissant.

    Chaque UE est un dict avec les clés : "code_ue", "ects", "poids_epreuve", "maitrise".
    Les UE invalides ne bloquent pas le calcul des autres : elles sont listées dans "errors".

    Returns:
        {"priorities": [UEPriority, ...], "errors": {code_ue: [messages]}}
    """
    priorities: list[UEPriority] = []
    errors: dict[str, list[str]] = {}

    for index, ue in enumerate(ues):
        code = str(ue.get("code_ue") or f"UE#{index + 1}")
        ects = ue.get("ects")
        poids = ue.get("poids_epreuve")
        maitrise = ue.get("maitrise")

        ue_errors = validate_inputs(ects, poids, maitrise)
        if ue_errors:
            errors[code] = ue_errors
            continue

        priorities.append(
            UEPriority(
                code_ue=code,
                ects=float(ects),  # type: ignore[arg-type]
                poids_epreuve=float(poids),  # type: ignore[arg-type]
                maitrise=int(maitrise),  # type: ignore[arg-type]
                score=compute_priority_score(ects, poids, maitrise),
            )
        )

    priorities.sort(key=lambda p: p.score, reverse=True)
    return {"priorities": priorities, "errors": errors}

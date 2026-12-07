"""Tests du calcul des priorités de révision (Tâche 1)."""

import pytest

from ..priorities import (
    PriorityInputError,
    compute_priorities,
    compute_priority_score,
    validate_inputs,
)

# --- Formule ---------------------------------------------------------------


def test_formula_value():
    # 6 × 0.5 × (6 − 2) = 12
    assert compute_priority_score(6, 0.5, 2) == pytest.approx(12.0)


def test_score_is_never_negative():
    for maitrise in range(1, 6):
        assert compute_priority_score(3, 0.4, maitrise) >= 0


# --- Comportements attendus ------------------------------------------------


def test_lower_mastery_increases_priority():
    faible = compute_priority_score(5, 0.6, 1)
    moyenne = compute_priority_score(5, 0.6, 3)
    forte = compute_priority_score(5, 0.6, 5)
    assert faible > moyenne > forte


def test_higher_exam_weight_increases_priority():
    leger = compute_priority_score(5, 0.2, 3)
    lourd = compute_priority_score(5, 0.8, 3)
    assert lourd > leger


def test_zero_weight_gives_zero():
    assert compute_priority_score(5, 0.0, 1) == 0.0
    assert compute_priority_score(5, 0, 5) == 0.0


# --- Valeurs hors limites / invalides --------------------------------------


@pytest.mark.parametrize("poids", [-0.1, 1.1, 2])
def test_weight_out_of_bounds_rejected(poids):
    with pytest.raises(PriorityInputError, match="Poids"):
        compute_priority_score(5, poids, 3)


@pytest.mark.parametrize("maitrise", [0, 6, -1])
def test_mastery_out_of_bounds_rejected(maitrise):
    with pytest.raises(PriorityInputError, match="Maîtrise"):
        compute_priority_score(5, 0.5, maitrise)


def test_non_integer_mastery_rejected():
    with pytest.raises(PriorityInputError, match="Maîtrise"):
        compute_priority_score(5, 0.5, 2.5)


@pytest.mark.parametrize("ects", [0, -3])
def test_non_positive_ects_rejected(ects):
    with pytest.raises(PriorityInputError, match="ECTS"):
        compute_priority_score(ects, 0.5, 3)


@pytest.mark.parametrize("bad", ["5", True, [5]])
def test_non_numeric_values_rejected(bad):
    with pytest.raises(PriorityInputError):
        compute_priority_score(bad, 0.5, 3)


# --- Informations manquantes -----------------------------------------------


def test_missing_values_are_reported_explicitly():
    errors = validate_inputs(None, None, None)
    assert any("ECTS manquant" in e for e in errors)
    assert any("Poids de l'épreuve manquant" in e for e in errors)
    assert any("Maîtrise déclarée manquante" in e for e in errors)


def test_missing_value_raises():
    with pytest.raises(PriorityInputError, match="manquant"):
        compute_priority_score(5, None, 3)


# --- Calcul sur plusieurs UE -----------------------------------------------


def test_compute_priorities_sorted_and_errors_reported():
    result = compute_priorities(
        [
            {"code_ue": "SD_212", "ects": 4, "poids_epreuve": 0.5, "maitrise": 4},
            {"code_ue": "SD_321", "ects": 6, "poids_epreuve": 0.6, "maitrise": 1},
            {"code_ue": "SSI_107", "ects": 3, "maitrise": 2},  # poids manquant
        ]
    )
    codes = [p.code_ue for p in result["priorities"]]
    assert codes == ["SD_321", "SD_212"]
    assert "SSI_107" in result["errors"]
    assert any("manquant" in e for e in result["errors"]["SSI_107"])

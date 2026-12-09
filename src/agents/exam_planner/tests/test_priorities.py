"""Validation des scores d'urgence et de maîtrise, sans modèle ni réseau."""

from datetime import date

import pytest

from ..priorities import compute_priority_scores
from ..tools import process_exam_planning

REFERENCE_DATE = date(2026, 11, 30)


def test_closer_exam_has_higher_priority_at_equal_mastery():
    scores = compute_priority_scores({
        "UE_A": {"exam_date": "2026-12-01", "mastery_level": 2},
        "UE_B": {"exam_date": "2026-12-04", "mastery_level": 2},
    }, REFERENCE_DATE)
    assert scores == {"UE_A": 4.0, "UE_B": 1.0}


def test_lower_mastery_has_higher_priority_at_equal_deadline():
    scores = compute_priority_scores({
        "UE_A": {"exam_date": "2026-12-02", "mastery_level": 0},
        "UE_B": {"exam_date": "2026-12-02", "mastery_level": 5},
    }, REFERENCE_DATE)
    assert scores == {"UE_A": 3.0, "UE_B": 0.5}


def test_exam_today_is_finite_and_uses_one_day():
    scores = compute_priority_scores({
        "UE_A": {"exam_date": "2026-11-30", "mastery_level": 3},
    }, REFERENCE_DATE)
    assert scores == {"UE_A": 3.0}


def test_calendar_handles_leap_day():
    scores = compute_priority_scores({
        "UE_A": {"exam_date": "2028-03-01", "mastery_level": 2},
    }, date(2028, 2, 28))
    assert scores == {"UE_A": 2.0}


def test_default_reference_is_today():
    today = date.today().isoformat()
    assert compute_priority_scores({
        "UE_A": {"exam_date": today, "mastery_level": 5},
    }) == {"UE_A": 1.0}


@pytest.mark.parametrize("mastery", [-1, 6, 2.5, "3", None, True, float("nan")])
def test_invalid_mastery_is_rejected(mastery):
    with pytest.raises(ValueError, match="maîtrise de UE_A"):
        compute_priority_scores({
            "UE_A": {"exam_date": "2026-12-01", "mastery_level": mastery},
        }, REFERENCE_DATE)


@pytest.mark.parametrize("deadline", [
    "2026-11-29", "2026-02-30", "01/12/2026", "20261201", "", None, 1,
    "2026-12-01T10:00:00",
])
def test_invalid_or_past_deadline_is_rejected(deadline):
    with pytest.raises((ValueError, TypeError), match="date d'examen de UE_A"):
        compute_priority_scores({
            "UE_A": {"exam_date": deadline, "mastery_level": 2},
        }, REFERENCE_DATE)


@pytest.mark.parametrize("exams", [
    {}, [], {"": {}}, {"UE_A": None},
    {"UE_A": {"exam_date": "2026-12-01"}},
    {"UE_A": {"mastery_level": 2}},
])
def test_incomplete_exam_data_is_rejected(exams):
    with pytest.raises((ValueError, TypeError)):
        compute_priority_scores(exams, REFERENCE_DATE)


def test_invalid_reference_date_is_rejected():
    with pytest.raises(ValueError, match="date de référence"):
        compute_priority_scores({}, "2026-11-30")


def test_exams_produce_scores_then_allocate_480_minutes():
    exams = {
        "UE_A": {"exam_date": "2026-12-02", "mastery_level": 4},
        "UE_B": {"exam_date": "2026-12-01", "mastery_level": 3},
        "UE_C": {"exam_date": "2026-12-01", "mastery_level": 2},
    }
    original = {code: exam.copy() for code, exam in exams.items()}
    result = process_exam_planning(
        "Mes révisions", [], exams=exams, total_minutes=480, reference_date=REFERENCE_DATE
    )
    assert result["status"] == "success"
    assert result["priority_scores"] == {"UE_A": 1.0, "UE_B": 3.0, "UE_C": 4.0}
    assert result["allocated_minutes"] == {"UE_A": 60, "UE_B": 180, "UE_C": 240}
    assert sum(result["allocated_minutes"].values()) == 480
    assert result["reference_date"] == "2026-11-30"
    assert exams == original


def test_all_mastered_exams_still_receive_revision_time():
    result = process_exam_planning(
        "Mes révisions", [], total_minutes=5, reference_date=REFERENCE_DATE,
        exams={
            "UE_A": {"exam_date": "2026-12-01", "mastery_level": 5},
            "UE_B": {"exam_date": "2026-12-01", "mastery_level": 5},
        },
    )
    assert result["status"] == "success"
    assert result["allocated_minutes"] == {"UE_A": 3, "UE_B": 2}


@pytest.mark.parametrize("extra", [
    {"exams": {}},
    {"exams": {"UE_A": {"exam_date": "2026-11-29", "mastery_level": 1}}},
    {"exams": {"UE_A": {"exam_date": "2026-12-01", "mastery_level": 1}},
     "priority_scores": {"UE_A": 1}},
    {"exams": {"UE_A": {"exam_date": "2026-12-01", "mastery_level": 1}},
     "reference_date": "30/11/2026"},
])
def test_invalid_inputs_return_no_partial_allocation(extra):
    inputs = {"reference_date": REFERENCE_DATE, **extra}
    result = process_exam_planning("Mes révisions", [], total_minutes=480, **inputs)
    assert result["status"] == "invalid_input"
    assert "allocated_minutes" not in result

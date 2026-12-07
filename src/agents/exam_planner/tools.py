"""Outils Python déterministes pour l'agent exam_planner.

RÈGLE D'OR DE L'INGÉNIERIE SLM :
Tout calcul arithmétique, manipulation d'ensembles, algorithme de graphe,
validation de format JSON ou parsing par regex DOIT être exécuté en pur Python ici.
Ne laissez jamais le SLM faire des additions ou des détections de cycles.
"""

import re
from pathlib import Path
from typing import Any

from src.core.ingestion import SYLLABUS_DATA_DIRECTORY, extract_syllabus_metadata

from .allocation import allocate_revision_time
from .priorities import compute_priorities

# Code UE : 2-3 lettres majuscules, "_", 3 chiffres (ex : SD_212, SSI_107, TC_101)
UE_CODE_PATTERN = re.compile(r"\b([A-Z]{2,3}_\d{3})\b")

# Maîtrise déclarée dans le segment qui suit un code UE :
#   "SD_212 maîtrise 2", "SD_212 niveau : 2", "SD_212 : 2/5", "SD_212 (2)", "SD_212=2"
MASTERY_PATTERNS = [
    re.compile(r"(?:maîtrise|maitrise|niveau)\D{0,5}?(\d+(?:[.,]\d+)?)", re.IGNORECASE),
    re.compile(r"(\d+(?:[.,]\d+)?)\s*/\s*5\b"),
    re.compile(r"^\s*[:=(]\s*(\d+(?:[.,]\d+)?)"),
]

# Poids explicite donné par l'étudiant : "poids 0.4", "poids : 40%"
WEIGHT_PATTERN = re.compile(r"poids\D{0,5}?(\d+(?:[.,]\d+)?)\s*(%?)", re.IGNORECASE)

# Une ligne d'évaluation du syllabus : "- Épreuve terminale écrite (2h00) : 50%"
EVAL_LINE_PATTERN = re.compile(r"^\s*-\s*(.+?)\s*:\s*(\d+(?:[.,]\d+)?)\s*%\s*$", re.MULTILINE)

# Budget de révision donné par l'étudiant : "10h", "2h30", "1,5 heure", "90 min"
BUDGET_HOURS_PATTERN = re.compile(
    r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(?:h|heures?)(?:\s*(\d{1,2})(?:\s*(?:min|minutes|mn))?)?(?![^\W\d])",
    re.IGNORECASE,
)
BUDGET_MINUTES_PATTERN = re.compile(r"(?<![\w.,])(\d+)\s*(?:min|minutes|mn)\b", re.IGNORECASE)

# Mots-clés désignant une épreuve d'examen (par opposition à un projet ou un rapport)
EXAM_KEYWORDS = ("examen", "épreuve", "epreuve", "contrôle", "controle", "partiel")


def _to_number(raw: str) -> float:
    return float(raw.replace(",", "."))


def parse_student_request(query: str) -> dict[str, dict[str, float | None]]:
    """Extrait de la question les codes UE et, pour chacun, la maîtrise et le poids déclarés.

    Chaque code UE délimite un segment de texte (jusqu'au code suivant) dans lequel
    on cherche la maîtrise et un éventuel poids d'épreuve explicite.
    """
    matches = list(UE_CODE_PATTERN.finditer(query))
    result: dict[str, dict[str, float | None]] = {}

    for i, match in enumerate(matches):
        code = match.group(1)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(query)
        segment = query[match.end() : end]

        maitrise: float | None = None
        for pattern in MASTERY_PATTERNS:
            found = pattern.search(segment)
            if found:
                maitrise = _to_number(found.group(1))
                break

        poids: float | None = None
        weight_match = WEIGHT_PATTERN.search(segment)
        if weight_match:
            poids = _to_number(weight_match.group(1))
            if weight_match.group(2) == "%" or poids > 1:
                poids = poids / 100

        result[code] = {"maitrise": maitrise, "poids_epreuve": poids}

    return result


def parse_budget_minutes(query: str) -> int | None:
    """Extrait le temps de révision disponible, converti en minutes entières.

    Formats reconnus : "10h", "2h30", "1,5 heure", "3 heures", "90 min".
    Retourne None si aucun budget n'est indiqué : on ne devine jamais ce temps.
    """
    hours_match = BUDGET_HOURS_PATTERN.search(query)
    if hours_match:
        minutes = _to_number(hours_match.group(1)) * 60
        if hours_match.group(2):
            minutes += int(hours_match.group(2))
        return round(minutes)

    minutes_match = BUDGET_MINUTES_PATTERN.search(query)
    if minutes_match:
        return int(minutes_match.group(1))
    return None


def format_duration(minutes: int) -> str:
    """Affiche une durée en minutes sous la forme « 4h30 » ou « 45 min »."""
    hours, rest = divmod(minutes, 60)
    if hours == 0:
        return f"{rest} min"
    return f"{hours}h{rest:02d}" if rest else f"{hours}h"


def find_syllabus_file(code_ue: str, directory: str = SYLLABUS_DATA_DIRECTORY) -> Path | None:
    """Retourne le fichier syllabus correspondant au code UE (ex : SD_212_*.md)."""
    path = Path(directory)
    if not path.exists():
        return None
    candidates = sorted(path.glob(f"{code_ue}_*.md"))
    return candidates[0] if candidates else None


def extract_evaluations(content: str) -> list[dict[str, Any]]:
    """Extrait les épreuves (libellé + poids entre 0 et 1) de la section « Modalités »."""
    section_match = re.search(r"##[^\n]*Modalités[^\n]*\n(.*?)(?=\n##\s|\Z)", content, re.DOTALL)
    if not section_match:
        return []
    return [
        {"libelle": label.strip(), "poids": _to_number(pct) / 100}
        for label, pct in EVAL_LINE_PATTERN.findall(section_match.group(1))
    ]


def select_exam_weight(evaluations: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choisit l'épreuve d'examen : celle de plus fort poids parmi les libellés d'examen."""
    exams = [e for e in evaluations if any(k in e["libelle"].lower() for k in EXAM_KEYWORDS)]
    if not exams:
        return None
    return max(exams, key=lambda e: e["poids"])


def load_ue_info(code_ue: str, directory: str = SYLLABUS_DATA_DIRECTORY) -> dict[str, Any] | None:
    """Lit le syllabus d'une UE : intitulé, ECTS et épreuves. None si introuvable."""
    file_path = find_syllabus_file(code_ue, directory)
    if file_path is None:
        return None
    content = file_path.read_text(encoding="utf-8")
    meta = extract_syllabus_metadata(content, file_path.name)
    title_match = re.search(r"^#\s*(?:Syllabus\s*:\s*)?(.+)$", content, re.MULTILINE)
    return {
        "code_ue": code_ue,
        "intitule": title_match.group(1).strip() if title_match else code_ue,
        "ects": meta["ects"] or None,  # 0 = non trouvé dans le syllabus
        "evaluations": extract_evaluations(content),
    }


def process_exam_planning(
    query: str,
    retrieved_docs: list[Any],
    syllabus_dir: str = SYLLABUS_DATA_DIRECTORY,
) -> dict[str, Any]:
    """Calcule les priorités de révision des UE citées dans la question.

    - Codes UE et maîtrise (1 à 5) : lus dans la question de l'étudiant.
    - ECTS : lus dans le syllabus de l'UE.
    - Poids de l'épreuve : donné par l'étudiant (« poids 40% ») sinon épreuve d'examen
      de plus fort poids dans le syllabus.
    - Temps disponible (« 10h », « 600 min ») : réparti entre les UE au prorata des
      scores de priorité (module allocation).
    Toute information manquante ou invalide est signalée explicitement, jamais devinée.

    Args:
        query: Texte de la question de l'étudiant
        retrieved_docs: Chunks documentaires extraits par ChromaDB
        syllabus_dir: Dossier des syllabus (surchargeable pour les tests)

    Returns:
        Dictionnaire contenant les données chiffrées ou vérifiées.
    """
    requested = parse_student_request(query)

    # Aucun code dans la question : on reprend les UE trouvées par le RAG (maîtrise inconnue)
    if not requested:
        for doc in retrieved_docs:
            meta = getattr(doc, "metadata", None)
            code = meta.get("code_ue") if isinstance(meta, dict) else None
            if isinstance(code, str) and UE_CODE_PATTERN.fullmatch(code):
                requested.setdefault(code, {"maitrise": None, "poids_epreuve": None})

    ues: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    errors: dict[str, list[str]] = {}

    for code, declared in requested.items():
        info = load_ue_info(code, syllabus_dir)
        if info is None:
            errors[code] = [f"UE introuvable dans les syllabus ({code})."]
            continue

        poids = declared["poids_epreuve"]
        if poids is not None:
            sources[code] = "poids indiqué par l'étudiant"
        else:
            exam = select_exam_weight(info["evaluations"])
            if exam is not None:
                poids = exam["poids"]
                sources[code] = f"syllabus : {exam['libelle']}"
            else:
                listed = ", ".join(
                    f"{e['libelle']} ({e['poids']:.0%})" for e in info["evaluations"]
                )
                errors.setdefault(code, []).append(
                    "Aucune épreuve d'examen identifiée dans le syllabus"
                    + (f" (évaluations : {listed})" if listed else "")
                    + ". Précisez le poids, ex. « poids 40% »."
                )

        maitrise = declared["maitrise"]
        if maitrise is None:
            errors.setdefault(code, []).append(
                "Maîtrise déclarée manquante : indiquez un niveau de 1 à 5, ex. « maîtrise 2 »."
            )

        if code in errors:
            continue

        # Les entiers parsés depuis le texte arrivent en float : on les repasse en int
        if maitrise is not None and float(maitrise).is_integer():
            maitrise = int(maitrise)

        ues.append(
            {"code_ue": code, "ects": info["ects"], "poids_epreuve": poids, "maitrise": maitrise}
        )

    computed = compute_priorities(ues)
    for code, msgs in computed["errors"].items():
        errors.setdefault(code, []).extend(msgs)

    priorities = [
        {
            "rang": rank,
            "code_ue": p.code_ue,
            "ects": p.ects,
            "poids_epreuve": p.poids_epreuve,
            "source_poids": sources.get(p.code_ue, ""),
            "maitrise": p.maitrise,
            "score": round(p.score, 2),
        }
        for rank, p in enumerate(computed["priorities"], start=1)
    ]

    # Répartition du temps de révision au prorata des scores (scores non arrondis)
    budget_minutes = parse_budget_minutes(query)
    allocation: list[dict[str, Any]] = []
    allocation_note = ""
    if priorities and budget_minutes is not None:
        try:
            minutes_by_ue = allocate_revision_time(
                {p.code_ue: p.score for p in computed["priorities"]}, budget_minutes
            )
        except ValueError as exc:
            allocation_note = f"Répartition du temps impossible : {exc}"
        else:
            allocation = [
                {
                    "code_ue": code,
                    "minutes": minutes,
                    "duree": format_duration(minutes),
                }
                for code, minutes in minutes_by_ue.items()
            ]
    elif priorities:
        allocation_note = (
            "Temps de révision non indiqué : précisez-le pour obtenir la répartition, "
            "ex. « 10h » ou « 600 min »."
        )

    if not requested:
        summary = (
            "Aucune UE identifiée. Indiquez les codes UE, votre maîtrise (1 à 5) "
            "et votre temps disponible, ex. « SD_212 maîtrise 2, SSI_107 maîtrise 4, 10h »."
        )
    else:
        lines = [
            f"{p['rang']}. {p['code_ue']} — score {p['score']} "
            f"(ECTS {p['ects']:g} × poids {p['poids_epreuve']:.2f} × (6 − maîtrise {p['maitrise']}))"
            for p in priorities
        ]
        lines += [f"⚠ {code} : {' '.join(msgs)}" for code, msgs in errors.items()]
        summary = "Priorités de révision (score décroissant) :\n" + "\n".join(lines)
        if allocation:
            summary += (
                f"\n\nRépartition de {format_duration(budget_minutes or 0)} de révision :\n"
                + "\n".join(f"- {a['code_ue']} : {a['duree']}" for a in allocation)
            )
        if allocation_note:
            summary += f"\n\n{allocation_note}"

    return {
        "status": "success",
        "complete": bool(priorities) and not errors,
        "documents_analyzed": len(retrieved_docs),
        "priorities": priorities,
        "errors": errors,
        "budget_minutes": budget_minutes,
        "allocation": allocation,
        "summary": summary,
    }


def format_exam_planning_response(tool_results: dict[str, Any]) -> str:
    """Génère une réponse formatée de secours si le SLM n'est pas disponible."""
    summary = tool_results.get("summary", "")
    analyzed = tool_results.get("documents_analyzed", 0)
    return f"{summary}\n\n({analyzed} document(s) analysé(s))."

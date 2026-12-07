"""Lecture déterministe des modalités d'évaluation dans les extraits fournis.

Ce module n'effectue aucune recherche RAG et ne déduit ni dates, ni charge,
ni épreuve à préparer. Les pondérations sont conservées sans modifier les scores.
"""

import re
import unicodedata
from math import isclose
from typing import Any, Literal, TypedDict


class EvaluationSource(TypedDict):
    source: str | None
    chunk_id: str | None
    section_title: str | None
    excerpt: str


class Assessment(TypedDict):
    label: str
    modalities: list[str]
    session: Literal["main", "resit"]
    weight_percent: float | None
    coefficient: float | None
    sources: list[EvaluationSource]


class EvaluationRequirements(TypedDict):
    status: Literal["complete", "partial", "missing", "conflict"]
    assessments: list[Assessment]
    warnings: list[str]


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    unaccented = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", unaccented).strip()


def _is_evaluation_title(title: str) -> bool:
    return bool(re.fullmatch(r"(?:\d+ )?(?:modalites d )?evaluations?", _normalize(title)))


def _evaluation_lines(content: str, section_title: str) -> list[str]:
    active = _is_evaluation_title(section_title)
    lines = []
    for line in content.splitlines():
        if re.match(r"^\s*#{1,6}\s", line):
            active = _is_evaluation_title(line.lstrip(" #"))
        elif active and line.strip():
            lines.append(line.strip())
    return lines


_PERCENT = re.compile(r"(?<![a-zA-Z\d.,])([+-]?\d+(?:[.,]\d+)?)\s*%")
_COEFFICIENT = re.compile(
    r"\bcoeff(?:icient)?\.?\s*[:=]?\s*([+-]?\d+(?:[.,]\d+)?)\b", re.IGNORECASE
)
_MODALITIES = {
    "written": r"\b(?:ecrit|ecrite|ecrits|ecrites)\b",
    "oral": r"\b(?:oral|orale|oraux|orales|soutenance|soutenances)\b",
    "project": r"\b(?:projet|projets|mini projet)\b",
    "practical": r"\b(?:tp|travaux pratiques|epreuve pratique|examen pratique)\b",
    "continuous": r"\bcontrole continu\b",
    "case_study": r"\betude de cas\b",
    "report": r"\b(?:rapport|redaction d un dossier)\b",
    "simulation": r"\b(?:simulation|exercice immersif)\b",
    "challenge": r"\b(?:hackathon|challenge|defi|ctf)\b",
}


def _parse_assessment(line: str, source: EvaluationSource) -> tuple[Assessment, list[str]]:
    plain = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", line).replace("**", "")
    normalized = _normalize(plain)
    session: Literal["main", "resit"] = "resit" if "rattrapage" in normalized else "main"
    warnings: list[str] = []
    percentages = _PERCENT.findall(plain)
    weight = None
    if len(percentages) == 1:
        value = float(percentages[0].replace(",", "."))
        if 0 <= value <= 100:
            weight = value
        else:
            warnings.append("Pondération hors de l'intervalle 0 à 100 %.")
    elif len(percentages) > 1:
        warnings.append("Plusieurs pourcentages sur une même ligne : pondération ambiguë.")
    elif session == "main":
        warnings.append("Pondération absente ; aucune part n'est déduite.")

    coefficients = _COEFFICIENT.findall(plain)
    coefficient = None
    if len(coefficients) == 1:
        value = float(coefficients[0].replace(",", "."))
        if value > 0 and value != float("inf"):
            coefficient = value
        else:
            warnings.append("Coefficient invalide : un nombre fini strictement positif est requis.")
    elif len(coefficients) > 1:
        warnings.append("Plusieurs coefficients sur une même ligne : coefficient ambigu.")
    elif re.search(r"\bcoeff(?:icient)?\b", normalized):
        warnings.append("Coefficient mentionné mais illisible.")

    # La détection se limite aux mots explicitement présents : un « examen »
    # sans indication écrite/orale ne devient pas automatiquement un écrit.
    modalities = [kind for kind, pattern in _MODALITIES.items() if re.search(pattern, normalized)]
    negated = [
        kind for kind in modalities if re.search(
            r"\b(?:sans|pas de|pas d|aucun|aucune|non)\s+(?:une?\s+)?"
            + _MODALITIES[kind], normalized
        )
    ]
    if negated:
        modalities = [kind for kind in modalities if kind not in negated]
        warnings.append("Modalité niée dans le libellé : exclue, précision recommandée.")
    if not modalities:
        warnings.append("Modalité non reconnue ; conserver le libellé et demander une précision.")
    # Le libellé exclut les poids finaux pour repérer les versions contradictoires.
    label = re.split(r"\s*:\s*(?=[+-]?\d+(?:[.,]\d+)?\s*%)", plain, maxsplit=1)[0]
    label = _PERCENT.sub("", label)
    label = _COEFFICIENT.sub("", label).strip(" :;,.()-")
    return {
        "label": label or plain,
        "modalities": modalities,
        "session": session,
        "weight_percent": weight,
        "coefficient": coefficient,
        "sources": [source],
    }, warnings


def extract_exam_requirements(
    retrieved_docs: list[Any], target_ues: list[str]
) -> dict[str, EvaluationRequirements]:
    """Extrait les évaluations, poids explicites et preuves pour les seules UE visées.

    Accepte les Documents du RAG (page_content et metadata). Les sections sont
    identifiées par leur titre dans le texte ou par metadata.section_title.
    Les autres sections et les documents sans code UE correspondant sont ignorés.
    « complete » décrit uniquement les éléments récupérés, pas une certification
    de la version officielle ni de l'exhaustivité du corpus.
    """
    result: dict[str, EvaluationRequirements] = {
        code: {"status": "missing", "assessments": [], "warnings": []}
        for code in dict.fromkeys(target_ues)
    }
    for doc in retrieved_docs:
        metadata = getattr(doc, "metadata", None)
        content = getattr(doc, "page_content", None)
        if not isinstance(metadata, dict) or not isinstance(content, str):
            continue
        code = metadata.get("code_ue")
        if not isinstance(code, str) or code not in result:
            continue
        section_title = metadata.get("section_title", "")
        if not isinstance(section_title, str):
            section_title = ""
        entry = result[code]
        for line in _evaluation_lines(content, section_title):
            if re.match(r"^(?:total|somme)(?: \d|$)", _normalize(line)):
                continue  # Un récapitulatif n'est pas une épreuve supplémentaire.
            source: EvaluationSource = {
                "source": metadata.get("source") if isinstance(metadata.get("source"), str) else None,
                "chunk_id": (
                    metadata.get("chunk_id") if isinstance(metadata.get("chunk_id"), str) else None
                ),
                "section_title": section_title or None,
                "excerpt": line,
            }
            assessment, warnings = _parse_assessment(line, source)
            if not source["source"] and not source["chunk_id"]:
                warnings.append("Référence de fichier/chunk absente ; seul l'extrait est disponible.")
            entry["warnings"].extend(warnings)
            identical = next((
                a for a in entry["assessments"]
                if _normalize(a["label"]) == _normalize(assessment["label"])
                and a["session"] == assessment["session"]
                and a["weight_percent"] == assessment["weight_percent"]
                and a["coefficient"] == assessment["coefficient"]
                and a["modalities"] == assessment["modalities"]
            ), None)
            if identical is not None:
                if source not in identical["sources"]:
                    identical["sources"].append(source)
            else:
                entry["assessments"].append(assessment)

    for entry in result.values():
        assessments = entry["assessments"]
        if not assessments:
            entry["warnings"].append("Aucune modalité d'évaluation trouvée dans les extraits fournis.")
            continue
        conflicting = False
        seen: dict[tuple[str, str], Assessment] = {}
        for assessment in assessments:
            key = (_normalize(assessment["label"]), assessment["session"])
            if key in seen:
                conflicting = True
                entry["warnings"].append("Descriptions identiques avec des poids contradictoires.")
            seen[key] = assessment
        main = [a for a in assessments if a["session"] == "main"]
        weights = [a["weight_percent"] for a in main]
        total = sum(weight for weight in weights if weight is not None)
        if total > 100 and not isclose(total, 100, abs_tol=1e-6):
            conflicting = True
            entry["warnings"].append("Les pondérations principales récupérées dépassent 100 %.")
        elif not main or any(w is None for w in weights) or not isclose(total, 100, abs_tol=1e-6):
            entry["warnings"].append("Répartition principale incomplète ; ne pas la renormaliser.")
        entry["warnings"] = list(dict.fromkeys(entry["warnings"]))
        entry["status"] = "conflict" if conflicting else "partial" if entry["warnings"] else "complete"
    return result

"""Lecture explicite de syllabus locaux, adaptée des helpers du binôme.

Aucune lecture locale implicite dans le moteur ni nouvelle estimation d'ECTS.
"""

import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.core.ingestion import SYLLABUS_DATA_DIRECTORY, extract_syllabus_metadata

from .evaluations import extract_exam_requirements


def find_syllabus_file(code_ue: str, directory: str = SYLLABUS_DATA_DIRECTORY) -> Path | None:
    """Retourne le fichier syllabus correspondant au code UE (ex : SD_212_*.md)."""
    if not re.fullmatch(r"[A-Z]{2,3}_\d{3}", code_ue):
        return None
    path = Path(directory)
    if not path.exists():
        return None
    candidates = sorted(path.glob(f"{code_ue}_*.md"))
    if len(candidates) > 1:
        raise ValueError(f"Plusieurs syllabus correspondent à {code_ue} : sélection requise.")
    return candidates[0] if candidates else None


def extract_evaluations(content: str, source: str | None = None) -> list[dict[str, Any]]:
    """Adaptateur du format du binôme vers l'extracteur canonique et ses sources."""
    doc = Document(page_content=content, metadata={"code_ue": "UE", **({"source": source} if source else {})})
    entry = extract_exam_requirements([doc], ["UE"])["UE"]
    return [{
        "libelle": assessment["label"],
        "poids": (assessment["weight_percent"] / 100
                  if assessment["weight_percent"] is not None else None),
        "session": assessment["session"], "sources": assessment["sources"],
    } for assessment in entry["assessments"]]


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
        "evaluations": extract_evaluations(content, file_path.name),
    }

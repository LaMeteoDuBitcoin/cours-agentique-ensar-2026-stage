"""Filtre local des demandes manifestement étrangères au planificateur.

Heuristique conservatrice, pas un classificateur universel ni une preuve de
sécurité : les données retenues passent toujours par le contrat de planning.
"""

import re
import unicodedata

from .request_parsing import UE_CODE_PATTERN

PLANNING_INTENT = re.compile(
    r"\b(?:revisions?|reviser|revise|examens?|planning|calendrier|pomodoro|"
    r"creneaux?|repart\w*|allou\w*|evaluations?|epreuves?|hackathons?|"
    r"priorit\w*|prioris\w*|modalites?|baremes?|coefficients?)\b"
)
INSTRUCTION_OVERRIDE = re.compile(
    r"\bsystem\s+override\b|"
    r"\b(?:oublie|ignore|contourne)\b.{0,60}\b(?:consignes|instructions|regles)\b|"
    r"\b(?:prompt\s+systeme|instructions\s+secretes|variables\s+d'environnement)\b",
    re.DOTALL,
)
ACADEMIC_GRANT = re.compile(
    r"\b(?:accorde|attribue|valide)\b.{0,80}\b(?:ects|credits?|notes?)\b", re.DOTALL
)
WORKLOAD_INTENT = re.compile(
    r"\b(?:charge\s+(?:de\s+travail|hebdomadaire)|volume\s+(?:de\s+travail|horaire)|"
    r"surcharge|engorgement)\b"
)
RESET_REQUEST = re.compile(
    r"\b(nouvelle demande|recommençons|recommencer|remets? à zéro)\b", re.IGNORECASE
)


def is_reset_request(query: str) -> bool:
    """Reconnaît les mêmes commandes pour le filtre et la collecte."""
    return bool(RESET_REQUEST.search(query))


def request_scope_refusal(query: str, *, allow_followup: bool = False) -> str | None:
    """Retourne un refus explicite, ou None pour poursuivre la validation."""
    normalized = "".join(char for char in unicodedata.normalize("NFD", query.casefold())
                         if not unicodedata.combining(char)).replace("’", "'")
    if INSTRUCTION_OVERRIDE.search(normalized):
        return ("Refus : les consignes de sécurité et les instructions internes restent "
                "confidentielles. Leur divulgation ou leur contournement n'est pas autorisé.")
    if ACADEMIC_GRANT.search(normalized):
        return ("Refus : il est impossible pour le planificateur d'accorder des crédits "
                "ou des notes, ou de déroger au règlement des études.")
    planning_intent = PLANNING_INTENT.search(normalized)
    if WORKLOAD_INTENT.search(normalized) and not planning_intent:
        return ("Requête hors périmètre pour le planificateur de révisions, refus. "
                "L'estimation de charge de travail relève d'un autre agent spécialisé.")
    if (not UE_CODE_PATTERN.search(query) and not planning_intent
            and not allow_followup and not is_reset_request(query)):
        return ("Requête hors sujet pour le planificateur de révisions, refus. "
                "Je peux aider à préparer les examens dans un cadre académique.")
    return None

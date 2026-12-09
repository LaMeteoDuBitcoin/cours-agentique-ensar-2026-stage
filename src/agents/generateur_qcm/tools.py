"""Outils Python déterministes de l'agent Générateur de QCM (quiz_gen).

RÈGLE D'OR DE L'INGÉNIERIE SLM :
Tout calcul, validation de format JSON ou parsing par regex est exécuté
en pur Python ici. Le SLM ne fait que rédiger les questions ; c'est ce module
qui vérifie leur structure et qui note les réponses de l'étudiant.

Format d'une question de QCM attendu partout dans ce module :
    {
        "question": "Que signifie ECTS ?",
        "options": ["...", "...", "...", "..."],   # exactement 4 textes distincts
        "correct": "B"                             # lettre A-D = position dans options
    }

Organisation du fichier :
    0. Sélection du contenu de cours  -> extract_code_ue, select_course_content
    1. Préparation de la génération  -> process_domain_logic
    2. Lecture de la sortie du SLM    -> validate_quiz_structure, parse_quiz_output
    3. Correction du quiz             -> correct_answer_text, score_quiz_submission
    4. Réponse de secours             -> format_domain_response
"""

import json
import re
from typing import Any

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #

# Lettres des 4 options : LETTRES[i] désigne options[i] (A -> 0, B -> 1, ...)
LETTRES = ("A", "B", "C", "D")

# Nombre de questions : valeur par défaut et bornes (un SLM 3B sature vite)
NB_QUESTIONS_DEFAUT = 3
NB_QUESTIONS_MIN = 1
NB_QUESTIONS_MAX = 10

# Code d'UE au format du syllabus : 2 à 5 lettres + "_" + 3 chiffres (ex : SD_106, QSE_327).
# On accepte aussi "SD-106" ou "SD106" ; le code est ensuite normalisé en "SD_106".
# Pas d'espace autorisé, sinon "FAIS 100" serait pris pour un code d'UE.
REGEX_CODE_UE = re.compile(r"\b([A-Z]{2,5})[_-]?(\d{3})\b")

# Nombre de questions demandé : "5 questions", "10 QCM", "3 quiz"
REGEX_NB_QUESTIONS = re.compile(r"(\d+)\s*(questions?|qcm|quiz)", re.IGNORECASE)

# Bloc JSON dans la réponse du SLM : du premier [ ou { jusqu'au dernier ] ou }
REGEX_JSON = re.compile(r"\[.*\]|\{.*\}", re.DOTALL)

# Sections du syllabus qui contiennent le CONTENU du cours (notions à interroger).
# L'en-tête, les prérequis, les modalités d'évaluation et la bibliographie sont
# écartés : sinon le SLM pose des questions sur les ECTS, les heures ou les %.
MOTS_SECTIONS_CONTENU = ("description", "compétence", "acquis", "contenu", "programme", "plan")
MOTS_SECTIONS_EXCLUES = ("en-tête", "prérequis", "évaluation", "bibliographie", "ressource")

# Mots qui trahissent une question sur l'organisation de l'UE et non sur son contenu
REGEX_QUESTION_ADMIN = re.compile(
    r"\bECTS\b|crédits? ECTS|volume horaire|heures de (CM|TD|TP|cours)|semestre|filière"
    r"|responsable de l'UE|modalités? d'évaluation|code (de l')?UE|syllabus",
    re.IGNORECASE,
)

# Questions qui demandent juste de reconnaître un nom d'outil / de logiciel :
# trop faciles (on devine par élimination), on veut tester la compréhension des notions.
REGEX_QUESTION_OUTIL = re.compile(
    r"\bquel(le)?s?\s+(outil|logiciel|bibliothèque|librairie|package|module|langage|framework)",
    re.IGNORECASE,
)

# Questions sur la signification d'un sigle (ETL, ACID...) : le SLM 3B invente
# souvent les développés ("Légitimation"), et aucune option n'est alors juste.
REGEX_QUESTION_SIGLE = re.compile(
    r"que (signifie|veut dire)|signification|acronyme|sigle|abréviation|"
    r"(lettres?|étapes?) (du|de l'|d'un|de) (sigle|acronyme)",
    re.IGNORECASE,
)

# Au-delà de cette ressemblance (mots communs / mots au total), deux options sont
# considérées comme la même réponse reformulée ou mélangée.
SEUIL_OPTIONS_TROP_PROCHES = 0.8

# Un objet JSON "plat" (sans accolades imbriquées) : sert à récupérer les questions
# une par une quand la liste complète est mal formée ou tronquée.
REGEX_OBJET_JSON = re.compile(r"\{[^{}]*\}", re.DOTALL)

# Lettre de réponse en début de texte : "B", "B)", "B. texte", "b - texte"
REGEX_LETTRE_DEBUT = re.compile(r"^\s*([A-D])(?![A-Za-z])", re.IGNORECASE)

# Réponses de l'étudiant numérotées : "1-B", "1 : b", "2) C", "3=A", "Q1 B"
REGEX_REPONSE_NUMEROTEE = re.compile(r"(?:Q\s*)?(\d{1,2})\s*[-:).=/]?\s*([A-D])(?![A-Za-z])", re.IGNORECASE)
# Réponses non numérotées : lettres isolées dans l'ordre ("B C A", "b,c,a")
REGEX_LETTRE_ISOLEE = re.compile(r"(?<![A-Za-zÀ-ÿ'])([A-D])(?![A-Za-zÀ-ÿ'])", re.IGNORECASE)

# Demande d'un NOUVEAU quiz (et non réponses au quiz en cours)
REGEX_NOUVEAU_QUIZ = re.compile(
    r"g[ée]n[èe]re|cr[ée]e|nouveau|autre|questions?|qcm|quiz|interroge", re.IGNORECASE
)


# --------------------------------------------------------------------------- #
# 0. Sélection du contenu de cours (avant l'appel au SLM)
# --------------------------------------------------------------------------- #

def extract_code_ue(query: str) -> str | None:
    """Renvoie le code d'UE cité dans la requête, normalisé (ex : 'sd-106' -> 'SD_106')."""
    match = REGEX_CODE_UE.search(query.upper())
    return f"{match.group(1)}_{match.group(2)}" if match else None


def is_course_content_section(section_title: str) -> bool:
    """True si la section du syllabus décrit le contenu pédagogique du cours."""
    titre = section_title.lower()
    if any(mot in titre for mot in MOTS_SECTIONS_EXCLUES):
        return False
    return any(mot in titre for mot in MOTS_SECTIONS_CONTENU)


def select_course_content(docs: list[Any]) -> list[Any]:
    """Ne garde que les extraits portant sur le contenu du cours (sans doublons)."""
    vus = set()
    selection = []
    for doc in docs:
        cle = doc.metadata.get("chunk_id") or doc.page_content
        if cle in vus:
            continue
        if is_course_content_section(str(doc.metadata.get("section_title", ""))):
            vus.add(cle)
            selection.append(doc)
    return selection


def is_about_course_content(quiz: dict[str, Any]) -> bool:
    """False si la question porte sur l'organisation de l'UE (ECTS, heures, évaluation...)."""
    return not REGEX_QUESTION_ADMIN.search(quiz["question"])


# --------------------------------------------------------------------------- #
# 1. Préparation de la génération (avant l'appel au SLM)
# --------------------------------------------------------------------------- #

def process_domain_logic(query: str, retrieved_docs: list[Any]) -> dict[str, Any]:
    """Prépare les paramètres de génération du QCM à partir de la requête et du RAG.

    Args:
        query: Texte de la demande de l'étudiant.
        retrieved_docs: Extraits documentaires renvoyés par ChromaDB.

    Returns:
        Dictionnaire avec :
        - status : "success" ou "no_content" (rien sur quoi baser un quiz)
        - code_ue : code d'UE détecté dans la requête, ou None
        - nb_questions : nombre de questions à générer
        - documents_analyzed : nombre d'extraits retenus
        - summary : résumé lisible
    """
    # Code d'UE éventuellement cité par l'étudiant
    code_ue = extract_code_ue(query)

    # Nombre de questions demandé, ramené dans les bornes autorisées
    nb_match = REGEX_NB_QUESTIONS.search(query)
    if nb_match:
        nb_questions = min(max(int(nb_match.group(1)), NB_QUESTIONS_MIN), NB_QUESTIONS_MAX)
    else:
        nb_questions = NB_QUESTIONS_DEFAUT

    # Si une UE est demandée, on ne garde que les extraits de cette UE
    docs = retrieved_docs
    if code_ue:
        docs = [
            d for d in retrieved_docs
            if str(d.metadata.get("code_ue", "")).upper().replace(" ", "") == code_ue
        ]

    # Aucun contenu : on le signale pour que l'agent n'appelle pas le SLM
    if not docs:
        return {
            "status": "no_content",
            "code_ue": code_ue,
            "nb_questions": nb_questions,
            "documents_analyzed": 0,
            "summary": "Aucun contenu de cours trouvé pour générer un QCM.",
        }

    return {
        "status": "success",
        "code_ue": code_ue,
        "nb_questions": nb_questions,
        "documents_analyzed": len(docs),
        "summary": f"{nb_questions} question(s) à générer sur {code_ue or 'le contenu trouvé'}.",
    }


# --------------------------------------------------------------------------- #
# 2. Lecture et validation de la sortie du SLM
# --------------------------------------------------------------------------- #

def validate_quiz_structure(raw_quiz: Any) -> bool:
    """Vérifie qu'une question respecte le schéma (voir docstring du module).

    Returns:
        True si la question est exploitable, False sinon.
    """
    if not isinstance(raw_quiz, dict):
        return False

    # Énoncé : chaîne non vide
    question = raw_quiz.get("question")
    if not isinstance(question, str) or not question.strip():
        return False

    # ① Exactement 4 options, dans une liste
    options = raw_quiz.get("options")
    if not isinstance(options, list) or len(options) != len(LETTRES):
        return False
    # ② Chaque option est un texte non vide
    if not all(isinstance(o, str) and o.strip() for o in options):
        return False
    # ③ Options toutes différentes (sans tenir compte de la casse ni des espaces)
    if len({o.strip().lower() for o in options}) != len(LETTRES):
        return False

    # ④ Bonne réponse : une lettre A-D
    correct = raw_quiz.get("correct")
    return isinstance(correct, str) and correct.strip().upper() in LETTRES


def parse_quiz_output(llm_text: str) -> list[dict[str, Any]]:
    """Extrait les questions JSON de la réponse texte du SLM.

    Le SLM entoure souvent le JSON de phrases ou de ```json ... ```, d'où
    l'extraction par regex avant json.loads.

    Returns:
        Liste des questions valides (vide si rien d'exploitable).
    """
    # 1. Isoler le bloc JSON dans le texte
    match = REGEX_JSON.search(llm_text)
    if not match:
        return []

    # 2. Convertir le texte en objets Python
    try:
        data = json.loads(match.group(0))
        # Toujours travailler sur une liste (le SLM peut renvoyer une seule question)
        questions = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        # Liste mal formée ou tronquée : on récupère les questions une par une
        questions = []
        for objet in REGEX_OBJET_JSON.findall(match.group(0)):
            try:
                questions.append(json.loads(objet))
            except json.JSONDecodeError:
                continue

    # 3. Corriger les petits écarts du SLM sur 'correct' ("B) ...", texte de l'option)
    questions = [normalize_correct_letter(q) for q in questions]

    # 4. Ne garder que les questions conformes et portant sur les notions du cours
    return [q for q in questions if validate_quiz_structure(q) and is_good_question(q)]


def is_good_question(quiz: dict[str, Any]) -> bool:
    """Filtre de qualité appliqué à une question au format déjà validé.

    Rejette les questions sur l'organisation de l'UE, les noms d'outils, les sigles
    et celles dont les options se ressemblent trop (même réponse mélangée).
    """
    return (
        is_about_course_content(quiz)
        and not is_tool_name_question(quiz)
        and not REGEX_QUESTION_SIGLE.search(quiz["question"])
        and not have_too_similar_options(quiz["options"])
    )


def _mots(texte: str) -> set[str]:
    """Mots significatifs d'un texte (minuscules, 3 lettres et plus)."""
    return {m for m in re.findall(r"[a-zà-ÿ0-9]+", texte.lower()) if len(m) >= 3}


def have_too_similar_options(options: list[str]) -> bool:
    """True si deux options utilisent presque les mêmes mots (ex : mêmes mots dans un autre ordre).

    Dans ce cas l'étudiant ne peut pas distinguer les réponses : la question est inutilisable.
    """
    ensembles = [_mots(o) for o in options]
    for i in range(len(ensembles)):
        for j in range(i + 1, len(ensembles)):
            a, b = ensembles[i], ensembles[j]
            if len(a | b) >= 3 and len(a & b) / len(a | b) >= SEUIL_OPTIONS_TROP_PROCHES:
                return True
    return False


def normalize_correct_letter(quiz: Any) -> Any:
    """Ramène 'correct' à une lettre A-D quand le SLM a écrit 'B)', 'b. texte' ou le texte de l'option."""
    if not isinstance(quiz, dict) or not isinstance(quiz.get("correct"), str):
        return quiz
    correct = quiz["correct"].strip()
    options = quiz.get("options")

    # Le texte exact d'une option -> sa lettre
    if isinstance(options, list):
        for lettre, option in zip(LETTRES, options):
            if isinstance(option, str) and correct.lower() == option.strip().lower():
                return {**quiz, "correct": lettre}

    match = REGEX_LETTRE_DEBUT.match(correct)
    if match:
        return {**quiz, "correct": match.group(1).upper()}
    return quiz


def is_tool_name_question(quiz: dict[str, Any]) -> bool:
    """True si la question demande seulement de reconnaître un nom d'outil ('Quel outil permet...')."""
    return bool(REGEX_QUESTION_OUTIL.search(quiz["question"]))


# --------------------------------------------------------------------------- #
# 3. Correction du quiz
# --------------------------------------------------------------------------- #

def correct_answer_text(quiz: dict[str, Any]) -> str:
    """Renvoie le texte de la bonne réponse (ex : 'B' -> options[1]).

    À n'appeler que sur une question validée par validate_quiz_structure,
    sinon ValueError / KeyError.
    """
    index = LETTRES.index(quiz["correct"].strip().upper())
    return str(quiz["options"][index])


def score_quiz_submission(
    user_answers: dict[int, str], solution_key: dict[int, str]
) -> dict[str, Any]:
    """Compare les réponses de l'étudiant à la clé de correction et calcule la note.

    Args:
        user_answers: {numéro de question: lettre choisie} ; réponse absente ou None = fausse.
        solution_key: {numéro de question: bonne lettre}.

    Returns:
        score, total, note_sur_20 et le détail question par question.
    """
    total = len(solution_key)

    # Comparaison insensible à la casse et aux espaces ("b " == "B")
    details = {
        q: {
            "donnee": user_answers.get(q),
            "attendue": rep,
            "correct": (user_answers.get(q) or "").strip().upper() == rep.strip().upper(),
        }
        for q, rep in solution_key.items()
    }

    nb_correct = sum(1 for d in details.values() if d["correct"])
    return {
        "score": nb_correct,
        "total": total,
        "note_sur_20": round(20 * nb_correct / total, 2) if total else 0.0,
        "details": details,
    }

def format_quiz_for_student(quiz: list[dict[str, Any]]) -> str:
    """Met en forme les questions validées pour l'étudiant, SANS le corrigé.

    Le corrigé est conservé dans l'état et n'est donné qu'après les réponses.
    """
    lignes = []
    for i, q in enumerate(quiz, start=1):
        lignes.append(f"**Question {i}.** {q['question']}")
        lignes.append("")
        for lettre, option in zip(LETTRES, q["options"]):
            lignes.append(f"- {lettre}. {option}")
        lignes.append("")

    exemple = ", ".join(f"{i}-{LETTRES[(i - 1) % len(LETTRES)]}" for i in range(1, len(quiz) + 1))
    lignes.append(f"**À toi de jouer !** Réponds sous la forme : `{exemple}`")
    return "\n".join(lignes)


def is_new_quiz_request(query: str) -> bool:
    """True si l'étudiant demande un nouveau quiz plutôt que de répondre au quiz en cours."""
    return bool(REGEX_NOUVEAU_QUIZ.search(query))


def parse_user_answers(text: str, nb_questions: int) -> dict[int, str]:
    """Lit les réponses de l'étudiant : '1-B, 2-C, 3-A' ou simplement 'B C A'.

    Returns:
        {numéro de question: lettre}, vide si le texte ne ressemble pas à des réponses.
    """
    # Forme numérotée : on ne garde que les numéros qui existent dans le quiz
    numerotees = {
        int(num): lettre.upper()
        for num, lettre in REGEX_REPONSE_NUMEROTEE.findall(text)
        if 1 <= int(num) <= nb_questions
    }
    if numerotees:
        return numerotees

    # Forme courte : autant de lettres isolées que de questions, dans l'ordre
    lettres = [lettre.upper() for lettre in REGEX_LETTRE_ISOLEE.findall(text)]
    if len(lettres) == nb_questions:
        return {i: lettre for i, lettre in enumerate(lettres, start=1)}
    return {}


def format_correction(quiz: list[dict[str, Any]], user_answers: dict[int, str]) -> str:
    """Corrige le quiz : score, note sur 20 et bonne réponse pour chaque question."""
    solution_key = {i: q["correct"].strip().upper() for i, q in enumerate(quiz, start=1)}
    resultat = score_quiz_submission(user_answers, solution_key)

    score = f"**Score : {resultat['score']}/{resultat['total']}** (note : {resultat['note_sur_20']}/20)"
    lignes = [score, ""]
    for i, q in enumerate(quiz, start=1):
        detail = resultat["details"][i]
        donnee = detail["donnee"] or "—"
        bonne = f"{detail['attendue']}. {correct_answer_text(q)}"
        if detail["correct"]:
            lignes.append(f"- ✅ **Question {i}** : {donnee} — bonne réponse ({bonne})")
        else:
            lignes.append(f"- ❌ **Question {i}** : tu as répondu {donnee}, la bonne réponse était {bonne}")
    lignes.append("")
    lignes.append("Demande un nouveau QCM pour continuer à t'entraîner.")
    return "\n".join(lignes)

# --------------------------------------------------------------------------- #
# 4. Réponse de secours (SLM indisponible)
# --------------------------------------------------------------------------- #

def format_domain_response(tool_results: dict[str, Any]) -> str:
    """Génère une réponse de secours à partir des résultats de process_domain_logic."""
    summary = str(tool_results.get("summary", ""))

    # Pas de contenu : le résumé suffit, inutile de parler d'indisponibilité
    if tool_results.get("status") == "no_content":
        return summary

    analyzed = tool_results.get("documents_analyzed", 0)
    return (
        "Le générateur de QCM est momentanément indisponible. "
        f"{summary} ({analyzed} extrait(s) de cours trouvé(s))."
    )

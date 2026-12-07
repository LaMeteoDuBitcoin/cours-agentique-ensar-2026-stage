# Planificateur de révisions

Le flux actuellement disponible est : données structurées → validation →
informations d'évaluation et capacité → pondération des priorités → répartition
en minutes et contrôles par échéance → réponse de l'agent.
L'extraction de ces données depuis une question en français reste à développer.

## Règle de priorité

`score = ((6 - mastery_level) / max(jours_restants, 1)) × poids_évaluation`

Le poids vaut la part documentée de l'épreuve dans la note de l'UE lorsque toutes
les UE du lot ont une pondération fiable. Sinon, toutes conservent le poids 1.

- `mastery_level` est un entier de **0** (aucune maîtrise) à **5** (très bonne maîtrise).
- `jours_restants` est la différence en jours calendaires entre l'examen et la date
  de référence. Un examen aujourd'hui compte pour un jour ; une date passée est rejetée.
- À maîtrise égale, l'examen le plus proche est prioritaire. À échéance égale,
  l'UE la moins maîtrisée est prioritaire.
- Le terme `6 - maîtrise` reste positif : même une UE très bien maîtrisée conserve
  un poids de révision. Ce choix est une heuristique explicite, ajustable ensuite.
- Les pourcentages ou parts relatives calculées à partir des coefficients
  pondèrent le score selon les règles détaillées ci-dessous. Les ECTS ne servent
  pas à estimer une charge ou à pondérer les priorités.

## Entrées du nœud

Dans `state["context_data"]["exam_planner"]`, fournir par exemple :

```python
from datetime import date

planning_input = {
    "total_minutes": 480,
    "reference_date": date(2026, 11, 30),
    "exams": {
        "UE_A": {"exam_date": "2026-12-02", "mastery_level": 4},
        "UE_B": {"exam_date": "2026-12-01", "mastery_level": 3},
        "UE_C": {"exam_date": "2026-12-01", "mastery_level": 2},
    },
}
```

Sans poids documentaire résolu, ces UE fictives produisent les scores **1, 3 et 4**, puis les durées
**60, 180 et 240 minutes**. La somme reste égale aux 480 minutes disponibles.

`reference_date` est facultatif : par défaut, le calcul utilise la date locale
du jour. Le fixer permet de reproduire un test. Les dates d'examen sont des
chaînes strictement au format `YYYY-MM-DD`.

Le mode précédent reste utilisable : fournir `priority_scores` (UE → score)
à la place de `exams`. Fournir les deux sources est une erreur afin d'éviter
une priorité implicite entre des informations potentiellement contradictoires.

Les outils renvoient les scores et les minutes calculés, ou un statut
`missing_input` / `invalid_input` sans répartition partielle. Les minutes sont
ajoutées à la réponse directement par Python, même si le modèle est indisponible.
Cette répartition ne place pas encore les révisions dans des créneaux datés et
ne garantit donc pas leur faisabilité dans les disponibilités de l'étudiant.

## Vérification

Depuis la racine du dépôt :

```bash
uv run pytest src/agents/exam_planner/tests/ tests/test_agent_compliance.py -q
```

Les tests du nœud simulent le RAG et le SLM ; les calculs de priorité et
d'allocation sont exécutés réellement.

## Contrat et validation des entrées

Le contrat normalisé est décrit par `PlanningRequest` dans `contracts.py`.
`validate_planning_request(request)` est une fonction Python pure, sans RAG ni SLM.
Elle ne modifie pas la demande et renvoie :

```python
{
    "status": "valid",  # ou missing_input / invalid_input
    "errors": [],       # [{"field": "exams.UE_A.mastery_level",
                        #   "code": "missing", "message": "..."}]
    "data": {...},      # copie normalisée ; None dès qu'une erreur existe
}
```

Les erreurs détectables sont regroupées en une réponse. Le code `missing` désigne
une information absente ; `invalid` une valeur incorrecte ; `conflict` des données
contradictoires ; `unknown` un champ non reconnu. Le statut global est
`missing_input` si toutes les erreurs concernent des absences, sinon `invalid_input`.
Les fautes de nom de champ ne sont jamais ignorées silencieusement.

| Champ | Contrat |
|---|---|
| `total_minutes` | Plafond facultatif en présence de disponibilités, sinon obligatoire. Entier strictement positif : minutes de **travail effectif**, hors pauses. Aucune conversion depuis une chaîne, un flottant ou un booléen. |
| `reference_date` | Chaîne stricte `YYYY-MM-DD`. Un objet Python `date` reste accepté et est converti en chaîne. Par défaut : date locale du jour. |
| `exams` | Dictionnaire non vide UE → `exam_date` et `mastery_level`. Dates au format strict `YYYY-MM-DD`, non passées ; maîtrise entière de 0 à 5. |
| `priority_scores` | Alternative exclusive à `exams`, réservée au calcul d'allocation. Scores numériques finis, positifs ou nuls ; au moins un positif. Les scores du contrat sont convertis en flottants finis, puis l'allocation utilise des fractions exactes. |
| `availability` | Facultatif à ce stade. Liste non vide de créneaux `start` / `end`, au format local strict `YYYY-MM-DDTHH:MM`, sans secondes ni décalage de fuseau. |
| `session_parameters` | Facultatif. Dictionnaire de paramètres ; chaque valeur non fournie reçoit le défaut décrit ci-dessous. |

Les codes UE sont des chaînes non vides sans espaces aux extrémités. Leur existence
dans les syllabus sera vérifiée par l'étape documentaire, pas par ce contrat.
Les champs facultatifs absents ou à `None` sont considérés comme non fournis.
Un champ obligatoire à `None` est signalé comme manquant.

Les créneaux doivent avoir une fin après le début, rester dans la même journée
et ne pas précéder la date de référence. Deux créneaux adjacents sont acceptés,
mais un chevauchement ou un doublon est rejeté. Une plage traversant minuit doit
être reformulée en créneaux journaliers. Le validateur conserve l'ordre d'entrée ;
l'outil de capacité trie et fusionne ensuite les créneaux adjacents. Ces heures sont des
heures locales de calendrier, sans gestion des changements de fuseau horaire.

`require_availability=True` permet d'exiger ces créneaux dans le validateur.
Cela ne vérifie pas encore la faisabilité : capacité suffisante, temps de pause,
créneaux avant chaque examen et placement des sessions seront contrôlés ensuite.

| Paramètre de session | Défaut | Validation |
|---|---:|---|
| `work_minutes` | 25 | Entier de 1 à 480, au plus égal à la limite quotidienne. |
| `short_break_minutes` | 5 | Entier positif ou nul. |
| `long_break_minutes` | 15 | Entier au moins égal à la pause courte. |
| `sessions_before_long_break` | 4 | Entier strictement positif. |
| `max_daily_work_minutes` | 480 | Entier de 1 à 480 ; limite de travail effectif, hors pauses. |

Exemple d'appel sur une demande structurée :

```python
from src.agents.exam_planner.contracts import validate_planning_request
from src.agents.exam_planner.tools import process_planning_request

validation = validate_planning_request(planning_input)
result = process_planning_request(planning_input, retrieved_docs=[])
```

`process_planning_request()` valide le contrat complet avant les calculs.
`process_exam_planning()` conserve l'interface Python précédente par arguments
nommés et délègue à ce même flux. Le nœud valide l'entrée avant l'accès au RAG ;
les erreurs sont restituées sans appel au modèle. Les disponibilités et paramètres
fournis déterminent le budget utilisable ; ils ne produisent pas encore des sessions datées.

## Informations d'évaluation

`extract_exam_requirements(retrieved_docs, target_ues)` est disponible depuis
`tools.py` (implémentation dans `evaluations.py`). Il travaille uniquement sur les
extraits déjà fournis, sans accès réseau, nouvel index ou estimation de charge.

Il sélectionne les documents par `metadata.code_ue`, puis les sections intitulées
`Modalités d'Évaluation` ou `Évaluation` (accents, apostrophes et numérotation
acceptés). Le titre peut provenir du Markdown ou de `metadata.section_title`.
Les descriptions de cours, prérequis, compétences et bibliographies sont exclus.
Une UE absente des résultats récupérés est signalée comme non documentée ; cela
ne signifie pas que son syllabus n'existe pas dans le corpus.

Chaque ligne d'évaluation est conservée distinctement avec :

- `label` : libellé de l'évaluation ;
- `modalities` : modalités explicitement reconnues (`written`, `oral`, `project`,
  `practical`, `continuous`, `case_study`, `report`, `simulation`, `challenge`).
  Plusieurs modalités peuvent coexister ; une liste vide demande une précision ;
- `session` : `main` ou `resit` lorsque le mot « rattrapage » est explicite ;
- `weight_percent` : pourcentage explicite entre 0 et 100, sinon `None` ;
- `coefficient` : coefficient explicite strictement positif, sinon `None` ;
- `sources` : fichier, identifiant du chunk, titre de section et extrait exact.
  Les métadonnées manquantes restent à `None` et sont signalées.

Un pourcentage n'est pas converti en coefficient, ni l'inverse. Les virgules
décimales sont acceptées. Un rattrapage n'entre pas dans la somme des pourcentages
principaux. Une absence de pourcentage n'est jamais complétée par différence.

Le résultat est un dictionnaire par code UE :

```python
{
    "SD_212": {
        "status": "complete",  # partial / missing / conflict
        "assessments": [...],
        "warnings": [],
    }
}
```

- `complete` : les éléments extraits ont des modalités reconnues, des preuves et
  une répartition principale cohérente totalisant 100 % ;
- `partial` : informations absentes, non reconnues ou ambiguës ;
- `missing` : aucune ligne d'évaluation exploitable dans les sections ciblées ;
- `conflict` : versions contradictoires d'un même libellé, ou somme principale
  supérieure à 100 % après dédoublonnage.

`complete` concerne les extraits reçus, pas l'exhaustivité ou la version officielle
du syllabus. Le parseur vise les évaluations décrites ligne par ligne dans nos
syllabus ; il ne remplace pas une compréhension universelle du français ou de
formats documentaires arbitraires. Les versions contradictoires sont conservées
avec leurs preuves, sans arbitrage automatique. Les libellés différents ne sont
pas fusionnés sur la seule base de leur modalité.

Exemple réel : `SD_212` contient un projet à 50 % et une épreuve écrite à 50 %.
L'outil conserve les deux ; il ne déduit pas de l'échéance fournie laquelle
l'étudiant prépare. `assessment_label` permet désormais d'expliciter ce choix.
Sans sélection entre plusieurs épreuves, les priorités restent non pondérées.

`process_planning_request()` expose ces résultats dans `evaluation_requirements`.
Le nœud récupère les extraits avant d'appeler le flux de calcul : leurs poids
influencent donc les minutes calculées, puis la synthèse par le modèle. La réponse de secours actuelle conserve la répartition des minutes ;
la présentation détaillée de ces informations sera ajoutée avec la restitution
finale du planning. La recherche RAG ciblée reste à compléter séparément.

Les informations documentaires manquantes n'annulent pas l'allocation actuelle :
elle revient, pour l'ensemble du lot, aux scores d'échéance et de maîtrise.
Les motifs et les poids effectivement appliqués sont explicités dans les résultats.


## Disponibilités et budget utilisable

`compute_availability_budget(request)` (exposé dans `tools.py`) valide la demande,
trie les créneaux et fusionne les plages adjacentes d'une même journée. Il réserve
les pauses et applique la limite quotidienne de travail effectif. Un budget
`total_minutes` fourni devient un plafond ; en son absence, les disponibilités
permettent de le déduire. Sans disponibilités, le mode précédent reste utilisable
avec un budget explicite, sans contrôle de capacité.

La politique est explicite :

- Sans heure d'examen, **toute la journée de l'examen est exclue**. Les créneaux
  à partir du dernier examen sont conservés dans `excluded_slots`, sans être comptés.
- Les heures sont locales ; la date de référence ne contient pas d'heure. Les
  créneaux de cette journée sont donc traités comme des disponibilités déclarées,
  sans comparaison avec l'heure courante de la machine.
- Le budget compte le travail effectif, hors pauses. La capacité est calculée
  pour un flux générique de blocs `work_minutes`, avec des blocs terminaux plus
  courts si nécessaire. Même un bloc court compte dans la cadence des pauses.
- Une pause longue **remplace** la pause courte toutes les N sessions. Il n'y a
  pas de pause après la dernière session d'une plage si aucun travail ne suit.
- Une interruption entre plages peut satisfaire la pause requise ; si elle est
  trop courte, le reste de la pause est réservé au début de la plage suivante.
  La cadence est conservée entre plages d'une journée, puis réinitialisée le jour suivant.
- Le plafond quotidien est partagé entre tous les créneaux d'une même journée.
- Ce parcours chronologique établit une capacité pour des sessions génériques ;
  il ne recherche pas une capacité optimale sur toutes les combinaisons de blocs.
  Les changements d'UE et le placement de leurs sessions seront traités ensuite.

Les champs principaux du résultat sont :

| Champ | Sens |
|---|---|
| `status` | `sufficient`, `limited` ou `unavailable` ; erreurs de contrat si entrée invalide. |
| `requested_minutes` | Plafond demandé, ou `None` si le budget doit être déduit. |
| `available_work_minutes` | Capacité de travail calculée après pauses et plafond journalier. |
| `usable_minutes` | Minimum du plafond demandé et de la capacité ; capacité seule sans plafond. |
| `unavailable_minutes` | Écart entre le plafond demandé et la capacité s'il est positif. |
| `available_wall_minutes` | Durée brute des disponibilités éligibles, pauses comprises. |
| `reserved_break_minutes` | Pauses réservées pour calculer **la capacité entière**, pas les pauses d'un futur planning qui n'en utiliserait qu'une partie. |
| `normalized_slots` / `excluded_slots` | Créneaux triés/fusionnés retenus, ou exclus par la date limite. |
| `daily_capacity` | Capacité et durée brute par journée. |
| `capacity_by_deadline` / `capacity_by_ue` | Capacité partagée disponible avant chaque échéance/UE. **Ne pas additionner ces capacités.** |

`process_planning_request()` transmet uniquement `usable_minutes` à l'allocateur.
Il conserve le plafond initial dans `requested_total_minutes`, et expose le
calcul dans `availability_budget`. Si aucune minute n'est utilisable, il renvoie
`insufficient_availability` sans appeler l'allocateur qui exige un budget positif.

Après l'allocation, `check_deadline_capacity()` compare, pour chaque date,
**la somme des minutes attribuées aux UE exigibles** à la capacité commune avant
cette date. Une pression sur une échéance est signalée dans
`deadline_capacity_check` et dans la réponse déterministe ; elle n'est pas corrigée
en modifiant silencieusement les priorités. Un résultat `passed` est une condition
nécessaire, **pas une certification de faisabilité du futur planning**.
En mode scores manuels sans dates, ce contrôle vaut `not_checked` avec un message
explicite. Un statut général `success` signifie que les calculs ont abouti, même
si les diagnostics de capacité demandent de revoir la répartition.

Le flux reste compatible avec `process_exam_planning()` : cette interface accepte
aussi `availability` et `session_parameters`. La pondération documentaire intervient
avant l'allocation et ses contrôles par échéance. Les scores fournis directement
par `priority_scores` ne sont pas repondérés.

## Vérification de compatibilité

Les tests couvrent les anciens appels, les erreurs de contrat, les dates normalisées,
les pauses entre créneaux, les échéances partagées, les calculs de priorité,
l'allocation, l'extraction documentaire et le passage des résultats au modèle.
La revue parallèle a aussi conduit à corriger :

- les débordements flottants de l'allocation, désormais calculée en fractions exactes ;
- le repli déterministe lorsque l'initialisation du RAG échoue ;
- la reconnaissance des modalités niées (exemple : « projet sans soutenance ») ;
- la lecture erronée d'un suffixe numérique dans `1e2%`, désormais non reconnu ;
- le comptage d'une ligne `Total` comme une épreuve supplémentaire.

Le parseur documentaire reste adapté aux sections avec une évaluation par ligne.
Des sous-sections de session imbriquées ne sont pas interprétées : elles peuvent
produire un résultat incomplet/manquant, qui ne doit pas être complété par invention.


## Sélection d'épreuve et pondération des priorités

`resolve_evaluation_weights()` est exposé depuis `tools.py` et implémenté dans
`weighting.py`. Il consomme les examens validés et les informations extraites.

Chaque examen accepte deux champs facultatifs supplémentaires :

```python
{
    "exam_date": "2026-12-02",
    "mastery_level": 2,
    "assessment_label": "Épreuve terminale écrite de théorie statistique (2h00)",
    "assessment_session": "main",  # main par défaut ; resit pour le rattrapage
}
```

`assessment_label` correspond **exactement** au `label` retourné par l'extracteur,
avec les accents, sans poids final ni espaces aux extrémités. Le contrat valide
sa forme ; le résolveur vérifie qu'il existe dans les extraits de l'UE et dans la
session demandée. Sans libellé, une seule épreuve candidate permet une sélection
implicite ; plusieurs épreuves imposent une précision. Une date seule ne permet
jamais de choisir entre un écrit et un projet.

La politique est commune à toutes les UE d'une demande :

1. Un pourcentage est utilisé comme part entre 0 et 1 si la répartition principale
   extraite est complète, cohérente, traçable et sans avertissement.
2. À défaut de tout pourcentage, des coefficients tous connus et positifs dans
   l'UE permettent de calculer `coefficient_épreuve / somme_coefficients_UE`.
   Les coefficients bruts de différentes UE ne sont jamais comparés directement.
   La conversion n'est faite que si les seuls avertissements de l'extracteur
   concernent l'absence des pourcentages ; les autres ambiguïtés l'interdisent.
3. Si pourcentages et coefficients sont tous connus, leurs parts doivent être
   cohérentes entre elles ; en cas de contradiction, aucune source n'est choisie.
4. Si une UE n'a pas de part fiable (épreuve non sélectionnée, poids absent,
   document partiel, provenance insuffisante ou conflit), **toutes les UE du lot
   conservent le facteur 1**. Le résultat ne mélange donc pas des scores pondérés
   et non pondérés. Les motifs et les candidats sont disponibles pour les futures
   questions de clarification à l'étudiant.
5. Les poids de rattrapage ne sont pas comparés aux parts du contrôle principal :
   ils conduisent actuellement au même repli neutre explicite.

Le résultat est exposé dans `priority_weighting` :

- `status` : `applied` ou `neutral_fallback` ;
- `weights` : facteurs effectivement transmis à `compute_priority_scores()` ;
- `details` par UE : épreuve sélectionnée et ses preuves, libellés candidats,
  `documented_factor`, `applied_factor`, `basis` et `reason` ;
- `warnings` : motifs de non-application, également restitués dans la réponse
  déterministe, y compris si le modèle est indisponible.

Les informations documentaires originales ne sont pas écrasées : une part calculée
à partir des coefficients ne devient pas un pourcentage prétendument extrait.
Les poids manuels ne peuvent pas être ajoutés au contrat d'entrée pour contourner
les preuves : le mode alternatif `priority_scores` reste disponible et conserve
ses scores sans repondération (`priority_weighting=None`).

Un poids explicitement nul donne un score nul. Si toutes les épreuves sélectionnées
ont un poids nul, le statut est `no_revision_priority`, sans appel à l'allocateur.
Un sous-dépassement numérique causé par des coefficients extrêmes rétablit les
poids neutres pour tout le lot, avec un motif explicite.

Cette formule est une heuristique de répartition selon l'urgence, la maîtrise et
la contribution de l'épreuve à la note de son UE. Elle n'est ni une estimation de
charge de travail, ni un calcul de crédits ECTS, ni une garantie de faisabilité
d'un calendrier. Les contrôles de capacité sont réévalués sur les minutes pondérées ;
le placement et la validation des sessions restent les étapes suivantes.

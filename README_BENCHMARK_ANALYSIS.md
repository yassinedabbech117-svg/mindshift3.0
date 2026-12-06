# Analyse des benchmarks — MindShift

## Objectif

Décrire les résultats de chaque benchmark caractéristique par caractéristique et modèle par modèle, puis suivre leur évolution temporelle. La source est ml_results/recommendation_dataset_prepared.csv. Ce document est indépendant des notebooks et des README existants.

## Structure observée de la base

La base préparée contient 59 921 lignes et 35 colonnes, dont 22 caractéristiques de qualité. Une ligne n'est pas nécessairement un modèle unique : elle dépend aussi de la date de snapshot, du fournisseur/API et du scénario de requête. Les dimensions à conserver sont SnapshotDate, Model, API ID, Company, Size, ContextWindow, length et Query Length. Les scénarios observés comprennent les longueurs Short, Medium, Long et Extra Long, avec des Query Length de 300, 1 000, 1 500 et 2 000 tokens.

Les snapshots vont du 10 septembre 2025 au 18 novembre 2026 (dates interprétées mois/jour/année dans le notebook temporel). La valeur Model peut correspondre à plusieurs scénarios ou API IDs : pour comparer des versions/fournisseurs, garder l'API ID et les paramètres du scénario.

## Benchmarks à analyser

| Caractéristique | Colonnes de benchmark | Lecture principale |
|---|---|---|
| Score global | Artificial Analysis Intelligence Index | Indice général; analyser séparément des scores de tests spécifiques. |
| Raisonnement scientifique et connaissances | GPQA Diamond (Scientific Reasoning), Humanity's Last Exam (Reasoning & Knowledge), MMLU-Pro (Reasoning & Knowledge), CritPt (Physics Reasoning) | Résultats sur questions de niveau avancé et domaines scientifiques. |
| Raisonnement visuel | MMMU-Pro (Visual Reasoning) | Performance multimodale/visuelle. |
| Programmation | LiveCodeBench (Coding), SciCode (Coding), HumanEval (Coding) | Comparer les benchmarks de code un par un; ils ne sont pas interchangeables. |
| Agents et usage d'outils | Terminal-Bench Hard (Agentic Coding & Terminal Use), 𝜏²-Bench Telecom (Agentic Tool Use), APEX-Agents-AA, GDPval-AA | Capacités agentiques et exécution de tâches/outils. |
| Mathématiques | AIME 2024 (Competition Math), AIME 2025 (Competition Math), Math 500 (Competition Math) | Résultats de mathématiques; distinguer les années et les jeux d'épreuves. |
| Suivi d'instructions | IFBench (Instruction Following) | Respect des contraintes et consignes. |
| Contexte long | AA-LCR (Long Context Reasoning) | Raisonnement lorsque le contexte s'allonge. |
| Exactitude et non-hallucination | AA-OmniscienceAccuracy, AA-OmniscienceNon-HallucinationRate, ArtificialAnalysisOmniscience Index | Exactitude, réponses non hallucinées et indice associé; garder les trois colonnes distinctes. |
| Préférence humaine | Chatbot Arena | Préférence déclarée par les utilisateurs; disponibilité à vérifier avant toute comparaison. |

## Méthode d'analyse, pour chaque caractéristique

1. Convertir les scores en nombres dans une copie d'analyse seulement : retirer le symbole % pour les colonnes enregistrées comme chaînes; conserver la valeur numérique sur son échelle d'origine. Ne pas transformer les marqueurs -- en zéro.
2. Calculer les valeurs manquantes et le nombre d'observations valides séparément pour chaque benchmark et modèle. Aucune valeur manquante n'est imputée pour cette analyse.
3. Produire, pour chaque modèle/API/scénario, le nombre d'observations, la médiane, la moyenne, l'écart-type, les quartiles, le minimum et le maximum. Afficher la couverture avec les statistiques : deux modèles ayant des nombres d'observations différents ne sont pas directement aussi fiables.
4. Comparer les modèles sur le même benchmark et le même scénario (length, Query Length, ContextWindow). Le rang est calculé à date/scénario comparable, jamais en mélangeant des échelles ou des conditions de test différentes.
5. Pour la dimension temporelle, trier les snapshots par date et calculer l'évolution début-fin et la pente uniquement lorsque plusieurs dates sont disponibles pour la même API/scénario. Signaler le nombre de snapshots et les ruptures de couverture.
6. Détecter les doublons sur les clés SnapshotDate, Model, API ID, length, Query Length avant toute agrégation. Si plusieurs lignes restent pour une clé, documenter la règle retenue; ne pas les supprimer silencieusement.

## Sorties recommandées

- Table détaillée par benchmark et modèle : statistiques, nombre de valeurs valides, couverture, premier/dernier snapshot et tendance temporelle.
- Table de classement par scénario : rang pour un benchmark donné, à scénario/date identiques, avec la valeur et la couverture.
- Profil de chaque modèle : une ligne par modèle/API et une colonne par benchmark, en conservant les valeurs absentes et les scénarios séparés.
- Graphiques : une série temporelle par benchmark avec un panneau par modèle, et une carte de chaleur des rangs uniquement pour comparer plusieurs benchmarks après normalisation documentée.

## Précautions d'interprétation

- Un score brut de GPQA ne se compare pas à un score brut de HumanEval. Un score composite entre benchmarks nécessite une normalisation explicite et des poids justifiés; sans cela, ne pas annoncer un meilleur modèle global.
- Une absence de score signifie non observé/non fourni, pas zéro ni échec. Les colonnes de benchmark ont des taux de couverture différents.
- Des noms de modèles identiques peuvent cacher des configurations ou fournisseurs différents; conserver API ID, Company et les paramètres du scénario.
- Une variation temporelle peut provenir d'une nouvelle version, d'un fournisseur ou d'un scénario changé. Elle ne prouve pas à elle seule une amélioration causale du modèle.
- Vérifier le sens et l'échelle de chaque benchmark dans sa définition source avant de conclure qu'une valeur plus élevée est meilleure.

## Exemple de lecture (à ne pas généraliser)

Dans les premières lignes visibles du fichier, pour le snapshot du 10/09/2025 et le scénario Short / 300 tokens, l'Artificial Analysis Intelligence Index vaut 67 pour GPT-5 (high), 66 pour GPT-5 (medium), 65 pour Grok 4 et 65 pour o3. C'est uniquement un exemple de lecture de ce scénario; le classement complet doit être calculé avec la base entière et les règles ci-dessus.

## Fichier source et notebook temporel

- Source : ml_results/recommendation_dataset_prepared.csv
- Notebook de visualisation temporelle : notebooks/time_series_models.ipynb
- Ce README décrit le protocole d'analyse; il ne modifie pas le CSV source et ne prétend pas contenir des résultats statistiques complets qui n'ont pas été calculés ici.

# mindshift3.0
# MindShift — Recommandation de modèles d’IA à impact mesuré

MindShift aide à choisir un modèle de langage selon la tâche et les priorités de l’utilisateur, en mettant en regard la qualité des benchmarks, la rapidité, l’infrastructure et l’impact environnemental. L’application sélectionne uniquement les annexes utiles à la demande et transmet leur contenu à Groq pour produire une recommandation argumentée.

## Contenu du dépôt

- `master_environmental_dataset.csv` : jeu de données fourni, utilisé par les étapes de préparation et d’analyse.
- `mindshift_preprocess.py`, `mindshift_clustering.py` : pipelines de préparation et clustering reproductibles.
- `notebooks/` : notebooks des analyses de performance, infrastructure, énergie, carbone et eau.
- `BENCHMARK_TEMPORAL_ANALYSIS.txt` et `prepare_benchmark_chunks.py` : rapport qualité et préparation hors ligne des chunks de benchmarks.
- `ml_results/results/benchmark_quality_chunks.jsonl` : chunks qualité utilisés par la récupération.
- `ml_results/results/cluster_plots/characteristic_daily/` : graphiques journaliers chargés par l’application.
- `application_recommandation/` : application Streamlit.
- `video demo/` : enregistrements de démonstration disponibles.

Les données dérivées et les modèles sérialisés ne sont pas tous versionnés. Les scripts et notebooks permettent de les régénérer à partir du CSV source.

## Prérequis

- Python 3.11 ou plus récent.
- Une clé API Groq configurée par la personne qui héberge l’application.
- Le CSV source et les annexes listées ci-dessus.

## Installation

Depuis la racine du projet :

```powershell
py -3.11 -m venv .venv
..venvScriptsActivate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dans un terminal Windows où l’exécution des scripts PowerShell est désactivée, active l’environnement depuis l’invite de commandes avec `.venv\Scripts\activate.bat`.

## Préparer les données et les clusters

Depuis la racine :

```powershell
python mindshift_preprocess.py
```

Puis exécute les notebooks de clustering dans VS Code/Jupyter, ou lance le script commun :

```powershell
python mindshift_clustering.py --data master_environmental_dataset.csv
```

Pour régénérer les chunks qualité après modification du rapport :

```powershell
python prepare_benchmark_chunks.py
```

Les détails des colonnes, paramètres, sorties et limites sont documentés dans `README_preprocess.md`, `README_clustering.md` et `README_BENCHMARK_ANALYSIS.md`.

## Démarrer l’application

```powershell
cd application_recommandation
python -m streamlit run app.py
```

Avant le démarrage, configure `GROQ_API_KEY` comme variable d’environnement, ou crée localement `application_recommandation/.streamlit/secrets.toml` à partir de `application_recommandation/.streamlit/secrets.toml.example` :

```toml
GROQ_API_KEY = "votre-cle-groq"
```

Ne partage jamais la clé et ne l’ajoute jamais au dépôt. La clé fournie dans une conversation doit être remplacée si elle a été exposée. L’application ne demande pas de clé à ses utilisateurs. Le modèle Groq par défaut peut être remplacé via la variable `GROQ_MODEL`.

L’application attend les chunks qualité et les cinq PNG des clusters dans les chemins indiqués plus haut. Si ces annexes manquent, elle affiche une erreur explicite.

## Principes d’analyse

Les caractéristiques mesurées sont regroupées séparément : qualité des benchmarks, performance, infrastructure, énergie, carbone et eau. Les clusters sont des profils descriptifs, pas des notes universelles. Les recommandations doivent tenir compte du scénario `length` / `Query Length`, de la période observée et des données disponibles pour le modèle. Le classement reste limité par la couverture des benchmarks et des mesures environnementales.

## Démonstration et présentation

Les enregistrements présents dans `video demo/` servent de démonstrations. Une présentation de soutenance reste à produire/ajouter au dépôt.

## Dépôt et partage au jury

Le CSV source fait environ 75 Mo. Il est conservé conformément au critère « Jeu de données fourni » ; vérifier la politique de taille du service Git choisi avant publication, ou utiliser Git LFS si nécessaire. Le projet est configuré « tous droits réservés » : rendre un dépôt public ou donner accès au jury doit être décidé séparément. Un dépôt GitHub accessible au jury n’est pas fourni avec ces fichiers.

## Licence

Tous droits réservés. Voir [LICENSE](LICENSE). Aucune licence open source n’est accordée.

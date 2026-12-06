# MindShift — Recommandation avec récupération de chunks

L’utilisateur saisit sa tâche et ses besoins. Les chunks qualité sont préparés hors application, puis Groq sélectionne les identifiants pertinents dans un petit catalogue avant que l’application ne lui transmette leur contenu.

## Préparer les chunks une fois
Depuis la racine `mindshift`, après mise à jour de `BENCHMARK_TEMPORAL_ANALYSIS.txt` :

```powershell
python prepare_benchmark_chunks.py
```

Le script écrit `ml_results/results/benchmark_quality_chunks.jsonl`. Chaque ligne est un chunk pré-découpé par benchmark, `length` et `Query Length`, avec ses meilleurs scores observés. Cette préparation ne contacte aucun LLM. Relance-la uniquement après avoir modifié le TXT source.

## Récupération lors d’une demande
Quand **Qualité** est sélectionné, l’application filtre d’abord les scénarios cochés, envoie à Groq seulement les métadonnées des chunks disponibles, puis Groq renvoie les `chunk_id` pertinents pour la tâche. L’application valide ces identifiants et transmet le contenu de huit chunks au maximum à la requête de recommandation. Le TXT complet n’est pas envoyé. Les graphiques restent routés selon les besoins sélectionnés : Performance, Infrastructure, carbone, énergie et eau.

## Correspondance besoins / annexes
- **Qualité** → chunks issus de `BENCHMARK_TEMPORAL_ANALYSIS.txt` ;
- **Rapidité / latence** → graphique Performance ;
- **Infrastructure** → graphique Infrastructure ;
- **Faible empreinte carbone** → graphique carbone ;
- **Faible consommation énergétique** → graphique énergie ;
- **Faible consommation d’eau** → graphique eau.

Les graphiques sont dans `ml_results/results/cluster_plots/characteristic_daily`. Les scénarios sélectionnables sont Short/300, Medium/1000, Long/1500 et Extra Long/2000. Si aucun scénario n’est choisi, le retriever peut choisir dans tous les scénarios pertinents.

## Configurer Groq
Dans `application_recommandation/.streamlit/secrets.toml`, renseigne une nouvelle clé créée dans [GroqCloud](https://console.groq.com/keys) :

```toml
GROQ_API_KEY = "TA_NOUVELLE_CLE_GROQ"
```

Le modèle par défaut est `qwen/qwen3.8-27b`. Les erreurs 429/503 réessaient avec un délai visible.

## Démarrer l’application
Depuis `application_recommandation` :

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

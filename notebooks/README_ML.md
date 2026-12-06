# MindShift ML notebooks

Open and run these notebooks yourself in VS Code. Each notebook fixes K-Means
with a fixed K for each notebook and uses all rows that remain after removing
missing values. The carbon notebook writes `empreinte_carbone`; the energy
notebook writes `consommation_energetique`; the infrastructure notebook writes
`profil_infrastructure`; the performance notebook writes `profil_performance`.
The water notebook writes `consommation_eau`. These columns contain the
accepted class names in place of numeric IDs.
`SnapshotDate`, `Model`, `length`, and `Query Length` stay in the output as
metadata and are not training features. No stability resampling is performed.

## Notebooks

- `performance_clustering.ipynb`
- `infrastructure_clustering.ipynb`
- `energy_clustering.ipynb`
- `carbon_clustering.ipynb`
- `water_clustering.ipynb`

The notebooks read the matching CSV from `../preprocessed_data/` when opened
from the `notebooks/` folder, or find the MindShift project root when run from
the project directory. They save outputs under `ml_results/`:

- cleaned, unit-normalized CSVs;
- row assignments and cluster centroids;
- K=3 evaluation metrics;
- one reusable `.joblib` K-Means artifact per dataset.

## Unit handling

- Energy: all impact and projection values are converted to **Wh**.
- Water: total **Site & Source** only; impact and projection values are converted
  to **L**.
- Carbon: values are converted to **gCO2e**.
- Metadata and projections are preserved, but projections are context fields,
  not training features, because they are deterministic multiples of per-query
  impact.
- Rows with missing values in the selected features or metadata are removed
  from the cleaned CSV and training set. The source CSVs are not modified.

Install the notebook dependencies if needed:

```bash
python -m pip install pandas numpy scikit-learn joblib threadpoolctl ipython
```

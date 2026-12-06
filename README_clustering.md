# MindShift: performance and infrastructure clustering

The supplied folder contained `master_environmental_dataset.csv`, `data.ipynb`,
an empty `datapreprocess.ipynb`, and the French requirements PDF. It did not
contain an established scripts package, so this workflow is a standalone script
that leaves the existing notebooks and data untouched.

## Run

Install the Python dependencies once:

```bash
python -m pip install pandas numpy scikit-learn openpyxl
```

Run from the MindShift folder after placing `mindshift_clustering.py` there:

```bash
python mindshift_clustering.py --data master_environmental_dataset.csv
```

Or point to the data and choose an output folder explicitly:

```bash
python mindshift_clustering.py --data "C:/path/master_environmental_dataset.csv" --output "C:/path/results"
```

## Workflows

Performance uses the 11 available latency and token-throughput columns:
`First AnswerToken (s)`, `MedianFirst Chunk (s)`, P5/P25/P75/P95 First Chunk,
`MedianTokens/s`, and P5/P25/P75/P95 Tokens/s.

Infrastructure uses the available direct resource and facility indicators:
`GPUs Power Draw`, `Non-GPUs Power Draw`, `Max GPU Power Utilization`,
`Min GPU Power Utilization`, `Non-GPU Power Utilization`, `PUE`, `WUE (Site)`,
`WUE (Source)`, and `CIF`. This resolves “GPU utilization” into the two exact
columns present in the CSV; use both WUE columns to retain the site/source
distinction.

Each workflow has its own median imputation and standardization pipeline.
Candidate K values 2–8 are scored with inertia, sampled silhouette, Davies–
Bouldin, and Calinski–Harabasz; K=3 is used for the requested labels and a
30-repeat, 80% subsampling stability estimate (ARI). Cluster labels are derived
from centroids. They are descriptive and should be reviewed alongside the
centroid files before being used in recommendations.

`SnapshotDate`, `Model`, `length`, `Query Length`, and every other input column
are carried into the assignment files. Rows sharing the same
SnapshotDate/Model/length/Query Length key are retained because their measured
values can differ; they are reported by the inspection output, never silently
deduplicated. Rows with no usable value for any feature are excluded from that
workflow and keep a blank cluster assignment.

The infrastructure fit uses one point per distinct 9-feature infrastructure
signature. This follows the requirements document, which says these parameters
are constant by hosting provider, and prevents repeated snapshots and response
lengths from overweighting a configuration. The resulting labels are then
joined back to every original row. `infrastructure_profiles.csv` lists the
distinct profiles used to fit that model.

## Outputs

- `data_inspection.json`: dimensions, exact column names, duplicate counts,
  date parsing, and per-column missingness.
- `performance_k_evaluation.csv` and `infrastructure_k_evaluation.csv`.
- `performance_assignments.csv` and `infrastructure_assignments.csv`: original
  rows plus cluster ID and human-readable label.
- `*_centroids.csv`, `*_stability.json`, and `run_summary.json`.

The input CSV has 59,926 rows and 109 columns, 82 distinct models, 402 snapshot
dates, 0 exact duplicate rows, and 22 distinct infrastructure signatures. For
the SnapshotDate/Model/length/Query Length key, 1,020 rows belong to repeated
keys (519 later occurrences). The selected feature columns had no missing
values in the inspected dataset. The script checks these properties again at
runtime rather than assuming they will remain true.

On this dataset, performance K=3 had silhouette 0.444 and mean subsampling ARI
0.996 (range 0.967–1.000). K=2 had the higher silhouette (0.552), so K=3 is a
requested profile choice rather than the best score on every metric.
Infrastructure K=3 had silhouette 0.401 and mean ARI 0.747 (range
0.280–1.000); K=8 scored slightly higher silhouette (0.422), and K=3 produced
a singleton profile. Treat its three labels as provisional and review the
centroids/profile list before making recommendations.

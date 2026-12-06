"""Performance and infrastructure K-Means workflows for MindShift.

Run from any directory with:
  python mindshift_clustering.py --data path/to/master_environmental_dataset.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PERFORMANCE = [
    "First AnswerToken (s)", "MedianFirst Chunk (s)",
    "P5First Chunk (s)", "P25First Chunk (s)", "P75First Chunk (s)",
    "P95First Chunk (s)", "MedianTokens/s", "P5Tokens/s", "P25Tokens/s",
    "P75Tokens/s", "P95Tokens/s",
]
INFRASTRUCTURE = [
    "GPUs Power Draw", "Non-GPUs Power Draw", "Max GPU Power Utilization",
    "Min GPU Power Utilization", "Non-GPU Power Utilization", "PUE",
    "WUE (Site)", "WUE (Source)", "CIF",
]
METADATA_CANDIDATES = ["SnapshotDate", "Model", "API ID", "Company", "Size",
                       "Hardware", "Host", "length", "Query Length"]


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def describe_data(df: pd.DataFrame, out: Path) -> dict:
    key = [c for c in ["SnapshotDate", "Model", "length", "Query Length"] if c in df]
    report = {
        "rows": int(len(df)), "columns": int(len(df.columns)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_observation_key_rows": int(df.duplicated(key, keep=False).sum()) if key else None,
        "observation_key": key,
        "unique_models": int(df["Model"].nunique(dropna=True)) if "Model" in df else None,
        "snapshot_count": int(df["SnapshotDate"].nunique(dropna=True)) if "SnapshotDate" in df else None,
        "missingness": {str(c): round(float(v), 6) for c, v in df.isna().mean().items()},
        "column_names": [str(c) for c in df.columns],
    }
    if "SnapshotDate" in df:
        dates = pd.to_datetime(df["SnapshotDate"], format="%m/%d/%Y", errors="coerce")
        report["parsed_snapshot_min"] = str(dates.min())
        report["parsed_snapshot_max"] = str(dates.max())
        report["unparsed_snapshot_values"] = int(dates.isna().sum())
    (out / "data_inspection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def evaluate_k(z: np.ndarray, k: int, seed: int) -> tuple[KMeans, dict]:
    model = KMeans(n_clusters=k, n_init=20, random_state=seed)
    labels = model.fit_predict(z)
    result = {"k": k, "inertia": float(model.inertia_),
        "silhouette": float(silhouette_score(
            z, labels, sample_size=min(5000, len(z)), random_state=seed)),
              "davies_bouldin": float(davies_bouldin_score(z, labels)),
              "calinski_harabasz": float(calinski_harabasz_score(z, labels)),
              "smallest_cluster": int(pd.Series(labels).value_counts().min())}
    return model, result


def stability(z: np.ndarray, reference: np.ndarray, k: int, seed: int,
              repeats: int, fraction: float = .8) -> dict:
    rng = np.random.default_rng(seed)
    n = len(z)
    train_n = max(k + 1, int(n * fraction))
    scores = []
    for i in range(repeats):
        sample = rng.choice(n, size=min(train_n, n), replace=False)
        candidate = KMeans(n_clusters=k, n_init=10, random_state=seed + i + 1).fit(z[sample])
        # Compare predictions over the same complete set; ARI ignores cluster-number permutations.
        scores.append(adjusted_rand_score(reference, candidate.predict(z)))
    return {"method": "80% subsampling; refit and predict the full valid cohort",
            "repeats": repeats, "ari_mean": float(np.mean(scores)),
            "ari_std": float(np.std(scores)), "ari_min": float(np.min(scores)),
            "ari_max": float(np.max(scores))}


def cluster_label_map(name: str, features: list[str], centers: np.ndarray,
                      scaler: StandardScaler) -> dict[int, str]:
    raw = scaler.inverse_transform(centers)
    if name == "performance":
        latency = [i for i, f in enumerate(features) if "Chunk" in f or "AnswerToken" in f]
        throughput = [i for i, f in enumerate(features) if "Tokens/s" in f]
        # Higher score means quicker response and greater throughput.
        score = -centers[:, latency].mean(axis=1) + centers[:, throughput].mean(axis=1)
        order = np.argsort(score)
        terms = ["Slow response", "Balanced performance", "Fast response"]
        if len(features) and len(order) == 3:
            return {int(cluster): terms[rank] for rank, cluster in enumerate(order)}
        return {i: f"Performance profile {i}" for i in range(len(centers))}

    # Descriptive labels point to the centroid's largest standardized deviation.
    priority = ["GPUs Power Draw", "Non-GPUs Power Draw", "Max GPU Power Utilization",
                "Min GPU Power Utilization", "Non-GPU Power Utilization", "PUE",
                "WUE (Site)", "WUE (Source)", "CIF"]
    indices = sorted(range(len(features)), key=lambda i: priority.index(features[i]) if features[i] in priority else 999)
    labels = {}
    for cluster, center in enumerate(centers):
        idx = max(indices, key=lambda i: abs(center[i]))
        direction = "high" if center[idx] >= 0 else "low"
        labels[cluster] = f"{direction} {features[idx]} profile"
    return labels


def run_workflow(df: pd.DataFrame, name: str, requested: list[str], out: Path,
                 seed: int, stability_repeats: int) -> dict:
    present = [c for c in requested if c in df.columns]
    missing = [c for c in requested if c not in df.columns]
    if len(present) < 2:
        return {"status": "skipped", "reason": "Fewer than two expected feature columns found.",
                "found_features": present, "missing_features": missing}

    numeric = df[present].apply(pd.to_numeric, errors="coerce")
    all_missing = numeric.columns[numeric.notna().sum() == 0].tolist()
    numeric = numeric.drop(columns=all_missing)
    if numeric.shape[1] < 2:
        return {"status": "skipped", "reason": "Fewer than two usable numeric features.",
                "found_features": present, "missing_features": missing, "all_missing": all_missing}

    valid = numeric.notna().any(axis=1)
    row_x = numeric.loc[valid]
    # Infrastructure measurements are repeated across snapshots and response
    # lengths. Fit one point per distinct 9-feature signature so repetition does
    # not give a host configuration thousands of extra votes.
    profile_inverse = None
    if name == "infrastructure":
        imputed_rows = SimpleImputer(strategy="median").fit_transform(row_x)
        _, profile_first, profile_inverse = np.unique(
            imputed_rows, axis=0, return_index=True, return_inverse=True)
        x = row_x.iloc[profile_first]
    else:
        x = row_x
    if len(x) < 4:
        return {"status": "skipped", "reason": "Too few usable rows for K=3."}
    prep = make_pipeline()
    z = prep.fit_transform(x)
    scaler = prep.named_steps["scaler"]
    max_k = min(8, len(x) - 1, len(x) - 1)
    scores = []
    models = {}
    for k in range(2, max_k + 1):
        model, metrics = evaluate_k(z, k, seed)
        scores.append(metrics)
        models[k] = model
    pd.DataFrame(scores).to_csv(out / f"{name}_k_evaluation.csv", index=False)
    model = models[3]
    labels = model.labels_
    row_labels = labels[profile_inverse] if profile_inverse is not None else labels
    mapping = cluster_label_map(name, list(numeric.columns), model.cluster_centers_, scaler)

    result = df.copy()
    result[f"{name}_cluster_id"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    result.loc[valid, f"{name}_cluster_id"] = row_labels
    result[f"{name}_cluster_label"] = result[f"{name}_cluster_id"].map(mapping)
    result.to_csv(out / f"{name}_assignments.csv", index=False)
    if name == "infrastructure":
        profile_rows = df.loc[valid].iloc[profile_first].copy()
        profile_rows[f"{name}_cluster_id"] = labels
        profile_rows[f"{name}_cluster_label"] = profile_rows[f"{name}_cluster_id"].map(mapping)
        profile_rows.to_csv(out / "infrastructure_profiles.csv", index=False)

    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=numeric.columns)
    centers.insert(0, "cluster_id", range(3))
    centers.insert(1, "cluster_label", [mapping[i] for i in range(3)])
    centers.to_csv(out / f"{name}_centroids.csv", index=False)
    stab = stability(z, labels, 3, seed, stability_repeats)
    (out / f"{name}_stability.json").write_text(json.dumps(stab, indent=2), encoding="utf-8")
    return {"status": "completed", "found_features": list(numeric.columns),
            "missing_expected_features": missing, "all_missing_features": all_missing,
            "rows_clustered": int(len(x)), "source_rows_with_labels": int(len(row_x)),
            "rows_excluded": int(len(df) - len(row_x)),
            "labels": {str(k): v for k, v in mapping.items()}, "stability": stab}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CSV or Excel dataset")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: <data folder>/clustering_results)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stability-repeats", type=int, default=30)
    args = parser.parse_args()
    out = args.output or args.data.parent / "clustering_results"
    out.mkdir(parents=True, exist_ok=True)
    df = load_table(args.data)
    inspection = describe_data(df, out)
    report = {"inspection": {k: v for k, v in inspection.items() if k != "missingness" and k != "column_names"}}
    for name, features in [("performance", PERFORMANCE), ("infrastructure", INFRASTRUCTURE)]:
        report[name] = run_workflow(df, name, features, out, args.seed, args.stability_repeats)
    (out / "run_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

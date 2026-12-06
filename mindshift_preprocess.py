"""Prepare separate, feature-only CSV inputs for MindShift cluster workflows.

Run from the MindShift project folder:
  python mindshift_preprocess.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PERFORMANCE_COLUMNS = [
    "First AnswerToken (s)",
    "MedianFirst Chunk (s)",
    "P5First Chunk (s)",
    "P25First Chunk (s)",
    "P75First Chunk (s)",
    "P95First Chunk (s)",
    "MedianTokens/s",
    "P5Tokens/s",
    "P25Tokens/s",
    "P75Tokens/s",
    "P95Tokens/s",
]

INFRASTRUCTURE_COLUMNS = [
    "GPUs Power Draw",
    "Non-GPUs Power Draw",
    "Max GPU Power Utilization",
    "Min GPU Power Utilization",
    "Non-GPU Power Utilization",
    "PUE",
    "WUE (Site)",
    "WUE (Source)",
    "CIF",
]

SCENARIOS = ["Max", "Min", "Combined"]
STATISTICS = ["Mean", "Std"]
ENERGY_IMPACT_COLUMNS = [
    f"{stat} {scenario} Energy (Wh)"
    for scenario in SCENARIOS for stat in STATISTICS
]
CARBON_IMPACT_COLUMNS = [
    f"{stat} {scenario} Carbon (gCO2e)"
    for scenario in SCENARIOS for stat in STATISTICS
]
WATER_IMPACT_TYPES = ["Water (Site & Source, mL)"]
WATER_IMPACT_COLUMNS = [
    f"{stat} {scenario} {impact_type}"
    for scenario in SCENARIOS for impact_type in WATER_IMPACT_TYPES
    for stat in STATISTICS
]

ENERGY_PROJECTION_COLUMNS = [
    f"Energy Consumption of {n} Billion Prompts (MWh)" for n in [1, 50, 100]
]
CARBON_PROJECTION_COLUMNS = [
    f"Carbon Emissions of {n} Billion Prompts (TonsCO2e)" for n in [1, 50, 100]
]
WATER_PROJECTION_COLUMNS = [
    f"Water Consumption of {n} Billion Prompts (Kiloliter)" for n in [1, 50, 100]
]

# Preserve the row's identity and response scenario in each prepared dataset.
IDENTITY_COLUMNS = ["SnapshotDate", "Model"]
SCENARIO_COLUMNS = ["length", "Query Length"]


def prepare(source: Path, output_dir: Path) -> dict:
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")
    df = pd.read_csv(source, low_memory=False)
    required = (IDENTITY_COLUMNS + PERFORMANCE_COLUMNS + INFRASTRUCTURE_COLUMNS
                + ENERGY_IMPACT_COLUMNS + CARBON_IMPACT_COLUMNS + WATER_IMPACT_COLUMNS
                + ENERGY_PROJECTION_COLUMNS + CARBON_PROJECTION_COLUMNS
                + WATER_PROJECTION_COLUMNS)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Required source columns are missing: " + ", ".join(missing))

    metadata = IDENTITY_COLUMNS + [c for c in SCENARIO_COLUMNS if c in df.columns]
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": str(source.resolve()),
        "source_rows": int(len(df)),
        "source_columns": int(len(df.columns)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "repeated_identity_scenario_rows": int(
            df.duplicated(metadata, keep=False).sum()
        ),
        "identity_and_scenario_columns": metadata,
        "datasets": {},
    }

    workflows = [
        ("performance", PERFORMANCE_COLUMNS),
        ("infrastructure", INFRASTRUCTURE_COLUMNS),
        ("energy", ENERGY_IMPACT_COLUMNS + ENERGY_PROJECTION_COLUMNS),
        ("carbon", CARBON_IMPACT_COLUMNS + CARBON_PROJECTION_COLUMNS),
        ("water", WATER_IMPACT_COLUMNS + WATER_PROJECTION_COLUMNS),
    ]
    for name, features in workflows:
        filename = f"{name}_dataset.csv"
        selected = df[metadata + features].copy()
        conversion_failures = {}
        for column in features:
            original_nonempty = selected[column].notna()
            values = selected[column].astype("string").str.replace(",", "", regex=False)
            selected[column] = pd.to_numeric(values, errors="coerce")
            conversion_failures[column] = int(
                (original_nonempty & selected[column].isna()).sum()
            )
        output_path = output_dir / filename
        selected.to_csv(output_path, index=False)
        summary["datasets"][name] = {
            "file": str(output_path.resolve()),
            "rows": int(len(selected)),
            "columns": list(selected.columns),
            "missing_values_by_column": {
                str(c): int(v) for c, v in selected.isna().sum().items()
            },
            "numeric_conversion_failures": conversion_failures,
        }

    (output_dir / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent / "master_environmental_dataset.csv",
        help="Input CSV (default: master_environmental_dataset.csv beside this script)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "preprocessed_data",
        help="Folder for the two prepared datasets",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

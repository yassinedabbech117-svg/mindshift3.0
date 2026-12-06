# MindShift data preprocessing

Run this first from the MindShift project folder:

```bash
python mindshift_preprocess.py
```

By default, the script reads `master_environmental_dataset.csv` beside itself
and writes five separate datasets into `preprocessed_data/`:

- `performance_dataset.csv`: `SnapshotDate`, `Model`, `length`, `Query Length`,
  and the 11 performance features.
- `infrastructure_dataset.csv`: the same identity/scenario fields and the 9
  infrastructure features.
- `energy_dataset.csv`: impact per request (Mean/Std for Max, Min, Combined)
  plus the 1/50/100 billion prompt energy projections.
- `carbon_dataset.csv`: the corresponding per-request carbon values and
  projections.
- `water_dataset.csv`: per-request total water values (Site & Source), plus
  the water projections.

Energy, carbon, and water are distinct environmental clusters. Their columns
stay in their own CSV and are not added to the performance or infrastructure
CSV.

`length` and `Query Length` are retained as scenario metadata so performance
records remain distinguishable by response length. They are not clustering
features. The script selects exact source columns, converts feature values to
numeric (including removing thousands separators), preserves missing values
rather than filling them with zero, and does not remove rows or collapse
repeated keys. `preprocessing_summary.json` reports the selected columns,
missing values, and numeric-conversion failures for each output.

To choose a different source or output folder:

```bash
python mindshift_preprocess.py --data "C:/path/master_environmental_dataset.csv" --output-dir "C:/path/preprocessed_data"
```

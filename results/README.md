# Results file format (T0.4)

Every number in the report must come from a file in this folder (README §8.3).

## Naming

- One file per result: `results/wp<k>_<name>.csv` (or `.json` for nested data such as a list of selected features).
- `<k>` is the work package (0 to 6), `<name>` is lower-case snake_case: `wp5_classifiers.csv`, `wp4_selected_features.json`.

## CSV format

- UTF-8, comma separator, one header row, no index column.
- Column names in snake_case. Put the unit in the name when there is one: `train_time_s`, `infer_ms_per_image`, `file_size_bytes`.
- Raw numbers only: no `%` sign, no rounding for display (proportions stay in [0, 1]), no thousands separator. Missing value: empty cell.
- Per-image tables are keyed by `image_id`, the row number in `data/metadata.csv`. Do not repeat file paths: only the files made for a manual review need them. Class columns use the exact PlantVillage label, e.g. `Tomato___Early_blight`.
- Cross-validation results: one row per configuration, with `cv_mean` and `cv_std` columns, plus `test` when the test split is used.
- Write files with `src.io_utils.save_results(df, "wp<k>_<name>")`, which applies these rules (`index=False`, 6 significant digits).

## JSON format

- UTF-8, 2-space indent, keys in snake_case. Use it only when a table does not fit (lists of features, nested parameters).

## Figures

- `figures/fig<WP><n>_<name>.png`, 300 dpi, saved with `src.plotting.savefig(fig, "fig<WP><n>_<name>")` after `src.plotting.use_style()` (applied on import).
- English labels, axis units, readable at single-column width (about 3.5 inches wide).

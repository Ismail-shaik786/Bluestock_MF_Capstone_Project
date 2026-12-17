"""Ingest all 10 raw mutual fund CSV datasets and report structure and anomalies."""

from pathlib import Path
import re
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
DATASET_PATTERN = re.compile(r"^\d+-[a-f0-9]+-(\d{2}_.+)\.csv$", re.IGNORECASE)


def discover_raw_datasets(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Return a mapping of logical dataset name (01_... to 10_...) to file path."""
    datasets: dict[str, Path] = {}
    for path in sorted(raw_dir.glob("*.csv")):
        match = DATASET_PATTERN.match(path.name)
        if match:
            datasets[match.group(1)] = path
    return dict(sorted(datasets.items()))


def load_all_datasets(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all 10 provided CSV datasets into a dictionary of DataFrames."""
    paths = discover_raw_datasets(raw_dir)
    if len(paths) != 10:
        raise FileNotFoundError(
            f"Expected 10 provided CSV datasets in {raw_dir}, found {len(paths)}: {list(paths.keys())}"
        )
    return {name: pd.read_csv(path) for name, path in paths.items()}


def detect_anomalies(df: pd.DataFrame) -> list[str]:
    """Inspect a DataFrame for common data quality and schema anomalies."""
    anomalies: list[str] = []

    null_counts = df.isna().sum()
    null_cols = null_counts[null_counts > 0]
    if not null_cols.empty:
        formatted = ", ".join(f"{col}={cnt}" for col, cnt in null_cols.items())
        anomalies.append(f"Missing values: {formatted}")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        anomalies.append(f"Exact duplicate rows: {dup_count}")

    date_like_cols = [
        col
        for col in df.columns
        if any(tok in col.lower() for tok in ("date", "month", "year"))
        and pd.api.types.is_string_dtype(df[col])
    ]
    if date_like_cols:
        anomalies.append(
            f"Date/period columns stored as string/object (need parsing): {', '.join(date_like_cols)}"
        )

    for col in df.select_dtypes(include="number").columns:
        neg_count = int((df[col] < 0).sum())
        if neg_count > 0:
            anomalies.append(f"Negative values in '{col}': {neg_count} rows (min={df[col].min()})")

    for col in df.select_dtypes(include="string").columns:
        stripped = df[col].dropna().astype(str)
        ws_count = int((stripped != stripped.str.strip()).sum())
        if ws_count > 0:
            anomalies.append(f"Leading/trailing whitespace in '{col}': {ws_count} rows")

    return anomalies


def main() -> None:
    """Load all 10 datasets and print shape, dtypes, head, and anomalies for each."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    paths = discover_raw_datasets()
    datasets = load_all_datasets()

    for name, df in datasets.items():
        print("=" * 80)
        print(f"DATASET: {name}  ({paths[name].name})")
        print(f"Shape: {df.shape}")
        print("\nDtypes:")
        print(df.dtypes)
        print("\nHead (5 rows):")
        print(df.head())

        anomalies = detect_anomalies(df)
        print("\nAnomalies / Observations:")
        if anomalies:
            for item in anomalies:
                print(f"  - {item}")
        else:
            print("  - None detected in basic checks")
        print()


if __name__ == "__main__":
    main()

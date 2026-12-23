
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ufc_fighters.csv"
)


def load_data(file_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load UFC fighter statistics from CSV."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


def inspect_data(df: pd.DataFrame) -> None:
    """Print an overview of the dataset."""

    print("\n" + "=" * 50)
    print("UFC FIGHTER DATASET OVERVIEW")
    print("=" * 50)

    print(f"\nNumber of fighters: {df.shape[0]}")
    print(f"Number of features: {df.shape[1]}")

    print("\nColumn names:")
    for column in df.columns:
        print(f"- {column}")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDataset preview:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nStatistical overview:")
    print(df.describe(include="all").T)

    print("\n" + "=" * 50)

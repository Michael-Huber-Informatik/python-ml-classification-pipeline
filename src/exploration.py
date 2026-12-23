
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_PATH = PROJECT_ROOT / "outputs" / "figures"


def analyze_data(df: pd.DataFrame) -> None:
    """Perform an initial exploratory analysis."""

    print("\n" + "=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print(f"\nDataset shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    # Numeric features
    numeric_df = df.select_dtypes(include="number")

    print("\nNumeric features:")
    print(numeric_df.columns.tolist())

    # Create output directory
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    # Correlation matrix
    plt.figure(figsize=(14, 10))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        center=0,
        annot=False
    )

    plt.title("UFC Fighter Feature Correlation")
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / "correlation_matrix.png",
        dpi=300
    )

    plt.close()

    print("Saved correlation matrix.")

    # Feature distributions
    numeric_df.hist(
        figsize=(16, 12),
        bins=25
    )

    plt.suptitle("UFC Fighter Feature Distributions")
    plt.tight_layout()

    plt.savefig(
        FIGURES_PATH / "feature_distributions.png",
        dpi=300
    )

    plt.close()

    print("Saved feature distributions.")

    print("\nEDA completed.")

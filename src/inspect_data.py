
from pathlib import Path
import pandas as pd

# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run python src/download_data.py first."
        )

    df = pd.read_csv(DATA_PATH)

    return df


def inspect_dataset(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nDataset information:")
    df.info()

    print("\nNumerical statistics:")
    print(df.describe())

    print("\nCategorical statistics:")
    print(df.describe(include="object"))

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nTarget distribution:")
    print(df["Churn"].value_counts())

    print("\nTarget distribution (%):")
    print(df["Churn"].value_counts(normalize=True) * 100)


if __name__ == "__main__":

    data = load_dataset()

    inspect_dataset(data)

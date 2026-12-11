
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

DATA_URLS = [
    (
        "IBM",
        "https://raw.githubusercontent.com/IBM/"
        "telco-customer-churn-on-icp4d/master/"
        "data/Telco-Customer-Churn.csv",
    ),
    (
        "Hugging Face backup",
        "https://huggingface.co/datasets/"
        "labatt28/telco-customer-churn-raw/resolve/main/"
        "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    ),
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def validate_dataset(path):
    df = pd.read_csv(path)

    required_columns = {
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Downloaded file does not have the expected columns.")

    if len(df) != 7043 or len(df.columns) != 21:
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}. "
            "Expected (7043, 21)."
        )

    if not set(df["Churn"].dropna().unique()).issubset({"Yes", "No"}):
        raise ValueError("Unexpected values found in Churn column.")

    return df


def download_dataset():
    if DATA_PATH.exists():
        try:
            validate_dataset(DATA_PATH)
            print("A valid dataset already exists.")
            print(f"Location: {DATA_PATH}")
            return
        except Exception:
            print("Existing file is invalid. Downloading a fresh copy.")
            DATA_PATH.unlink()

    for source_name, url in DATA_URLS:
        temporary_path = DATA_PATH.with_suffix(".tmp")

        try:
            print(f"\nTrying download from {source_name}...")
            urlretrieve(url, temporary_path)

            validate_dataset(temporary_path)

            temporary_path.replace(DATA_PATH)

            print("\nDownload successful!")
            print(f"Source: {source_name}")
            print(f"Saved to: {DATA_PATH}")
            print(f"File size: {DATA_PATH.stat().st_size:,} bytes")
            return

        except Exception as error:
            print(f"{source_name} failed: {error}")

            if temporary_path.exists():
                temporary_path.unlink()

    raise RuntimeError(
        "All download sources failed. "
        "Try downloading one of the links manually."
    )


if __name__ == "__main__":
    download_dataset()

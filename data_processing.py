"""Load the original CSV and validate it before training."""
from io import BytesIO
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from config import CSV, FEATURES, SOURCE, TARGET, TYPES


def download_csv(path=CSV):
    """Only download when the local dataset is missing."""
    try:
        with urlopen(SOURCE, timeout=30) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                data = archive.read("ai4i2020.csv")
    except (OSError, BadZipFile, KeyError) as error:
        raise RuntimeError(
            f"UCI download failed. Extract ai4i2020.csv from {SOURCE} into {path.parent}."
        ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def validate_data(df):
    required = ["UDI", "Product ID", *FEATURES, TARGET]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df.isna().any().any():
        raise ValueError("Missing values detected. Restore the original UCI CSV.")
    if df.duplicated().any() or df["UDI"].duplicated().any():
        raise ValueError("Duplicate row or record ID detected.")
    if not df["Type"].isin(TYPES).all():
        raise ValueError("Product type must be L, M or H.")
    if set(df[TARGET]) != {0, 1}:
        raise ValueError("Machine failure must contain both binary classes.")
    for column in ["UDI", *FEATURES[1:]]:
        values = df[column]
        if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
            raise ValueError(f"Invalid numeric values in {column}.")
        if (values < 0).any() or (column in FEATURES[1:4] and (values == 0).any()):
            raise ValueError(f"Invalid operating values in {column}.")
        if column in ("UDI", FEATURES[3], FEATURES[5]) and (values % 1 != 0).any():
            raise ValueError(f"Expected whole numbers in {column}.")


def load_data(path=CSV):
    if not path.exists():
        download_csv(path)
    df = pd.read_csv(path)
    validate_data(df)
    return df

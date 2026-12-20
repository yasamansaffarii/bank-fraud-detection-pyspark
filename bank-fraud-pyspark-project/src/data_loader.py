import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

def download_dataset(data_id=1597):
    """Download the anonymized credit-card fraud dataset from OpenML."""
    print(f"Downloading OpenML dataset {data_id} ...")
    dataset = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    pdf = dataset.data.copy()
    pdf["Class"] = pd.Series(dataset.target, index=pdf.index)

    for column in pdf.columns:
        pdf[column] = pd.to_numeric(pdf[column], errors="coerce")

    pdf = pdf.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    pdf["Class"] = pdf["Class"].astype(int)

    if set(pdf["Class"].unique()) != {0, 1}:
        raise ValueError("Expected binary target labels 0 and 1.")
    print(f"Downloaded {len(pdf):,} rows and {len(pdf.columns)} columns.")
    print("Class distribution:")
    print(pdf["Class"].value_counts().sort_index())
    return pdf

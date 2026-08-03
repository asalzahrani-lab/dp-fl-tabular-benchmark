"""Diabetes 130-US-Hospitals loader (UCI ML Repository, id 296).

Implements the preprocessing of Section 4.1: one encounter per patient,
expired and hospice discharges dropped, 30-day readmission target,
missing values as a dedicated category, one-hot categoricals. The
`medical_specialty` column is returned separately as the federation
partition key (clients split by specialty) and is not a model feature.

Input: path to `diabetic_data.csv` from the UCI archive. Feature
dimensionality depends on the category-frequency floor `min_cat_frac`
(default chosen to yield d ~= 101 as reported in Table 4)."""
import numpy as np
import pandas as pd

EXPIRED_HOSPICE = {11, 13, 14, 19, 20, 21}
DROP_COLS = ["encounter_id", "patient_nbr", "readmitted",
             "weight", "payer_code", "medical_specialty"]

def load(path, min_cat_frac=0.01):
    df = pd.read_csv(path)
    df = df.sort_values("encounter_id").drop_duplicates(
        "patient_nbr", keep="first")
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_HOSPICE)]
    y = (df["readmitted"] == "<30").astype(np.int8).to_numpy()
    groups = df["medical_specialty"].replace("?", "Missing").to_numpy()
    X = df.drop(columns=DROP_COLS).replace("?", "Missing")
    for c in ["admission_type_id", "discharge_disposition_id",
              "admission_source_id"]:
        X[c] = X[c].astype(str)
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    frames = [X[num].astype(np.float32)]
    n = len(X)
    for c in cat:
        vc = X[c].value_counts()
        keep = vc[vc >= min_cat_frac * n].index
        col = X[c].where(X[c].isin(keep), "Other")
        frames.append(pd.get_dummies(col, prefix=c, dtype=np.float32))
    Xn = pd.concat(frames, axis=1)
    print(f"[130-US] rows={n}  d={Xn.shape[1]}  prevalence={y.mean():.3f}")
    return Xn.to_numpy(np.float32), y, groups, list(Xn.columns)

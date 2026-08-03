"""CDC BRFSS Diabetes loader.

Implements the preprocessing of Section 4.1: the 2015 BRFSS
health-indicators extract with the three-level diabetes label
(`diabetes_012_health_indicators_BRFSS2015.csv`, 21 features) is
binarized to any-diabetes-versus-none and stratified-subsampled to
n_total = 60,000 (so the 80/20 split gives the 48,000 training records
of Table 4; full-population prevalence 0.157)."""
import numpy as np
import pandas as pd

def load(path, n_total=60_000, subsample_seed=0):
    df = pd.read_csv(path)
    y_all = (df["Diabetes_012"] > 0).astype(np.int8).to_numpy()
    X_all = df.drop(columns=["Diabetes_012"]).to_numpy(np.float32)
    rng = np.random.default_rng(subsample_seed)
    pos, neg = np.where(y_all == 1)[0], np.where(y_all == 0)[0]
    n_pos = round(n_total * y_all.mean())
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, n_total - n_pos, replace=False)])
    rng.shuffle(idx)
    X, y = X_all[idx], y_all[idx]
    print(f"[BRFSS] rows={len(y)}  d={X.shape[1]}  prevalence={y.mean():.3f}")
    return X, y, None, list(df.columns.drop("Diabetes_012"))

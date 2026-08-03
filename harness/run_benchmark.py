"""Config-driven benchmark runner for the paper's main experiments.

Implements the protocol of Sections 3.4-3.5 and 4.1-4.3: per-seed
stratified 80/20 split, training-set-only standardization, frozen client
partitions, per-(eps, q, T) noise calibrated by bisection on the PLD
accountant, symmetric per-budget tuning (mode "tune") or the recorded
selected configurations of Table 5 (mode "selected"), and the metric set
of Section 4.3 logged per seed to CSV.

Usage:
    python run_benchmark.py --config configs/table6_7_main.json \
        --dataset synthetic [--out results_main.csv]

Real corpora require the data files described in data/README.md.
"""
import argparse, csv, json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "revision_2026", "scripts"))
from dp_learners import (gen_synthetic, fit_dp_boosting, fit_dp_sgd)
from accounting import calibrate_z
from partitions import by_specialty, simulated
from evaluate import all_metrics

def load_dataset(name, cfg, seed):
    d = cfg["datasets"][name]
    if name == "synthetic":
        X, y = gen_synthetic(d["n_total"], seed)
        groups = None
    elif name == "diabetes130":
        from data.load_diabetes130 import load
        X, y, groups, _ = load(d["path"], d.get("min_cat_frac", 0.01))
    elif name == "brfss":
        from data.load_brfss import load
        X, y, groups, _ = load(d["path"], d.get("n_total", 60_000))
    else:
        raise ValueError(name)
    return X, y, groups, d

def split_standardize(X, y, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    te = np.concatenate([pos[:round(0.2 * len(pos))],
                         neg[:round(0.2 * len(neg))]])
    tr = np.setdiff1d(np.arange(len(y)), te)
    mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    return Z, tr, te

def make_parts(name, dcfg, y, groups, tr):
    if dcfg["partition"] == "specialty":
        return by_specialty(groups, tr, dcfg.get("specialty_min_count", 2000))
    return simulated(y, tr, dcfg.get("K", 5), dcfg.get("alpha", 0.5))

def train_model(model, mcfg, Xp, yp, Xtr, ytr, eps, T):
    if model == "boosting":
        z = calibrate_z(eps, mcfg["q"], T)
        f = fit_dp_boosting(Xp, yp, eps=eps, T=T, depth=mcfg["depth"],
                            eta=mcfg["lr"], q=mcfg["q"], lam=mcfg["lam"],
                            z_override=z, seed=SEED)
    else:
        z = calibrate_z(eps, mcfg["q"], mcfg["steps"])
        f = fit_dp_sgd(Xtr, ytr, model=("logistic" if model == "logistic"
                                        else "mlp"),
                       eps=eps, T=mcfg["steps"], q=mcfg["q"], C=mcfg["C"],
                       lr=mcfg["lr"], width=mcfg.get("width", 16),
                       z_override=z, seed=SEED)
    return f, z

def tune_T(mcfg, Xp, yp, Xtr, ytr, ytrue_va, Xva, eps):
    """Per-budget selection of the boosting round count on a validation
    split (Section 4.2); DP-SGD hyperparameters use recorded values."""
    best, bestT = -1.0, None
    for T in mcfg["T_grid"]:
        f, _ = train_model("boosting", mcfg, Xp, yp, Xtr, ytr, eps, T)
        a = all_metrics(ytrue_va, f(Xva))["auc"]
        if a > best:
            best, bestT = a, T
    return bestT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default=None, choices=[None, "selected", "tune"])
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    mode = a.mode or cfg.get("mode", "selected")
    out = a.out or cfg.get("out", "results.csv").replace(
        ".csv", f"_{a.dataset}.csv")
    rows, t0 = [], time.time()
    global SEED
    for SEED in cfg["seeds"]:
        X, y, groups, dcfg = load_dataset(a.dataset, cfg, SEED)
        Z, tr, te = split_standardize(X, y, SEED)
        parts_idx = make_parts(a.dataset, dcfg, y, groups, tr)
        Xp = [Z[ix] for ix in parts_idx]; yp = [y[ix] for ix in parts_idx]
        Xtr, ytr, Xte, yte = Z[tr], y[tr], Z[te], y[te]
        for eps in cfg["eps_grid"]:
            for model, mcfg in cfg["models"].items():
                if model == "boosting":
                    if mode == "selected":
                        T = dcfg["T_selected"][str(eps)]
                    else:
                        n_va = round(0.2 * len(tr))
                        va, tr2 = tr[:n_va], tr[n_va:]
                        p2 = make_parts(a.dataset, dcfg, y, groups, tr2)
                        T = tune_T(mcfg, [Z[i] for i in p2],
                                   [y[i] for i in p2], Z[tr2], y[tr2],
                                   y[va], Z[va], eps)
                    f, z = train_model(model, mcfg, Xp, yp, Xtr, ytr, eps, T)
                    extra = {"T": T}
                else:
                    f, z = train_model(model, mcfg, Xp, yp, Xtr, ytr, eps, 0)
                    extra = {"T": mcfg["steps"]}
                m = all_metrics(yte, f(Xte))
                rows.append(dict(dataset=a.dataset, model=model, eps=eps,
                                 seed=SEED, z=round(z, 4), **extra,
                                 **{k: round(v, 4) for k, v in m.items()}))
                print(f"seed {SEED} eps {eps} {model:<9} "
                      f"AUC {m['auc']:.4f}  [{time.time()-t0:.0f}s]",
                      flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print("wrote", out)

if __name__ == "__main__":
    main()

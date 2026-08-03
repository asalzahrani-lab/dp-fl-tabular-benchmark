"""Regenerate Figures 2 and 3 from benchmark result CSVs.

    python plots.py --figure 2 --results results_main_diabetes130.csv \
        results_main_brfss.csv results_main_synthetic.csv
    python plots.py --figure 3 --results results_fig3_brfss.csv
"""
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"boosting": "#D55E00", "logistic": "#009E73", "mlp": "#0072B2"}
L = {"boosting": "DP Boosting (per-\u03b5)", "logistic": "DP-SGD Logistic",
     "mlp": "DP-SGD MLP"}

def agg(rows, model, eps):
    v = [float(r["auc"]) for r in rows
         if r["model"] == model and float(r["eps"]) == eps]
    return np.mean(v), np.std(v)

def fig2(files):
    fig, ax = plt.subplots(1, len(files), figsize=(4.4 * len(files), 3.9))
    ax = np.atleast_1d(ax)
    for j, f in enumerate(files):
        rows = list(csv.DictReader(open(f)))
        eps = sorted({float(r["eps"]) for r in rows})
        for m in ("boosting", "logistic", "mlp"):
            mu, sd = zip(*[agg(rows, m, e) for e in eps])
            ax[j].errorbar(eps, mu, yerr=sd, marker="o", capsize=3,
                           color=C[m], label=L[m])
        ax[j].set_xscale("log"); ax[j].set_xticks(eps)
        ax[j].set_xticklabels([f"{e:g}" for e in eps])
        ax[j].set_xlabel("Privacy budget \u03b5 (\u03b4 = 10\u207b\u2075)")
        ax[j].set_title(rows[0]["dataset"])
    ax[0].set_ylabel("Test AUC"); ax[0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig("figure2_from_harness.png", dpi=300)
    print("figure2_from_harness.png")

def fig3(f):
    rows = list(csv.DictReader(open(f)))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for panel, model in ((0, "boosting"), (1, "mlp")):
        Ts = sorted({int(r["T"]) for r in rows if r["model"] == model})
        mu, sd = zip(*[(np.mean(v), np.std(v)) for v in
                       ([[float(r["auc"]) for r in rows
                          if r["model"] == model and int(r["T"]) == T]
                         for T in Ts])])
        ax[panel].errorbar(Ts, mu, yerr=sd, capsize=3, color=C[model],
                           marker="s" if model == "boosting" else "o")
        ax[panel].set_xlabel(("Boosting rounds  T" if model == "boosting"
                              else "DP-SGD steps  T"))
    ax[0].set_ylabel("Test AUC")
    fig.tight_layout(); fig.savefig("figure3_from_harness.png", dpi=300)
    print("figure3_from_harness.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", type=int, required=True)
    ap.add_argument("--results", nargs="+", required=True)
    a = ap.parse_args()
    fig2(a.results) if a.figure == 2 else fig3(a.results[0])

"""
Membership-inference experiment (Reviewer 1 Comment 2; Reviewer 3 Comment 2).

Empirically supports Lemma 1's security implication: OFF-PATH privatization
(noise on the interpretation channel only) leaves the predictor unprotected,
so attack success is invariant to the nominal budget eps; ON-PATH DP
(noise on the prediction path) drives attack success toward chance as eps
tightens. Also quantifies leakage for the three model classes (R3.2).

Attack: Yeom loss-threshold (membership score = -loss on the queried point);
we report attack AUC and max advantage (TPR - FPR), mean +- SD over seeds.

Conditions
  boost_offpath : non-private boosting predictor; budget nominally spent on
                  the importance vector only (Sec. 5.1 setting).
  boost_onpath  : DP federated boosting (Sec. 3.4), z per (eps, q, T).
  dpsgd_logistic, dpsgd_mlp : Sec. 3.5 baselines.

Usage
  python3 mia_experiment.py --smoke     # 3 seeds, eps {0.5, 8}, synthetic
  python3 mia_experiment.py             # 10 seeds, eps {0.5, 2, 8}
Real corpora: replace `make_data` with the harness loaders (BRFSS /
130-US-Hospitals) keeping the member/non-member protocol identical:
members are a random n_eval-subset of the training set; non-members are
n_eval held-out records never used in training.
"""
import argparse, csv, time
import numpy as np
from dp_learners import (gen_synthetic, dirichlet_partition, fit_dp_boosting,
                         fit_dp_sgd, mia_loss_threshold, auc_rank)

# Paper defaults (synthetic column of Tables 4-5)
N_TRAIN, N_EVAL, K, ALPHA = 4800, 1200, 5, 0.5
BOOST = dict(T=75, depth=5, eta=0.4, q=0.05, lam=1.0)
# Off-path predictor = the non-private boosting configuration a practitioner
# would deploy (tuned for accuracy, no subsampling, no leaf noise); the
# budget is nominally spent on the released importance vector only (Sec 5.1).
BOOST_OFFPATH = dict(T=300, depth=7, eta=0.4, q=1.0, lam=0.1)
LOGIT = dict(model="logistic", T=800, q=0.02, C=3.0, lr=2.0)
MLP   = dict(model="mlp", T=800, q=0.02, C=3.0, lr=3.0, width=16)

def make_data(seed):
    X, y = gen_synthetic(N_TRAIN + 2 * N_EVAL, seed)
    Xtr, ytr = X[:N_TRAIN], y[:N_TRAIN]
    Xte, yte = X[N_TRAIN:N_TRAIN + N_EVAL], y[N_TRAIN:N_TRAIN + N_EVAL]
    Xnm, ynm = X[N_TRAIN + N_EVAL:], y[N_TRAIN + N_EVAL:]   # non-members
    return Xtr, ytr, Xte, yte, Xnm, ynm

def run(eps_grid, seeds, out_csv):
    rows, t0 = [], time.time()
    for seed in seeds:
        Xtr, ytr, Xte, yte, Xnm, ynm = make_data(seed)
        rng = np.random.default_rng(10_000 + seed)
        mem = rng.choice(N_TRAIN, size=N_EVAL, replace=False)
        parts = dirichlet_partition(ytr, K, ALPHA, seed)
        Xp = [Xtr[ix] for ix in parts]; yp = [ytr[ix] for ix in parts]

        conds = {}
        conds["boost_offpath"] = fit_dp_boosting(
            Xp, yp, eps=np.inf, noise=False, seed=seed, **BOOST_OFFPATH)
        for e in eps_grid:
            conds[f"boost_onpath|{e}"] = fit_dp_boosting(
                Xp, yp, eps=e, seed=seed, **BOOST)
            conds[f"dpsgd_logistic|{e}"] = fit_dp_sgd(
                Xtr, ytr, eps=e, seed=seed, **LOGIT)
            conds[f"dpsgd_mlp|{e}"] = fit_dp_sgd(
                Xtr, ytr, eps=e, seed=seed, **MLP)

        for name, f in conds.items():
            model, eps = (name.split("|") + ["nominal"])[:2]
            a_att, adv = mia_loss_threshold(f, Xtr[mem], ytr[mem], Xnm, ynm)
            rows.append(dict(model=model, epsilon=eps, seed=seed,
                             attack_auc=round(a_att, 4),
                             attack_adv=round(adv, 4),
                             test_auc=round(auc_rank(yte, f(Xte)), 4),
                             z=round(getattr(f, "z", 0.0), 4)))
            print(f"  seed {seed} {name:<22} attackAUC {a_att:.3f} "
                  f"adv {adv:.3f} testAUC {rows[-1]['test_auc']:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    # summary: mean +- sd
    print("\nmodel                 eps      attackAUC        advantage")
    keyf = lambda r: (r["model"], r["epsilon"])
    for k in sorted({keyf(r) for r in rows}):
        g = [r for r in rows if keyf(r) == k]
        aa = np.array([r["attack_auc"] for r in g])
        ad = np.array([r["attack_adv"] for r in g])
        print(f"{k[0]:<20} {k[1]:>5}   {aa.mean():.3f} +- {aa.std():.3f}"
              f"   {ad.mean():.3f} +- {ad.std():.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="mia_results.csv")
    a = ap.parse_args()
    if a.smoke:
        run([0.5, 8.0], seeds=range(3), out_csv="mia_smoke.csv")
    else:
        run([0.5, 2.0, 8.0], seeds=range(10), out_csv=a.out)

"""
Heterogeneity ablations (Reviewer 1 Comment 5; Reviewer 3 Comment 3).

Design note (important for the response letter). Under the paper's
aggregation model -- full client participation, secure aggregation, and
record-level Poisson sampling -- the per-round sufficient statistics are
sums over a record-level Poisson sample of the POOLED data, so they are
invariant to how records are partitioned across clients. Label-skew
Dirichlet(alpha), client count K, and client-size imbalance therefore
cannot affect any of the three learners in that regime (verified by the
`invariance` block below). Heterogeneity bites exactly when participation
is PARTIAL: if only a Poisson-rho subset of clients responds each round,
per-round sums are drawn from a skewed subset of the population.
Accounting stays valid because client-Poisson(rho) x record-Poisson(q)
composes to record-level Poisson at q_eff = rho * q; z is recalibrated
per (eps, q_eff, T), so the privacy budget is held fixed while the
statistical effect of heterogeneity is isolated.

Sweeps (one factor at a time around the base config
alpha=0.5, K=5, zipf=0, rho=1.0, shift=0):
  A. invariance check .... alpha in {0.1, 10}, full participation
  B. alpha x rho ......... alpha in {0.1, 0.5, 10} x rho in {1.0, 0.5, 0.25}
  C. client count ........ K in {5, 10, 20} at rho = 0.5
  D. size imbalance ...... zipf in {0, 1.5} at rho = 0.5
  E. feature shift ....... gamma in {0, 0.6, 1.2} (per-client covariate
                           mean shift; affects the pooled task itself)
Each cell: 3 learners x eps in {0.5, 2, 8} x seeds. Boosting T = 75
(synthetic per-eps optimum); DP-SGD configs as in Table 5.

Usage:  python3 heterogeneity_sweep.py --smoke   (2 seeds, eps {0.5, 8})
        python3 heterogeneity_sweep.py           (10 seeds, full grid)
Real corpora: swap `build_clients` for harness loaders (BRFSS quantile
partition / 130-US by specialty); everything else is unchanged.
"""
import argparse, csv, time
import numpy as np
from dp_learners import (gen_synthetic, dirichlet_partition, fit_dp_boosting,
                         fit_dp_sgd, auc_rank, calibrate_z)

N_TRAIN, N_TEST = 4800, 1200
BOOST = dict(T=75, depth=5, eta=0.4, lam=1.0)
LOGIT = dict(model="logistic", T=800, C=3.0, lr=2.0)
MLP   = dict(model="mlp", T=800, C=3.0, lr=3.0, width=16)
Q_BOOST, Q_SGD = 0.05, 0.02

def build_clients(seed, K, alpha, zipf, shift):
    """Return client shards + pooled test set."""
    if shift == 0.0:
        X, y = gen_synthetic(N_TRAIN + N_TEST, seed)
        Xtr, ytr = X[:N_TRAIN], y[:N_TRAIN]
        Xte, yte = X[N_TRAIN:], y[N_TRAIN:]
        parts = dirichlet_partition(ytr, K, alpha, seed, size_zipf=zipf)
        Xp = [Xtr[ix] for ix in parts]; yp = [ytr[ix] for ix in parts]
    else:                       # per-client covariate shift, same concept
        rng = np.random.default_rng(seed)
        n_k = N_TRAIN // K
        Xp, yp = [], []
        for k in range(K):
            sv = rng.standard_normal(15)
            Xk, yk = gen_synthetic(n_k, seed * 1000 + k,
                                   feature_shift=shift, shift_vec=sv)
            Xp.append(Xk); yp.append(yk)
        Xte, yte = gen_synthetic(N_TEST, seed + 777)   # unshifted reference
    return Xp, yp, Xte, yte

def fit_all(Xp, yp, eps, rho, seed):
    """Train the three learners under participation rate rho at fixed eps."""
    out = {}
    q_eff_b = rho * Q_BOOST
    zb = calibrate_z(eps, q_eff_b, BOOST["T"])
    out["boosting"] = fit_dp_boosting(
        Xp, yp, eps=eps, q=q_eff_b, z_override=zb, seed=seed,
        **BOOST) if rho == 1.0 else _boost_partial(Xp, yp, eps, rho, zb, seed)
    Xall = np.concatenate(Xp); yall = np.concatenate(yp)
    q_eff_s = rho * Q_SGD
    zs = calibrate_z(eps, q_eff_s, LOGIT["T"])
    out["logistic"] = _sgd_partial(Xp, yp, eps, rho, zs, seed, LOGIT) \
        if rho < 1.0 else fit_dp_sgd(Xall, yall, eps=eps, q=Q_SGD,
                                     z_override=zs, seed=seed, **LOGIT)
    zm = calibrate_z(eps, q_eff_s, MLP["T"])
    out["mlp"] = _sgd_partial(Xp, yp, eps, rho, zm, seed, MLP) \
        if rho < 1.0 else fit_dp_sgd(Xall, yall, eps=eps, q=Q_SGD,
                                     z_override=zm, seed=seed, **MLP)
    return out

def _boost_partial(Xp, yp, eps, rho, z, seed):
    """Boosting with client-Poisson(rho) participation each round: realized
    by masking whole clients before the record-level Poisson(q) draw."""
    rng = np.random.default_rng(20_000 + seed)
    masks = [rng.random(len(Xp)) < rho for _ in range(BOOST["T"])]
    Xv = [x for x in Xp]; yv = [y for y in yp]
    # implement via wrapper: zero-weight non-participating clients per round
    return _boost_rounds(Xv, yv, eps, z, seed, masks)

def _boost_rounds(Xp, yp, eps, z, seed, masks):
    from dp_learners import RandomTree, sigmoid
    rng = np.random.default_rng(seed)
    d_feat = Xp[0].shape[1]; sigma_s = float(np.sqrt(1 + 0.25**2))
    n_leaves = 2 ** BOOST["depth"]; prev = np.log(0.30/0.70)
    F = [np.full(len(y), prev) for y in yp]
    trees, vals = [], []
    for t in range(BOOST["T"]):
        tree = RandomTree(d_feat, BOOST["depth"], rng)
        Sg = np.zeros(n_leaves); Sh = np.zeros(n_leaves)
        for k, (Xk, yk, Fk) in enumerate(zip(Xp, yp, F)):
            if not masks[t][k]:
                continue
            m = rng.random(len(yk)) < Q_BOOST
            if not m.any():
                continue
            li = tree.leaf_index(Xk[m]); p = sigmoid(Fk[m])
            g = p - yk[m]; h = np.clip(p*(1-p), 0, 0.25)
            Sg += np.bincount(li, weights=g, minlength=n_leaves)
            Sh += np.bincount(li, weights=h, minlength=n_leaves)
        Sg += rng.normal(0, z*sigma_s, n_leaves)
        Sh += rng.normal(0, z*sigma_s, n_leaves)
        v = -BOOST["eta"] * Sg / (np.maximum(Sh, 0) + BOOST["lam"])
        trees.append(tree); vals.append(v)
        for k, Xk in enumerate(Xp):
            F[k] += v[tree.leaf_index(Xk)]
    def predict(Xq):
        Fq = np.full(len(Xq), prev)
        for tr, v in zip(trees, vals):
            Fq += v[tr.leaf_index(Xq)]
        return sigmoid(Fq)
    predict.z = z
    return predict

def _sgd_partial(Xp, yp, eps, rho, z, seed, cfg):
    """DP-SGD with client-Poisson(rho): per step, participating clients'
    records enter the record-level Poisson(q) draw. Equivalent to pooled
    DP-SGD on a per-step client-masked union."""
    rng = np.random.default_rng(30_000 + seed)
    sizes = [len(y) for y in yp]
    Xall = np.concatenate(Xp); yall = np.concatenate(yp)
    owner = np.repeat(np.arange(len(yp)), sizes)
    cmask = (rng.random((cfg["T"], len(yp))) < rho)
    keep = cmask[:, owner]                       # T x n participation
    # wrap fit_dp_sgd by pre-masking via rejection inside the Poisson draw:
    return _sgd_masked(Xall, yall, keep, eps, z, seed, cfg)

def _sgd_masked(X, y, keep, eps, z, seed, cfg):
    from dp_learners import sigmoid, _init_mlp
    rng = np.random.default_rng(seed)
    n, d = X.shape; B = Q_SGD * n               # fixed expected batch
    if cfg["model"] == "logistic":
        w = np.zeros(d); b = 0.0
        for t in range(cfg["T"]):
            m = (rng.random(n) < Q_SGD) & keep[t]
            if m.any():
                Xm, ym = X[m], y[m]
                r = sigmoid(Xm @ w + b) - ym
                G = np.concatenate([r[:, None]*Xm, r[:, None]], axis=1)
                nr = np.linalg.norm(G, axis=1, keepdims=True)
                G *= np.minimum(1.0, cfg["C"]/np.maximum(nr, 1e-12))
                s = G.sum(0)
            else:
                s = np.zeros(d+1)
            s += rng.normal(0, z*cfg["C"], d+1)
            w -= cfg["lr"]*s[:d]/B; b -= cfg["lr"]*s[d]/B
        f = lambda Xq: sigmoid(Xq @ w + b); f.z = z
        return f
    W1, b1, W2, b2 = _init_mlp(d, cfg["width"], rng)
    for t in range(cfg["T"]):
        m = (rng.random(n) < Q_SGD) & keep[t]
        if m.any():
            Xm, ym = X[m], y[m]
            H = Xm @ W1 + b1; A = np.maximum(H, 0)
            p = sigmoid((A @ W2 + b2).ravel()); dz = (p-ym)[:, None]
            gW2 = A[:, :, None]*dz[:, None, :]; gb2 = dz
            dH = (dz * W2.T) * (H > 0)
            gW1 = Xm[:, :, None]*dH[:, None, :]; gb1 = dH
            flat = np.concatenate([gW1.reshape(len(Xm), -1), gb1,
                                   gW2.reshape(len(Xm), -1), gb2], axis=1)
            nr = np.linalg.norm(flat, axis=1, keepdims=True)
            flat *= np.minimum(1.0, cfg["C"]/np.maximum(nr, 1e-12))
            s = flat.sum(0)
        else:
            s = np.zeros(d*cfg["width"] + 2*cfg["width"] + 1)
        s += rng.normal(0, z*cfg["C"], s.shape); s /= B
        o = 0; w_ = cfg["width"]
        W1 -= cfg["lr"]*s[o:o+d*w_].reshape(d, w_); o += d*w_
        b1 -= cfg["lr"]*s[o:o+w_]; o += w_
        W2 -= cfg["lr"]*s[o:o+w_].reshape(w_, 1); o += w_
        b2 -= cfg["lr"]*s[o:o+1]
    f = lambda Xq: sigmoid((np.maximum(Xq @ W1 + b1, 0) @ W2 + b2).ravel())
    f.z = z
    return f

def cells():
    B = dict(alpha=0.5, K=5, zipf=0.0, rho=1.0, shift=0.0)
    out = []
    for a in (0.1, 10.0):                                  # A invariance
        out.append(("A_invariance", {**B, "alpha": a}))
    for a in (0.1, 0.5, 10.0):                             # B alpha x rho
        for r in (1.0, 0.5, 0.25):
            out.append(("B_alpha_rho", {**B, "alpha": a, "rho": r}))
    for k in (5, 10, 20):                                  # C client count
        out.append(("C_clients", {**B, "K": k, "rho": 0.5}))
    for zp in (0.0, 1.5):                                  # D imbalance
        out.append(("D_imbalance", {**B, "zipf": zp, "rho": 0.5}))
    for g in (0.0, 0.6, 1.2):                              # E feature shift
        out.append(("E_shift", {**B, "shift": g}))
    return out

def main(seeds, eps_grid, out_csv):
    rows, t0 = [], time.time()
    for block, cfg in cells():
        for seed in seeds:
            Xp, yp, Xte, yte = build_clients(seed, cfg["K"], cfg["alpha"],
                                             cfg["zipf"], cfg["shift"])
            for e in eps_grid:
                fits = fit_all(Xp, yp, e, cfg["rho"], seed)
                for m, f in fits.items():
                    rows.append(dict(block=block, model=m, epsilon=e,
                                     seed=seed, auc=round(auc_rank(
                                         yte, f(Xte)), 4), **cfg))
        done = {r for r, _ in cells()}.index if False else None
        print(f"[{block}] {cfg}  ({time.time()-t0:.0f}s)", flush=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out_csv}  rows={len(rows)}  {time.time()-t0:.0f}s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="hetero_results.csv")
    a = ap.parse_args()
    if a.smoke:
        main(range(2), [0.5, 8.0], "hetero_smoke.csv")
    else:
        main(range(10), [0.5, 2.0, 8.0], a.out)

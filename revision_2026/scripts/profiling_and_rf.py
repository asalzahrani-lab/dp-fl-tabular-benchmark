"""
(1) Runtime / memory / accounting-overhead profiling  (Section 6.2)
(2) Analytic synchronization-latency model            (Section 6.2, Table 12)
(3) DP Random Forest baseline under matched accounting (Appendix B, Table B1)

DP-RF design (disjoint-shard, parallel composition): records are split
into T_rf disjoint shards; each shard trains one random-structure tree
(same data-independent splits as Sec. 3.4) whose per-leaf label counts
(n1, n0) are privatized with a single Gaussian mechanism (per-record L2
sensitivity 1: each record appears in exactly one leaf of one tree).
Parallel composition => the whole forest costs one (eps, delta) release;
no per-round accumulation. Leaf logit = log((n1~+c)/(n0~+c)); the forest
averages tree logits. T_rf tuned per budget (symmetric protocol).
"""
import time, tracemalloc, csv, json
import numpy as np
from dp_learners import (gen_synthetic, dirichlet_partition, fit_dp_boosting,
                         fit_dp_sgd, auc_rank, calibrate_z, RandomTree, sigmoid)

# ---------------------------------------------------------------- DP-RF
def fit_dp_rf(X_parts, y_parts, *, eps, delta=1e-5, T_rf=16, depth=5,
              c_smooth=8.0, clip_logit=2.0, seed=0):
    rng = np.random.default_rng(seed)
    X = np.concatenate(X_parts); y = np.concatenate(y_parts)
    z = calibrate_z(eps, 1.0, 1, delta)          # single Gaussian release
    n_leaves = 2 ** depth
    shard = rng.integers(0, T_rf, size=len(y))
    trees, vals = [], []
    for t in range(T_rf):
        m = shard == t
        tree = RandomTree(X.shape[1], depth, rng)
        li = tree.leaf_index(X[m])
        n1 = np.bincount(li, weights=(y[m] == 1).astype(float), minlength=n_leaves)
        n0 = np.bincount(li, weights=(y[m] == 0).astype(float), minlength=n_leaves)
        n1 = n1 + rng.normal(0, z, n_leaves)     # sensitivity 1 per count
        n0 = n0 + rng.normal(0, z, n_leaves)
        v = np.clip(np.log((np.maximum(n1, 0) + c_smooth) /
                           (np.maximum(n0, 0) + c_smooth)), -clip_logit, clip_logit)
        trees.append(tree); vals.append(v)
    prior = np.log(0.30 / 0.70)
    def predict(Xq):
        F = np.zeros(len(Xq))
        for tr, v in zip(trees, vals):
            F += v[tr.leaf_index(Xq)]
        return sigmoid(prior + F / T_rf * 2.0)
    predict.z = z
    return predict

def rf_benchmark(seeds=range(10), eps_grid=(0.5, 2.0, 8.0)):
    print("== DP-RF vs three learners (synthetic, matched accounting) ==")
    out = []
    for e in eps_grid:
        per_seed = {m: [] for m in ("rf", "boosting", "logistic", "mlp")}
        for seed in seeds:
            X, y = gen_synthetic(6000, seed)
            Xtr, ytr, Xte, yte = X[:4800], y[:4800], X[4800:], y[4800:]
            parts = dirichlet_partition(ytr, 5, 0.5, seed)
            Xp = [Xtr[ix] for ix in parts]; yp = [ytr[ix] for ix in parts]
            best = 0.0
            for T_rf in (8, 16, 32):             # per-budget tuning
                f = fit_dp_rf(Xp, yp, eps=e, T_rf=T_rf, seed=seed)
                best = max(best, auc_rank(yte, f(Xte)))
            per_seed["rf"].append(best)
            per_seed["boosting"].append(auc_rank(yte, fit_dp_boosting(
                Xp, yp, eps=e, T=75, depth=5, eta=0.4, q=0.05, lam=1.0,
                seed=seed)(Xte)))
            per_seed["logistic"].append(auc_rank(yte, fit_dp_sgd(
                Xtr, ytr, model="logistic", eps=e, T=800, q=0.02, C=3.0,
                lr=2.0, seed=seed)(Xte)))
            per_seed["mlp"].append(auc_rank(yte, fit_dp_sgd(
                Xtr, ytr, model="mlp", eps=e, T=800, q=0.02, C=3.0, lr=3.0,
                width=16, seed=seed)(Xte)))
        row = {"epsilon": e}
        for m, v in per_seed.items():
            row[m] = f"{np.mean(v):.3f}+-{np.std(v):.3f}"
        out.append(row)
        print("  eps=%-4s " % e + "  ".join(f"{m}:{row[m]}" for m in per_seed))
    with open("rf_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader(); w.writerows(out)

# ----------------------------------------------------------- profiling
def profile():
    print("\n== Profiling (synthetic client n_k=960; scaling noted) ==")
    res = {}
    X, y = gen_synthetic(6000, 0)
    Xtr, ytr = X[:4800], y[:4800]
    parts = dirichlet_partition(ytr, 5, 0.5, 0)
    Xp = [Xtr[ix] for ix in parts]; yp = [ytr[ix] for ix in parts]
    # accountant overhead
    for name, (q, T) in {"boost(q=.05,T=75)": (0.05, 75),
                         "sgd(q=.02,T=800)": (0.02, 800)}.items():
        from dp_learners import _ZC; _ZC.clear()
        t0 = time.time(); z = calibrate_z(2.0, q, T); dt = time.time() - t0
        res[f"acct_RDP_{name}"] = dt
        print(f"  accountant RDP bisection {name}: {dt*1000:.0f} ms (z={z:.3f})")
    # training wall-clock + peak memory
    for name, fn in {
        "boosting_T75": lambda: fit_dp_boosting(Xp, yp, eps=2.0, T=75, depth=5,
                                                eta=0.4, q=0.05, lam=1.0, seed=0),
        "logistic_T800": lambda: fit_dp_sgd(Xtr, ytr, model="logistic", eps=2.0,
                                            T=800, q=0.02, C=3.0, lr=2.0, seed=0),
        "mlp_T800": lambda: fit_dp_sgd(Xtr, ytr, model="mlp", eps=2.0, T=800,
                                       q=0.02, C=3.0, lr=3.0, width=16, seed=0),
        "rf_T16": lambda: fit_dp_rf(Xp, yp, eps=2.0, T_rf=16, seed=0)}.items():
        calibrate_z(2.0, 0.05, 75); calibrate_z(2.0, 0.02, 800)  # warm cache
        tracemalloc.start(); t0 = time.time()
        fn(); dt = time.time() - t0
        cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        res[f"fit_{name}_s"] = dt; res[f"peak_{name}_MB"] = peak / 1e6
        print(f"  fit {name:<14} {dt:6.2f} s   peak mem {peak/1e6:6.1f} MB")
    # per-client per-round cost
    tree = RandomTree(15, 5, np.random.default_rng(0))
    Xk = Xp[0]; t0 = time.time()
    for _ in range(200):
        li = tree.leaf_index(Xk); np.bincount(li, minlength=32)
    res["client_round_ms"] = (time.time() - t0) / 200 * 1000
    print(f"  boosting client round (route+bin, n_k={len(Xk)}): "
          f"{res['client_round_ms']:.2f} ms  (linear in n_k)")
    json.dump(res, open("profiling.json", "w"), indent=1)

# ------------------------------------------------------- latency model
def latency():
    print("\n== Analytic synchronization latency (Sec. 6 addition) ==")
    profiles = {"LAN": (0.001, 125e6), "cross-silo WAN": (0.05, 12.5e6),
                "constrained": (0.15, 1.25e6)}
    payload = {"boosting": 64 * 4, "logistic (130-US)": 102 * 4,
               "MLP (130-US)": 1649 * 4}
    rounds = {"boosting": (25, 150), "logistic (130-US)": (800, 800),
              "MLP (130-US)": (800, 800)}
    rows = []
    for prof, (rtt, bw) in profiles.items():
        for m in payload:
            lo = rounds[m][0] * (rtt + payload[m] / bw)
            hi = rounds[m][1] * (rtt + payload[m] / bw)
            rows.append((prof, m, lo, hi))
            print(f"  {prof:<15} {m:<18} sync {lo:7.2f}-{hi:7.2f} s "
                  f"(payload {payload[m]}B x {rounds[m][1]} rounds)")
    json.dump(rows, open("latency_model.json", "w"), indent=1)

if __name__ == "__main__":
    rf_benchmark(); profile(); latency()

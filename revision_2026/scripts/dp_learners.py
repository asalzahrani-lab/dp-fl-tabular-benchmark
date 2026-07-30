"""
Reference numpy implementations of the paper's three learners, the synthetic
task, and accountant calibration. Shared by mia_experiment.py,
heterogeneity_sweep.py, and profiling_experiment.py.

Semantics follow the manuscript exactly:
  * DP federated boosting (Sec. 3.4): depth-D trees with data-independent
    random feature-threshold splits; clients route Poisson-subsampled
    examples; per-leaf (sum_g, sum_h) with g = p - y (|g| <= 1) and
    h = p(1-p) clipped to [0, 0.25]; joint L2 sensitivity
    sigma_s = sqrt(1 + 0.25^2); Gaussian noise N(0, (z*sigma_s)^2) i.i.d.
    on each aggregated coordinate (central DP under secure aggregation);
    damped Newton leaf value  -eta * sum_g~ / (max(sum_h~, 0) + lam).
  * DP-SGD MLP / logistic (Sec. 3.5): per-example gradient clipping to L2
    norm C, Gaussian noise z*C on the clipped sum, Poisson rate q, fixed
    expected-batch normalization (q*n), T steps.
  * Noise multiplier z solved per (eps, q, T) by bisection on the
    accountant (RDP here; the harness uses PLD -- swap eps_fn to match).

HARNESS ADAPTER: for the real corpora (130-US-Hospitals, BRFSS), replace
`gen_synthetic` + partition helpers with the harness loaders and, if
preferred, `fit_dp_boosting` / `fit_dp_sgd` with the harness trainers.
Interfaces are one-call: fit_*(...) -> predict_proba(X) callable.
"""
from __future__ import annotations
import numpy as np

# --------------------------------------------------------------- accounting
try:
    import dp_accounting
    from dp_accounting import rdp as _rdp
    _ORDERS = list(range(2, 65)) + [72, 84, 96, 128, 192, 256, 384, 512]

    def eps_rdp(z: float, q: float, T: int, delta: float) -> float:
        a = _rdp.rdp_privacy_accountant.RdpAccountant(orders=_ORDERS)
        a.compose(dp_accounting.PoissonSampledDpEvent(
            q, dp_accounting.GaussianDpEvent(float(z))), int(T))
        return a.get_epsilon(delta)
except ImportError:                                   # pragma: no cover
    eps_rdp = None

_ZC: dict = {}
def calibrate_z(eps: float, q: float, T: int, delta: float = 1e-5,
                eps_fn=None, iters: int = 20) -> float:
    """Smallest z s.t. T-fold subsampled-Gaussian composition meets (eps, delta)."""
    key = (round(eps, 6), q, int(T), delta)
    if key in _ZC:
        return _ZC[key]
    fn = eps_fn or eps_rdp
    lo, hi = 0.02, 1.0
    while fn(hi, q, T, delta) > eps:
        hi *= 2
    for _ in range(iters):
        m = (lo * hi) ** 0.5
        if fn(m, q, T, delta) > eps:
            lo = m
        else:
            hi = m
    _ZC[key] = (lo * hi) ** 0.5
    return _ZC[key]

# --------------------------------------------------------------- utilities
def sigmoid(v):  return 1.0 / (1.0 + np.exp(-np.clip(v, -30, 30)))

def auc_rank(y, s):
    """Mann-Whitney AUC (ties -> midranks)."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=float); ranks[order] = np.arange(1, len(s)+1)
    sv = s[order]; i = 0
    while i < len(sv):                       # midranks for ties
        j = i
        while j + 1 < len(sv) and sv[j+1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j+1]] = 0.5 * (i + j) + 1
        i = j + 1
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def logloss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

# --------------------------------------------------------- synthetic task
def _syn_score(X, w):
    return (X[:, :len(w)] @ w
            + 1.4 * X[:, 0] * X[:, 1] - 1.2 * X[:, 2] * X[:, 3]
            + 0.9 * np.sin(2.0 * X[:, 4]) + 0.8 * (X[:, 5] ** 2 - 1))

def gen_synthetic(n: int, seed: int, d: int = 15, d_inf: int = 8,
                  pos_rate: float = 0.30, feature_shift: float = 0.0,
                  shift_vec: np.ndarray | None = None,
                  concept_seed: int | None = None):
    """Nonlinear synthetic task of Table 4: d=15 features, 8 informative,
    positive rate ~= 0.30. `feature_shift` adds a covariate mean-shift
    (heterogeneity ablation, R3 comment 3). The labeling concept (weights,
    normalization, threshold) is drawn from `concept_seed` (defaults to
    `seed`), so covariate-shifted clients can share one global concept."""
    rng_c = np.random.default_rng(seed if concept_seed is None else concept_seed)
    rng = np.random.default_rng(seed)
    w = rng_c.standard_normal(d_inf)
    Xr = rng_c.standard_normal((4096, d))          # reference (unshifted)
    sr = _syn_score(Xr, w)
    mu, sd = sr.mean(), sr.std()
    b = np.quantile((sr - mu) / sd, 1 - pos_rate)  # global threshold
    X = rng.standard_normal((n, d))
    if feature_shift != 0.0:
        sv = shift_vec if shift_vec is not None else rng.standard_normal(d)
        X += feature_shift * sv / np.linalg.norm(sv) * np.sqrt(d)
    score = (_syn_score(X, w) - mu) / sd
    p = sigmoid(2.2 * (score - b))
    y = (rng.random(n) < p).astype(np.int8)
    return X.astype(np.float32), y

def dirichlet_partition(y, K: int, alpha: float, seed: int,
                        size_zipf: float = 0.0):
    """Label-skew Dirichlet(alpha) partition into K clients; optional
    Zipf(size_zipf) client-size imbalance (size_zipf=0 -> balanced)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    sizes = np.ones(K) if size_zipf == 0 else 1.0 / np.arange(1, K+1)**size_zipf
    sizes = (sizes / sizes.sum() * n).astype(int); sizes[-1] += n - sizes.sum()
    idx_by_c = [np.where(y == c)[0] for c in (0, 1)]
    for ix in idx_by_c: rng.shuffle(ix)
    props = rng.dirichlet([alpha, alpha], size=K)          # K x 2
    parts, ptr = [[] for _ in range(K)], [0, 0]
    order = rng.permutation(K)
    for k in order:
        for c in (0, 1):
            take = int(round(props[k, c] * sizes[k]))
            take = min(take, len(idx_by_c[c]) - ptr[c])
            parts[k].extend(idx_by_c[c][ptr[c]:ptr[c]+take]); ptr[c] += take
    leftovers = np.concatenate([ix[ptr[c]:] for c, ix in enumerate(idx_by_c)])
    rng.shuffle(leftovers)
    for i, ix in enumerate(leftovers):
        parts[i % K].append(ix)
    return [np.array(sorted(p), dtype=int) for p in parts]

# ------------------------------------------------- DP federated boosting
class RandomTree:
    """Complete depth-D tree with data-independent random splits."""
    def __init__(self, d_feat: int, depth: int, rng):
        n_int = 2 ** depth - 1
        self.depth = depth
        self.feat = rng.integers(0, d_feat, size=n_int)
        self.thr  = rng.uniform(-2.0, 2.0, size=n_int)
    def leaf_index(self, X):
        idx = np.zeros(len(X), dtype=np.int32)
        node = np.zeros(len(X), dtype=np.int32)
        for _ in range(self.depth):
            go_r = X[np.arange(len(X)), self.feat[node]] > self.thr[node]
            idx = (idx << 1) | go_r
            node = 2 * node + 1 + go_r
        return idx

def fit_dp_boosting(X_parts, y_parts, *, eps, delta=1e-5, T=75, depth=5,
                    eta=0.4, lam=1.0, q=0.05, seed=0, noise=True,
                    z_override=None, record_rounds=None):
    """DP federated boosting per Sec. 3.4. `noise=False` gives the
    non-private predictor used by the OFF-PATH condition of Sec. 5.1
    (budget spent on the importance channel only; predictor untouched).
    Returns predict_proba, and optionally intermediate ensembles."""
    rng = np.random.default_rng(seed)
    d_feat = X_parts[0].shape[1]
    sigma_s = float(np.sqrt(1.0 + 0.25 ** 2))
    z = 0.0
    if noise:
        z = z_override if z_override is not None else calibrate_z(eps, q, T, delta)
    n_leaves = 2 ** depth
    prev = np.log(0.30 / 0.70)               # base score at prevalence
    trees, leaf_vals = [], []
    F_parts = [np.full(len(y), prev, dtype=np.float64) for y in y_parts]
    snapshots = {}
    for t in range(T):
        tree = RandomTree(d_feat, depth, rng)
        Sg = np.zeros(n_leaves); Sh = np.zeros(n_leaves)
        for Xk, yk, Fk in zip(X_parts, y_parts, F_parts):
            m = rng.random(len(yk)) < q                     # Poisson round
            if not m.any():
                continue
            li = tree.leaf_index(Xk[m])
            p  = sigmoid(Fk[m])
            g  = p - yk[m]                                  # |g| <= 1
            h  = np.clip(p * (1 - p), 0.0, 0.25)
            Sg += np.bincount(li, weights=g, minlength=n_leaves)
            Sh += np.bincount(li, weights=h, minlength=n_leaves)
        if noise:                                           # central DP
            Sg = Sg + rng.normal(0, z * sigma_s, n_leaves)
            Sh = Sh + rng.normal(0, z * sigma_s, n_leaves)
        v = -eta * Sg / (np.maximum(Sh, 0.0) + lam)
        trees.append(tree); leaf_vals.append(v)
        for k, Xk in enumerate(X_parts):
            F_parts[k] += v[tree.leaf_index(Xk)]
        if record_rounds and (t + 1) in record_rounds:
            snapshots[t + 1] = (list(trees), [lv.copy() for lv in leaf_vals])
    def predict_proba(Xq, upto=None):
        F = np.full(len(Xq), prev, dtype=np.float64)
        use = trees if upto is None else trees[:upto]
        for tr, v in zip(use, leaf_vals[:len(use)]):
            F += v[tr.leaf_index(Xq)]
        return sigmoid(F)
    predict_proba.z = z
    predict_proba.snapshots = snapshots
    return predict_proba

# ----------------------------------------------------------- DP-SGD pair
def _init_mlp(d, width, rng):
    s1 = np.sqrt(2.0 / d)
    return [rng.normal(0, s1, (d, width)), np.zeros(width),
            rng.normal(0, np.sqrt(1.0 / width), (width, 1)), np.zeros(1)]

def fit_dp_sgd(X, y, *, model="logistic", eps, delta=1e-5, T=800, q=0.02,
               C=3.0, lr=2.0, width=16, seed=0, z_override=None):
    """DP-SGD per Sec. 3.5 (pooled view; secure aggregation makes the
    federated sum identical to the pooled sum). model in {logistic, mlp}."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    z = z_override if z_override is not None else calibrate_z(eps, q, T, delta)
    B = q * n                                               # expected batch
    if model == "logistic":
        w = np.zeros(d); b = 0.0
        for _ in range(T):
            m = rng.random(n) < q
            if m.any():
                Xm, ym = X[m], y[m]
                r = sigmoid(Xm @ w + b) - ym                # per-example
                G = np.concatenate([r[:, None] * Xm, r[:, None]], axis=1)
                nr = np.linalg.norm(G, axis=1, keepdims=True)
                G *= np.minimum(1.0, C / np.maximum(nr, 1e-12))
                s = G.sum(0)
            else:
                s = np.zeros(d + 1)
            s += rng.normal(0, z * C, d + 1)
            w -= lr * s[:d] / B; b -= lr * s[d] / B
        f = lambda Xq: sigmoid(Xq @ w + b)
    else:
        W1, b1, W2, b2 = _init_mlp(d, width, rng)
        for _ in range(T):
            m = rng.random(n) < q
            if m.any():
                Xm, ym = X[m], y[m]
                H = Xm @ W1 + b1; A = np.maximum(H, 0.0)
                p = sigmoid((A @ W2 + b2).ravel())
                dz = (p - ym)[:, None]                       # (B,1)
                gW2 = A[:, :, None] * dz[:, None, :]         # (B,w,1)
                gb2 = dz
                dA  = dz * W2.T                              # (B,w)
                dH  = dA * (H > 0)
                gW1 = Xm[:, :, None] * dH[:, None, :]        # (B,d,w)
                gb1 = dH
                flat = np.concatenate([gW1.reshape(len(Xm), -1), gb1,
                                       gW2.reshape(len(Xm), -1), gb2], axis=1)
                nr = np.linalg.norm(flat, axis=1, keepdims=True)
                flat *= np.minimum(1.0, C / np.maximum(nr, 1e-12))
                s = flat.sum(0)
            else:
                s = np.zeros(d * width + width + width + 1)
            s += rng.normal(0, z * C, s.shape)
            s /= B
            o = 0
            W1 -= lr * s[o:o+d*width].reshape(d, width); o += d*width
            b1 -= lr * s[o:o+width]; o += width
            W2 -= lr * s[o:o+width].reshape(width, 1); o += width
            b2 -= lr * s[o:o+1]
        f = lambda Xq: sigmoid((np.maximum(Xq @ W1 + b1, 0.0) @ W2 + b2).ravel())
    f.z = z
    return f

# ------------------------------------------------- membership inference
def mia_loss_threshold(predict_proba, X_mem, y_mem, X_non, y_non):
    """Yeom-style loss-threshold attack. Membership score = -loss.
    Returns attack AUC and max advantage (max_t TPR(t) - FPR(t))."""
    s_mem = -logloss(y_mem, predict_proba(X_mem))
    s_non = -logloss(y_non, predict_proba(X_non))
    lab = np.concatenate([np.ones(len(s_mem)), np.zeros(len(s_non))])
    sc  = np.concatenate([s_mem, s_non])
    a   = auc_rank(lab, sc)
    thr = np.unique(sc)
    tpr = (s_mem[None, :] >= thr[:, None]).mean(1)
    fpr = (s_non[None, :] >= thr[:, None]).mean(1)
    return float(a), float(np.max(tpr - fpr))

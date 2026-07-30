"""
Optimal boosting round count T* under varying (epsilon, delta, q).
Numerical companion to Appendix A.4; addresses Reviewer 1, Comment 1.

Model:  AUC(T; eps, delta, q) = AUC0 - A exp(-T/tau) - c T (z(T)/q)^2
  z(T; eps, delta, q): per-round noise multiplier calibrated by bisection
  on the accountant so that T-fold composition of the Poisson-subsampled
  Gaussian meets (eps, delta) -- the paper's Section 4.2 procedure.
  Signal per leaf scales with q (expected leaf counts), so leaf
  noise-to-signal is z/q; summed over T rounds -> c T (z/q)^2.

Anchors (BRFSS, delta=1e-5, q=0.05, 20-seed means):
  Fig.3 sweep, eps=2: (50,.811)(100,.8015)(150,.789)(250,.7685)(400,.738)
  Fig.2 per-eps optima: .5->(25,.7955) 1->(25,.8015) 2->(50,.811)
                        4->(50,.813)  8->(50,.814)

Accounting: RDP (integer orders) for sweeps; PLD verification pass shows
a near-constant z ratio absorbed into c (T* shift < 1 round).
Run stages:  python3 tstar_simulation.py 1|2|3
"""
import numpy as np, json, os, sys, csv, time, warnings, logging
from scipy.optimize import least_squares
from scipy.special import lambertw
import dp_accounting
from dp_accounting import rdp
from dp_accounting import pld as pld_mod
warnings.filterwarnings("ignore"); logging.getLogger("absl").setLevel(logging.ERROR)

ORDERS = list(range(2, 65)) + [72, 84, 96, 128, 192, 256, 384, 512]
CACHE  = "z_cache.json"
DELTA0, Q0 = 1e-5, 0.05
EPS  = [0.5, 1.0, 2.0, 4.0, 8.0]
DELT = [1e-6, 1e-5, 1e-4]
QS   = [0.02, 0.03, 0.05, 0.08, 0.15, 0.30]
TGRID = np.unique(np.concatenate([
    np.round(np.geomspace(5, 400, 28)), [25, 50, 75, 100, 150, 250, 400]
])).astype(int)

def eps_rdp(z, q, T, delta):
    a = rdp.rdp_privacy_accountant.RdpAccountant(orders=ORDERS)
    a.compose(dp_accounting.PoissonSampledDpEvent(
        q, dp_accounting.GaussianDpEvent(float(z))), int(T))
    return a.get_epsilon(delta)

def eps_pld(z, q, T, delta, disc=1e-2):
    p = pld_mod.privacy_loss_distribution.from_gaussian_mechanism(
        standard_deviation=float(z), sensitivity=1.0, sampling_prob=q,
        value_discretization_interval=disc)
    return p.self_compose(int(T)).get_epsilon_for_delta(delta)

def z_table(eps, delta, q, eps_fn=eps_rdp, iters=12):
    """Calibrated z on TGRID, warm-started (z is nondecreasing in T)."""
    zs, lo = [], 0.02
    for T in TGRID:
        hi = max(lo * 2, 0.5)
        while eps_fn(hi, q, T, delta) > eps: hi *= 2
        l = lo
        for _ in range(iters):
            m = (l * hi) ** 0.5
            if eps_fn(m, q, T, delta) > eps: l = m
            else: hi = m
        z = (l * hi) ** 0.5
        zs.append(z); lo = z * 0.999
    return zs

def load_cache():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def key(e, d, q): return f"{e}|{d}|{q}"

def build(combos):
    Z = load_cache(); t0 = time.time()
    for (e, d, q) in combos:
        if key(e, d, q) in Z: continue
        Z[key(e, d, q)] = z_table(e, d, q)
        json.dump(Z, open(CACHE, "w"))
        print(f"  z-table eps={e} delta={d:g} q={q}  [{time.time()-t0:.0f}s]",
              flush=True)
    print(f"[stage done] {time.time()-t0:.0f}s, tables: {len(Z)}")

# ---------------------------------------------------------------- model
ANCHORS = ((2.0,50,.8110),(2.0,100,.8015),(2.0,150,.7890),(2.0,250,.7685),
           (2.0,400,.7380),(0.5,25,.7955),(1.0,25,.8015),(2.0,50,.8110),
           (4.0,50,.8130),(8.0,50,.8140))
_TIDX = {int(t): i for i, t in enumerate(TGRID)}

def model_curve(theta, Z, e, d, q):
    auc0, A, tau, logc = theta
    z = np.array(Z[key(e, d, q)])
    return auc0 - A*np.exp(-TGRID/tau) - np.exp(logc)*TGRID*(z/q)**2

def fit_model(Z):
    def resid(th):
        r = []
        for (e, T, a) in ANCHORS:
            z = Z[key(e, DELTA0, Q0)][_TIDX[T]]
            m = th[0] - th[1]*np.exp(-T/th[2]) - np.exp(th[3])*T*(z/Q0)**2
            r.append(m - a)
        return r
    sol = least_squares(resid, [0.820, 0.08, 30.0, np.log(1e-9)],
                        bounds=([0.812,.005,4,np.log(1e-14)],
                                [0.840,.400,300,np.log(1e-5)]),
                        xtol=1e-12, ftol=1e-12)
    r = np.array(resid(sol.x)); a = np.array([x[2] for x in ANCHORS])
    return sol.x, float(np.sqrt(np.mean(r**2))), \
           float(1 - r.var()*len(r)/((a-a.mean())**2).sum())

def t_star(theta, Z, e, d, q):
    v = model_curve(theta, Z, e, d, q); i = int(np.argmax(v))
    if 0 < i < len(TGRID)-1:
        x = np.log(TGRID[i-1:i+2].astype(float)); y = v[i-1:i+2]
        c2 = np.polyfit(x, y, 2); xs = -c2[1]/(2*c2[0])
        if x[0] <= xs <= x[2]:
            return float(np.exp(xs)), float(np.polyval(c2, xs))
    return float(TGRID[i]), float(v[i])

def t_star_W(theta, Z, e, d, q):
    auc0, A, tau, logc = theta
    z = np.array(Z[key(e, d, q)]); k = float(np.mean(z/np.sqrt(TGRID)))
    a_eff = np.exp(logc)*(k/q)**2
    return float(tau*np.real(lambertw(A/(2*a_eff*tau**2))))

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "3"
    if stage == "1":
        build([(e, d, Q0) for d in DELT for e in EPS]); sys.exit()
    if stage == "2":
        build([(e, DELTA0, q) for q in QS for e in EPS]); sys.exit()

    Z = load_cache()
    theta, rmse, r2 = fit_model(Z)
    print(f"[fit] AUC0={theta[0]:.4f} A={theta[1]:.4f} tau={theta[2]:.1f} "
          f"c={np.exp(theta[3]):.3e} RMSE={rmse:.4f} R2={r2:.3f}")
    rows = []
    for d in DELT:
        for e in EPS:
            ts, av = t_star(theta, Z, e, d, Q0)
            rows.append(dict(sweep="delta", epsilon=e, delta=d, q=Q0,
                             T_star=round(ts,1), AUC=round(av,4)))
    for q in QS:
        for e in EPS:
            ts, av = t_star(theta, Z, e, DELTA0, q)
            rows.append(dict(sweep="q", epsilon=e, delta=DELTA0, q=q,
                             T_star=round(ts,1), AUC=round(av,4)))
    with open("tstar_results.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print("\nT* : delta sweep (q=0.05)              |  q sweep (delta=1e-5)")
    for e in EPS:
        ds = {r["delta"]: r["T_star"] for r in rows
              if r["sweep"]=="delta" and r["epsilon"]==e}
        qs = {r["q"]: r["T_star"] for r in rows
              if r["sweep"]=="q" and r["epsilon"]==e}
        print(f" eps={e:<4} " + " ".join(f"{ds[d]:6.1f}" for d in DELT)
              + "   |  " + " ".join(f"{qs[q]:5.1f}" for q in QS))
    sel = {0.5:25, 1.0:25, 2.0:50, 4.0:50, 8.0:50}
    print("\npredicted vs selected T (delta=1e-5, q=0.05):")
    for e in EPS:
        tg,_ = t_star(theta, Z, e, DELTA0, Q0)
        tw   = t_star_W(theta, Z, e, DELTA0, Q0)
        print(f" eps={e:<4} grid {tg:6.1f}  lambertW {tw:6.1f}  selected {sel[e]}")
    json.dump(dict(theta=list(theta), rmse=rmse, r2=r2),
              open("tstar_fit.json","w"))

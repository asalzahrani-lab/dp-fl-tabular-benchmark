"""Privacy accounting for the benchmark: PLD calibration (reference
accountant of Section 3.2) with an RDP cross-check, cached to disk."""
import json, os
import dp_accounting
from dp_accounting import pld as _pld
from dp_accounting import rdp as _rdp

_CACHE_PATH = os.path.join(os.path.dirname(__file__), "z_cache_pld.json")
_CACHE = json.load(open(_CACHE_PATH)) if os.path.exists(_CACHE_PATH) else {}
_ORDERS = list(range(2, 65)) + [72, 84, 96, 128, 192, 256, 384, 512]

def _eps_pld(z, q, T, delta, disc=1e-3):
    p = _pld.privacy_loss_distribution.from_gaussian_mechanism(
        standard_deviation=float(z), sensitivity=1.0, sampling_prob=q,
        value_discretization_interval=disc)
    return p.self_compose(int(T)).get_epsilon_for_delta(delta)

def _eps_rdp(z, q, T, delta):
    a = _rdp.rdp_privacy_accountant.RdpAccountant(orders=_ORDERS)
    a.compose(dp_accounting.PoissonSampledDpEvent(
        q, dp_accounting.GaussianDpEvent(float(z))), int(T))
    return a.get_epsilon(delta)

def calibrate_z(eps, q, T, delta=1e-5, accountant="pld", iters=20):
    """Smallest z such that T-fold Poisson-subsampled-Gaussian composition
    meets (eps, delta), by bisection. Results are cached."""
    key = f"{accountant}|{eps}|{q}|{int(T)}|{delta}"
    if key in _CACHE:
        return _CACHE[key]
    fn = _eps_pld if accountant == "pld" else _eps_rdp
    lo, hi = 0.02, 1.0
    while fn(hi, q, T, delta) > eps:
        hi *= 2
    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        if fn(mid, q, T, delta) > eps:
            lo = mid
        else:
            hi = mid
    z = (lo * hi) ** 0.5
    _CACHE[key] = z
    json.dump(_CACHE, open(_CACHE_PATH, "w"))
    return z

def cross_check(eps, q, T, delta=1e-5):
    """Return (z_pld, z_rdp, ratio) for audit logging."""
    zp = calibrate_z(eps, q, T, delta, "pld")
    zr = calibrate_z(eps, q, T, delta, "rdp")
    return zp, zr, zp / zr

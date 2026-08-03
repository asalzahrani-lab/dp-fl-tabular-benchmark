"""Evaluation metrics and seed-level statistics (Section 4.3): AUC,
AUPRC, Brier score, sensitivity/specificity at the prevalence threshold;
mean +- SD with paired t, Wilcoxon signed-rank, and Cohen's d."""
import sys, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "revision_2026", "scripts"))
from dp_learners import auc_rank

def auprc(y, p):
    order = np.argsort(-p)
    y_s = np.asarray(y)[order]
    tp = np.cumsum(y_s)
    prec = tp / np.arange(1, len(y_s) + 1)
    rec = tp / max(y_s.sum(), 1)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(prec, rec))

def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))

def sens_spec_at_prevalence(y, p):
    thr = np.quantile(p, 1 - np.mean(y))
    pred = p >= thr
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    tn = np.sum(~pred & (y == 0)); fp = np.sum(pred & (y == 0))
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1)

def all_metrics(y, p):
    s, c = sens_spec_at_prevalence(y, p)
    return dict(auc=auc_rank(y, p), auprc=auprc(y, p), brier=brier(y, p),
                sensitivity=float(s), specificity=float(c))

def paired_stats(a, b):
    """a, b: per-seed metric arrays for two methods."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = stats.ttest_rel(a, b)
    try:
        w = stats.wilcoxon(a, b)
        wp = float(w.pvalue)
    except ValueError:
        wp = 1.0
    d = (a - b).mean() / max((a - b).std(ddof=1), 1e-12)
    return dict(t_p=float(t.pvalue), wilcoxon_p=wp, cohens_d=float(d))

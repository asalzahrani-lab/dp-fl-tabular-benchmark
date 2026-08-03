"""Client partitioning (Section 4.1). Partition rules are frozen across
run seeds via a fixed PARTITION_SEED; under full participation with
secure aggregation the per-round statistics are partition-invariant
(Remark 1, Section 5.6), so these choices do not affect main results."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "revision_2026", "scripts"))
from dp_learners import dirichlet_partition

PARTITION_SEED = 0

def by_specialty(groups, idx, min_count=2000):
    """Genuine federation for 130-US: each sufficiently large specialty is
    a client; smaller specialties pool into an 'Other' client."""
    g = np.asarray(groups)[idx]
    vals, counts = np.unique(g, return_counts=True)
    majors = set(vals[counts >= min_count]) - {"Missing"}
    labels = np.where(np.isin(g, list(majors)), g, "OtherPool")
    parts = [idx[labels == v] for v in np.unique(labels)]
    return [np.sort(p) for p in parts]

def simulated(y, idx, K=5, alpha=0.5):
    """Simulated federation (synthetic and BRFSS): Dirichlet(alpha) label
    skew over K clients, drawn with the frozen partition seed."""
    parts = dirichlet_partition(np.asarray(y)[idx], K, alpha, PARTITION_SEED)
    return [np.sort(idx[p]) for p in parts]

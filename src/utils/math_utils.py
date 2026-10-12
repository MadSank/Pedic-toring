"""Mathematical helper functions for normalisation, entropy, and reliability metrics."""

from typing import Sequence
import numpy as np


def normalize_distribution(weights: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Normalizes a 1D array of non-negative weights into a probability distribution.
    If all weights are 0, returns a uniform distribution over the elements.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    total = np.sum(w)
    if total <= eps:
        n = len(w)
        if n == 0:
            return np.array([], dtype=np.float64)
        return np.full(n, 1.0 / n, dtype=np.float64)
    return w / total


def shannon_entropy(pi: np.ndarray) -> float:
    """
    Computes Shannon entropy H(pi) = -sum(pi_i * log2(pi_i)) for pi_i > 0 in bits.
    """
    p = np.asarray(pi, dtype=np.float64)
    mask = p > 0.0
    if not np.any(mask):
        return 0.0
    return float(-np.sum(p[mask] * np.log2(p[mask])))


def effective_candidates(entropy_val: float) -> float:
    """
    Computes effective candidate count N_eff = 2^H.
    """
    return float(2.0 ** entropy_val)


def circuit_failure_probability(single_position_failure: float, hops: int = 3) -> float:
    """
    Computes circuit failure probability when each hop fails independently with identical probability f:
    P_fail = 1 - (1 - f)^hops
    """
    f = float(np.clip(single_position_failure, 0.0, 1.0))
    return float(1.0 - (1.0 - f) ** hops)


def circuit_failure_probability_general(
    pi_positions: Sequence[np.ndarray],
    y_actual: np.ndarray,
) -> float:
    """
    Computes general multi-hop circuit failure probability where each position k has its
    own selection distribution pi^(k):
    
    P_fail = 1 - product_{k} ( sum_{i} pi_i^(k) * (1 - y_i) )

    Parameters
    ----------
    pi_positions : Sequence[np.ndarray]
        Sequence of normalized selection probability distributions, one per circuit hop
        (e.g., [pi_guard, pi_middle, pi_exit]).
    y_actual : np.ndarray
        1D binary array of relay departure outcomes (1 if departed, 0 if remained present).

    Returns
    -------
    float
        Probability that at least one selected relay departs during the horizon.
    """
    y = np.asarray(y_actual, dtype=np.float64)
    surv_prod = 1.0
    for pi_k in pi_positions:
        p_k = np.asarray(pi_k, dtype=np.float64)
        pos_survival = float(np.sum(p_k * (1.0 - y)))
        pos_survival = float(np.clip(pos_survival, 0.0, 1.0))
        surv_prod *= pos_survival
    return float(np.clip(1.0 - surv_prod, 0.0, 1.0))

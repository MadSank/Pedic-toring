"""Anonymity and diversity metrics: Shannon entropy and effective candidate sets."""

from typing import Dict, Any
import numpy as np

from src.utils.math_utils import shannon_entropy, effective_candidates


def compute_distribution_entropy(pi: np.ndarray) -> Dict[str, float]:
    """
    Computes Shannon entropy and candidate set diversity metrics for a relay selection distribution.

    Parameters
    ----------
    pi : np.ndarray
        Normalized relay selection distribution.

    Returns
    -------
    Dict[str, float]
        Dictionary with:
        - entropy: Shannon entropy in bits (H = -sum(pi * log2(pi)))
        - effective_candidates: 2^H (effective number of equally weighted candidate relays)
        - max_entropy: log2(N) (theoretical maximum entropy if all relays were equally likely)
        - normalized_entropy: H / log2(N) in [0, 1] (degree of anonymity / uniformity)
    """
    p = np.asarray(pi, dtype=np.float64)
    n = len(p)
    if n == 0:
        return {
            "entropy": 0.0,
            "effective_candidates": 0.0,
            "max_entropy": 0.0,
            "normalized_entropy": 0.0,
        }

    h_val = shannon_entropy(p)
    n_eff = effective_candidates(h_val)
    max_h = float(np.log2(n)) if n > 1 else 0.0
    norm_h = float(h_val / max_h) if max_h > 0.0 else 1.0

    return {
        "entropy": round(h_val, 4),
        "effective_candidates": round(n_eff, 2),
        "max_entropy": round(max_h, 4),
        "normalized_entropy": round(norm_h, 4),
    }


def compute_entropy_loss(
    baseline_entropy: float,
    policy_entropy: float,
) -> Dict[str, float]:
    """
    Computes the loss of anonymity relative to a baseline (e.g. bandwidth-only selection).

    Parameters
    ----------
    baseline_entropy : float
        Shannon entropy of baseline distribution (H_baseline).
    policy_entropy : float
        Shannon entropy of policy distribution (H_policy).

    Returns
    -------
    Dict[str, float]
        Dictionary with:
        - entropy_loss: Delta H = H_baseline - H_policy (bits lost)
        - relative_entropy_loss: (H_baseline - H_policy) / H_baseline
        - candidate_ratio: 2^H_policy / 2^H_baseline
    """
    delta_h = float(baseline_entropy - policy_entropy)
    rel_loss = float(delta_h / baseline_entropy) if baseline_entropy > 0.0 else 0.0

    n_eff_base = 2.0 ** baseline_entropy
    n_eff_pol = 2.0 ** policy_entropy
    cand_ratio = float(n_eff_pol / n_eff_base) if n_eff_base > 0.0 else 1.0

    return {
        "entropy_loss": round(delta_h, 4),
        "relative_entropy_loss": round(rel_loss, 4),
        "candidate_ratio": round(cand_ratio, 4),
    }

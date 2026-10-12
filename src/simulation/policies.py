"""Relay selection policies for circuit construction and reliability simulation."""

import logging
from typing import Dict, Optional, Union
import numpy as np
import pandas as pd

from src.utils.math_utils import normalize_distribution

logger = logging.getLogger(__name__)

SUPPORTED_POLICIES = [
    "bandwidth",
    "stable_only",
    "uptime_7d",
    "risk_weighted",
    "risk_stable",
]


def compute_policy_weights(
    bw: np.ndarray,
    p_hat: Optional[np.ndarray] = None,
    flags: Optional[Union[pd.DataFrame, Dict[str, np.ndarray]]] = None,
    availability_7d: Optional[np.ndarray] = None,
    policy: str = "bandwidth",
    alpha: float = 0.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Computes normalized relay selection distribution pi for a single consensus hour.

    Parameters
    ----------
    bw : np.ndarray
        Array of relay consensus bandwidth weights (b_i >= 0).
    p_hat : Optional[np.ndarray]
        Array of predicted departure probabilities (p_hat_i in [0, 1]).
    flags : Optional[Union[pd.DataFrame, Dict[str, np.ndarray]]]
        Flag indicators, including 'flag_stable' or 'stable'.
    availability_7d : Optional[np.ndarray]
        7-day rolling uptime / availability in [0, 1].
    policy : str
        Selection policy:
        - 'bandwidth': pi_i proportional to b_i
        - 'stable_only': pi_i proportional to b_i * 1[Stable in flags]
        - 'uptime_7d': pi_i proportional to b_i * availability_7d_i
        - 'risk_weighted': pi_i proportional to b_i * (1 - p_hat_i)^alpha
        - 'risk_stable': pi_i proportional to b_i * (1 - p_hat_i)^alpha * 1[Stable in flags]
    alpha : float
        Risk weighting exponent (alpha >= 0). Default is 0.0.
    eps : float
        Numerical tolerance for zero-weight fallbacks.

    Returns
    -------
    np.ndarray
        Normalized selection probability distribution pi summing to 1.0.
    """
    if policy not in SUPPORTED_POLICIES:
        raise ValueError(
            f"Unsupported policy '{policy}'. Supported policies: {SUPPORTED_POLICIES}"
        )

    b = np.asarray(bw, dtype=np.float64)
    b = np.maximum(b, 0.0)
    n = len(b)

    if n == 0:
        return np.array([], dtype=np.float64)

    # Base weights
    weights = b.copy()

    # Extract Stable flag if needed
    stable_mask = None
    if policy in ("stable_only", "risk_stable"):
        if flags is None:
            raise ValueError(f"Policy '{policy}' requires flags parameter with 'flag_stable'.")
        if isinstance(flags, pd.DataFrame):
            if "flag_stable" in flags.columns:
                stable_mask = flags["flag_stable"].values.astype(bool)
            elif "stable" in flags.columns:
                stable_mask = flags["stable"].values.astype(bool)
            else:
                raise KeyError("Neither 'flag_stable' nor 'stable' found in flags DataFrame.")
        elif isinstance(flags, dict):
            if "flag_stable" in flags:
                stable_mask = np.asarray(flags["flag_stable"], dtype=bool)
            elif "stable" in flags:
                stable_mask = np.asarray(flags["stable"], dtype=bool)
            else:
                raise KeyError("Neither 'flag_stable' nor 'stable' found in flags dict.")
        else:
            stable_mask = np.asarray(flags, dtype=bool)

    if policy == "bandwidth":
        # pi_i proportional to b_i
        pass

    elif policy == "stable_only":
        # pi_i proportional to b_i * 1[Stable]
        weights = weights * stable_mask.astype(np.float64)

    elif policy == "uptime_7d":
        # pi_i proportional to b_i * availability_7d_i
        if availability_7d is None:
            raise ValueError("Policy 'uptime_7d' requires availability_7d array.")
        u = np.asarray(availability_7d, dtype=np.float64)
        u = np.clip(u, 0.0, 1.0)
        weights = weights * u

    elif policy == "risk_weighted":
        # pi_i proportional to b_i * (1 - p_hat_i)^alpha
        if p_hat is None:
            raise ValueError("Policy 'risk_weighted' requires p_hat array.")
        p = np.asarray(p_hat, dtype=np.float64)
        p = np.clip(p, 0.0, 1.0)
        survival_factor = np.maximum(1.0 - p, 0.0)
        if alpha == 0.0:
            risk_penalty = np.ones(n, dtype=np.float64)
        else:
            risk_penalty = survival_factor ** float(alpha)
        weights = weights * risk_penalty

    elif policy == "risk_stable":
        # pi_i proportional to b_i * (1 - p_hat_i)^alpha * 1[Stable]
        if p_hat is None:
            raise ValueError("Policy 'risk_stable' requires p_hat array.")
        p = np.asarray(p_hat, dtype=np.float64)
        p = np.clip(p, 0.0, 1.0)
        survival_factor = np.maximum(1.0 - p, 0.0)
        if alpha == 0.0:
            risk_penalty = np.ones(n, dtype=np.float64)
        else:
            risk_penalty = survival_factor ** float(alpha)
        weights = weights * risk_penalty * stable_mask.astype(np.float64)

    # Normalize weights into probability distribution
    total = np.sum(weights)
    if total <= eps:
        logger.warning(
            f"Policy '{policy}' (alpha={alpha}) produced zero total weight across {n} relays. "
            "Falling back to uniform distribution."
        )
        return np.full(n, 1.0 / n, dtype=np.float64)

    return weights / total

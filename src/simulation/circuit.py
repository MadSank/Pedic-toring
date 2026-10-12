"""Circuit reliability calculation and Monte Carlo circuit simulation."""

from typing import Dict, Any, Optional, Sequence, Tuple
import numpy as np

from src.utils.math_utils import (
    circuit_failure_probability,
    circuit_failure_probability_general,
)


def calculate_circuit_failure(
    pi: np.ndarray,
    y_actual: np.ndarray,
    hops: int = 3,
) -> Dict[str, float]:
    """
    Computes exact analytical circuit failure metrics for a single consensus hour snapshot.

    Assumptions (Paper Simplification):
    - 3-hop circuit (Guard -> Middle -> Exit).
    - Hops are drawn independently with replacement from the consensus relay pool.
    - A circuit fails if ANY of its hops departs (y_actual = 1) during the forecasting horizon.

    Parameters
    ----------
    pi : np.ndarray
        Normalized relay selection distribution (sum(pi) == 1.0).
    y_actual : np.ndarray
        Binary departure outcome (1.0 if relay departed, 0.0 if present throughout).
    hops : int
        Number of circuit hops (default 3).

    Returns
    -------
    Dict[str, float]
        Dictionary with:
        - single_position_failure: f = sum(pi * y)
        - single_position_survival: 1 - f
        - circuit_failure_rate: P_fail = 1 - (1 - f)^hops
        - circuit_survival_rate: (1 - f)^hops
    """
    p = np.asarray(pi, dtype=np.float64)
    y = np.asarray(y_actual, dtype=np.float64)

    if len(p) == 0 or len(p) != len(y):
        raise ValueError("pi and y_actual must be non-empty and of equal length.")

    # f = sum(pi_i * y_i)
    f_single = float(np.sum(p * y))
    f_single = float(np.clip(f_single, 0.0, 1.0))
    s_single = 1.0 - f_single

    p_fail = circuit_failure_probability(f_single, hops=hops)
    s_circuit = 1.0 - p_fail

    return {
        "single_position_failure": round(f_single, 6),
        "single_position_survival": round(s_single, 6),
        "circuit_failure_rate": round(p_fail, 6),
        "circuit_survival_rate": round(s_circuit, 6),
    }


def calculate_circuit_failure_general(
    pi_positions: Sequence[np.ndarray],
    y_actual: np.ndarray,
) -> Dict[str, float]:
    """
    Computes general multi-position circuit failure where positions have distinct distributions
    (e.g., Guard-flag filtered for Guard, Exit-flag filtered for Exit).
    """
    y = np.asarray(y_actual, dtype=np.float64)
    p_fail = circuit_failure_probability_general(pi_positions, y)
    s_circuit = 1.0 - p_fail

    pos_failures = []
    for pi_k in pi_positions:
        f_k = float(np.sum(np.asarray(pi_k, dtype=np.float64) * y))
        pos_failures.append(round(float(np.clip(f_k, 0.0, 1.0)), 6))

    return {
        "position_failure_rates": pos_failures,
        "circuit_failure_rate": round(p_fail, 6),
        "circuit_survival_rate": round(s_circuit, 6),
    }


def simulate_circuit_sampling(
    pi: np.ndarray,
    y_actual: np.ndarray,
    num_circuits: int = 10000,
    hops: int = 3,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Performs Monte Carlo circuit construction to simulate discrete circuit draws
    and estimate empirical circuit failure rates with confidence intervals.

    Parameters
    ----------
    pi : np.ndarray
        Selection distribution.
    y_actual : np.ndarray
        Ground-truth relay departure outcomes.
    num_circuits : int
        Number of circuits to sample (default 10,000).
    hops : int
        Relays per circuit (default 3).
    random_seed : int
        RNG seed for reproducibility.

    Returns
    -------
    Dict[str, Any]
        Empirical failure rate, standard error, and 95% confidence intervals.
    """
    p = np.asarray(pi, dtype=np.float64)
    y = np.asarray(y_actual, dtype=np.float64)
    n_relays = len(p)

    rng = np.random.default_rng(random_seed)

    # Sample relays for each hop across all circuits: shape (num_circuits, hops)
    chosen_indices = rng.choice(n_relays, size=(num_circuits, hops), p=p, replace=True)

    # Check if any relay in each circuit departed (y == 1)
    relay_departed = y[chosen_indices]  # shape (num_circuits, hops)
    circuit_failed = np.any(relay_departed == 1.0, axis=1)  # shape (num_circuits,)

    emp_fail_rate = float(np.mean(circuit_failed))
    std_err = float(np.sqrt((emp_fail_rate * (1.0 - emp_fail_rate)) / num_circuits))
    ci_95_low = max(0.0, emp_fail_rate - 1.96 * std_err)
    ci_95_high = min(1.0, emp_fail_rate + 1.96 * std_err)

    return {
        "num_circuits_sampled": num_circuits,
        "empirical_failure_rate": round(emp_fail_rate, 6),
        "standard_error": round(std_err, 6),
        "ci_95_low": round(ci_95_low, 6),
        "ci_95_high": round(ci_95_high, 6),
    }

"""Unit tests for general circuit failure probability with position-specific selection distributions."""

import numpy as np
import pytest
from src.utils.math_utils import (
    circuit_failure_probability,
    circuit_failure_probability_general,
)


def test_circuit_failure_general_hand_calculated():
    # 3 relays, relay 0 departs (y=1), relays 1 and 2 stay (y=0)
    y = np.array([1, 0, 0])
    
    # Position 1 (Guard): f_G = 0.1, survival S_G = 0.9
    pi_guard = np.array([0.1, 0.4, 0.5])
    # Position 2 (Middle): f_M = 0.2, survival S_M = 0.8
    pi_middle = np.array([0.2, 0.5, 0.3])
    # Position 3 (Exit): f_E = 0.3, survival S_E = 0.7
    pi_exit = np.array([0.3, 0.3, 0.4])
    
    # Hand calculation:
    # S_circuit = 0.9 * 0.8 * 0.7 = 0.504
    # P_fail = 1 - 0.504 = 0.496
    p_fail = circuit_failure_probability_general([pi_guard, pi_middle, pi_exit], y)
    assert np.isclose(p_fail, 0.496)


def test_circuit_failure_general_equivalence_when_positions_equal():
    # When all 3 positions have identical distributions pi and failure rate f:
    # P_fail should match circuit_failure_probability(f, hops=3) exactly.
    y = np.array([1, 0, 1, 0])
    pi = np.array([0.1, 0.4, 0.2, 0.3])
    # f = 0.1*1 + 0.4*0 + 0.2*1 + 0.3*0 = 0.3
    f_single = float(np.sum(pi * y))
    assert np.isclose(f_single, 0.3)
    
    p_fail_simplified = circuit_failure_probability(f_single, hops=3)
    p_fail_general = circuit_failure_probability_general([pi, pi, pi], y)
    
    # 1 - (1 - 0.3)^3 = 1 - 0.343 = 0.657
    assert np.isclose(p_fail_simplified, 0.657)
    assert np.isclose(p_fail_general, 0.657)
    assert np.isclose(p_fail_simplified, p_fail_general)


def test_circuit_failure_general_edge_cases():
    y = np.array([0, 0, 0])  # No relays depart
    pi = np.array([0.33, 0.33, 0.34])
    assert np.isclose(circuit_failure_probability_general([pi, pi, pi], y), 0.0)

    y_all_fail = np.array([1, 1, 1])  # All relays depart
    assert np.isclose(circuit_failure_probability_general([pi, pi, pi], y_all_fail), 1.0)

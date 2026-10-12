"""Deterministic unit tests for relay selection policies."""

import numpy as np
import pandas as pd
import pytest

from src.simulation.policies import compute_policy_weights, SUPPORTED_POLICIES


def test_bandwidth_policy_proportional_and_normalized():
    bw = np.array([100.0, 200.0, 300.0])
    pi = compute_policy_weights(bw=bw, policy="bandwidth")
    expected = np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0])
    np.testing.assert_allclose(pi, expected)
    assert np.isclose(np.sum(pi), 1.0)


def test_stable_only_policy_masks_unstable_relays():
    bw = np.array([100.0, 200.0, 300.0])
    flags = pd.DataFrame({"flag_stable": [1, 0, 1]})
    pi = compute_policy_weights(bw=bw, flags=flags, policy="stable_only")
    
    # Relay 1 is unstable -> weight is 0. Total stable bw = 100 + 300 = 400
    expected = np.array([100.0 / 400.0, 0.0, 300.0 / 400.0])
    np.testing.assert_allclose(pi, expected)
    assert pi[1] == 0.0
    assert np.isclose(np.sum(pi), 1.0)


def test_uptime_7d_policy_weights():
    bw = np.array([1000.0, 1000.0])
    avail = np.array([1.0, 0.5])
    pi = compute_policy_weights(bw=bw, availability_7d=avail, policy="uptime_7d")
    # Weights: 1000*1.0 = 1000, 1000*0.5 = 500. Total = 1500
    expected = np.array([1000.0 / 1500.0, 500.0 / 1500.0])
    np.testing.assert_allclose(pi, expected)


def test_risk_weighted_alpha_zero_reduces_to_bandwidth():
    bw = np.array([100.0, 200.0, 300.0])
    p_hat = np.array([0.9, 0.5, 0.1])
    # When alpha = 0, (1 - p_hat)^0 = 1.0, exact bandwidth proportions
    pi = compute_policy_weights(bw=bw, p_hat=p_hat, policy="risk_weighted", alpha=0.0)
    expected = np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0])
    np.testing.assert_allclose(pi, expected)


def test_risk_weighted_penalizes_high_risk():
    bw = np.array([1000.0, 1000.0])
    # Relay 0 has low departure risk (0.1 -> survival 0.9)
    # Relay 1 has high departure risk (0.8 -> survival 0.2)
    p_hat = np.array([0.1, 0.8])
    pi_alpha_1 = compute_policy_weights(bw=bw, p_hat=p_hat, policy="risk_weighted", alpha=1.0)
    assert pi_alpha_1[0] > pi_alpha_1[1]
    
    # As alpha increases, high risk relay weight vanishes exponentially
    pi_alpha_4 = compute_policy_weights(bw=bw, p_hat=p_hat, policy="risk_weighted", alpha=4.0)
    assert pi_alpha_4[0] > pi_alpha_1[0]
    assert pi_alpha_4[1] < pi_alpha_1[1]


def test_certain_departure_relay_gets_zero_weight():
    bw = np.array([500.0, 500.0])
    p_hat = np.array([0.2, 1.0])  # Relay 1 is guaranteed to depart
    pi = compute_policy_weights(bw=bw, p_hat=p_hat, policy="risk_weighted", alpha=2.0)
    assert pi[1] == 0.0
    assert pi[0] == 1.0


def test_zero_weight_fallback_to_uniform():
    bw = np.array([100.0, 200.0])
    flags = pd.DataFrame({"flag_stable": [0, 0]})  # No stable relays!
    pi = compute_policy_weights(bw=bw, flags=flags, policy="stable_only")
    # Falls back gracefully to uniform [0.5, 0.5]
    np.testing.assert_allclose(pi, np.array([0.5, 0.5]))


def test_unsupported_policy_raises_valueerror():
    with pytest.raises(ValueError):
        compute_policy_weights(bw=np.array([100.0]), policy="non_existent_policy")

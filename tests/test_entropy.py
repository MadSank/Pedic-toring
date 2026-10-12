"""Deterministic unit tests for Shannon entropy and effective candidate sets."""

import numpy as np
import pytest

from src.simulation.entropy import compute_distribution_entropy, compute_entropy_loss


def test_shannon_entropy_uniform_distribution():
    # 4 relays equally likely: H = log2(4) = 2.0 bits, N_eff = 4.0
    pi = np.array([0.25, 0.25, 0.25, 0.25])
    metrics = compute_distribution_entropy(pi)
    assert np.isclose(metrics["entropy"], 2.0)
    assert np.isclose(metrics["effective_candidates"], 4.0)
    assert np.isclose(metrics["normalized_entropy"], 1.0)


def test_shannon_entropy_single_deterministic_relay():
    # Only 1 relay: H = 0.0 bits, N_eff = 1.0
    pi = np.array([1.0, 0.0, 0.0])
    metrics = compute_distribution_entropy(pi)
    assert np.isclose(metrics["entropy"], 0.0)
    assert np.isclose(metrics["effective_candidates"], 1.0)


def test_shannon_entropy_analytical_two_elements():
    # 2 relays with [0.75, 0.25]:
    # H = -(0.75 * log2(0.75) + 0.25 * log2(0.25))
    # = -(0.75 * (-0.415037) + 0.25 * (-2)) = 0.311278 + 0.5 = 0.811278
    pi = np.array([0.75, 0.25])
    metrics = compute_distribution_entropy(pi)
    expected_h = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert np.isclose(metrics["entropy"], expected_h, atol=1e-4)


def test_entropy_loss_calculation():
    # Baseline H = 3.0 bits (8 candidates), Policy H = 2.0 bits (4 candidates)
    loss = compute_entropy_loss(3.0, 2.0)
    assert np.isclose(loss["entropy_loss"], 1.0)
    assert np.isclose(loss["relative_entropy_loss"], 1.0 / 3.0, atol=1e-4)
    assert np.isclose(loss["candidate_ratio"], 0.5)  # 4 / 8 = 0.5

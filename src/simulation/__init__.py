"""Tor circuit reliability and anonymity trade-off simulation engine."""

from src.simulation.policies import compute_policy_weights, SUPPORTED_POLICIES
from src.simulation.circuit import (
    calculate_circuit_failure,
    calculate_circuit_failure_general,
    simulate_circuit_sampling,
)
from src.simulation.entropy import compute_distribution_entropy, compute_entropy_loss
from src.simulation.tradeoff import (
    run_circuit_simulation_for_horizon,
    SIMULATION_ASSUMPTIONS,
)

__all__ = [
    "compute_policy_weights",
    "SUPPORTED_POLICIES",
    "calculate_circuit_failure",
    "calculate_circuit_failure_general",
    "simulate_circuit_sampling",
    "compute_distribution_entropy",
    "compute_entropy_loss",
    "run_circuit_simulation_for_horizon",
    "SIMULATION_ASSUMPTIONS",
]

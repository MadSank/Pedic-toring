"""Pytest fixtures and configuration."""

import pytest
import numpy as np


@pytest.fixture(autouse=True)
def set_random_seed():
    """Ensure deterministic random seed across tests."""
    np.random.seed(42)

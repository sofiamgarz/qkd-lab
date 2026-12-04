"""The Qiskit circuits must agree with the probability-level simulations."""

import numpy as np
import pytest

pytest.importorskip("qiskit_aer")

from qkdlab.circuits import (  # noqa: E402
    chsh_on_simulator,
    run_bb84_circuit,
    swapping_chsh,
    teleportation_fidelity,
)


def test_bb84_circuit_error_rates():
    assert run_bb84_circuit(200, seed=1)["qber"] == 0.0
    tapped = run_bb84_circuit(400, eve=True, seed=2)["qber"]
    assert 0.15 < tapped < 0.35  # 25% expected


def test_chsh_circuit_reaches_tsirelson():
    assert chsh_on_simulator(shots=8192, seed=3)["S"] == pytest.approx(2 * np.sqrt(2), abs=0.06)


def test_teleportation_is_perfect_without_noise():
    assert teleportation_fidelity(trials=8, shots=256, seed=4) == 1.0


def test_entanglement_swapping_violates_chsh():
    assert swapping_chsh(shots=4096, seed=5) > 2.6

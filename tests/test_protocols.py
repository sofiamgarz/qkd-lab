import numpy as np
import pytest

from qkdlab.bb84 import Channel, expected_qber, measure, run
from qkdlab.entanglement import bbm92_key, chsh_experiment, tsirelson_bound
from qkdlab.info import h2, toeplitz_hash, von_neumann
from qkdlab.photonics import (
    Setup,
    best_rate,
    max_distance,
    multi_photon_probability,
    plob_bound,
    poisson,
    rate_decoy,
    rate_no_decoy,
    rate_single_photon_source,
    repeater_chain_bound,
)
from qkdlab.protocol import SHOR_PRESKILL_THRESHOLD, exchange, secret_fraction, xor_pairs
from qkdlab.qrng import (
    beam_splitter_bits,
    beam_splitter_probabilities,
    bias,
    certified_bits,
    chsh_min_entropy,
)
from qkdlab.reconciliation import cascade, efficiency, parity_pairs

# --- information theory ---------------------------------------------------------------


def test_binary_entropy_values():
    assert h2(0.5) == pytest.approx(1.0)
    assert h2(0.0) == 0.0 and h2(1.0) == 0.0
    assert h2(0.11) == pytest.approx(0.4999, abs=1e-3)


def test_shor_preskill_threshold_is_where_the_key_vanishes():
    assert 1 - 2 * h2(SHOR_PRESKILL_THRESHOLD) == pytest.approx(0, abs=1e-5)
    assert secret_fraction(0.12) == 0.0 and secret_fraction(0.0) == 1.0


def test_toeplitz_is_linear_and_compresses():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 2, 64), rng.integers(0, 2, 64)
    seed = rng.integers(0, 2, 32 + 64 - 1)
    hx, hy, hxy = (toeplitz_hash(v, 32, seed) for v in (x, y, x ^ y))
    assert len(hx) == 32
    assert np.array_equal(hxy, hx ^ hy)  # linear over GF(2)


def test_von_neumann_removes_bias():
    rng = np.random.default_rng(1)
    bits = (rng.random(200_000) < 0.8).astype(int)
    out = von_neumann(bits)
    assert abs(out.mean() - 0.5) < 0.01
    assert len(out) == pytest.approx(len(bits) / 2 * 2 * 0.8 * 0.2, rel=0.05)


# --- BB84 -------------------------------------------------------------------------------


def test_same_basis_measurement_is_deterministic():
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, 1000)
    bases = rng.integers(0, 2, 1000)
    assert np.array_equal(measure(bits, bases, bases, rng), bits)
    other = measure(bits, bases, 1 - bases, rng)
    assert 0.45 < np.mean(other == bits) < 0.55


def test_sifting_keeps_half_and_no_eve_means_no_errors():
    r = run(20_000, seed=3)
    assert 0.48 < len(r.sifted) / 20_000 < 0.52
    assert r.qber == 0.0


@pytest.mark.parametrize("fraction", [0.2, 0.6, 1.0])
def test_intercept_resend_error_rate(fraction):
    r = run(60_000, Channel(eve_fraction=fraction), seed=4)
    assert r.qber == pytest.approx(expected_qber(fraction), abs=0.01)


def test_loss_only_shrinks_the_key():
    r = run(20_000, Channel(loss=0.9), seed=5)
    assert r.qber == 0.0 and len(r.sifted) < 0.07 * 20_000


# --- reconciliation and privacy amplification ---------------------------------------------


@pytest.mark.parametrize("q", [0.01, 0.05, 0.09])
def test_cascade_fixes_every_error_near_the_shannon_limit(q):
    r = run(30_000, Channel(flip_probability=q), seed=6)
    rec = cascade(r.sifted_alice, r.sifted_bob, r.qber, seed=1)
    assert rec.residual_errors == 0
    assert 1.0 < efficiency(rec.leaked_bits, len(r.sifted), r.qber) < 1.35


def test_parity_pairs_corrects_but_shrinks():
    r = run(30_000, Channel(flip_probability=0.03), seed=7)
    rec = parity_pairs(r.sifted_alice, r.sifted_bob, seed=2)
    assert rec.residual_errors == 0
    assert len(rec.alice) < 0.15 * len(r.sifted)


def test_xor_pairs_halves():
    assert np.array_equal(xor_pairs(np.array([0, 1, 1, 1, 0, 0])), [1, 0, 0])


def test_full_exchange_gives_identical_keys_and_blinds_eve():
    k = exchange(30_000, Channel(eve_fraction=0.2, flip_probability=0.01), seed=8)
    assert not k.aborted and k.final_length > 1000
    assert np.array_equal(k.alice_key, k.bob_key)
    assert k.eve_agreement_before > 0.53
    assert abs(k.eve_agreement_after - 0.5) < 0.03


def test_full_intercept_aborts():
    assert exchange(20_000, Channel(eve_fraction=1.0), seed=9).aborted


# --- photonics ----------------------------------------------------------------------------


def test_poisson_and_multiphoton():
    assert sum(poisson(0.5, n) for n in range(30)) == pytest.approx(1)
    assert multi_photon_probability(0.1) == pytest.approx(1 - 1.1 * np.exp(-0.1))


def test_decoy_distance_matches_ma_qi_zhao_lo():
    # Ma, Qi, Zhao, Lo (2005), GYS parameters, f = 1.22: asymptotic decoy limit 142.05 km
    assert max_distance(rate_decoy) == pytest.approx(142.05, abs=1.0)


def test_ordering_of_sources():
    s = Setup()
    assert (
        max_distance(rate_no_decoy)
        < max_distance(rate_decoy)
        < max_distance(rate_single_photon_source)
    )
    _, mu = best_rate(rate_decoy, 50, s)
    assert 0.3 < mu < 0.7  # optimal signal intensity is about 0.5 with decoys


def test_repeaters_beat_the_repeaterless_bound():
    assert repeater_chain_bound(200, 1) > plob_bound(200)
    assert repeater_chain_bound(200, 0) == pytest.approx(plob_bound(200))


# --- entanglement and QRNG ------------------------------------------------------------------


def test_chsh_quantum_classical_and_eve():
    assert chsh_experiment(200_000, seed=1).s == pytest.approx(tsirelson_bound(), abs=0.03)
    assert chsh_experiment(200_000, model="lhv", seed=2).s <= 2.03
    assert chsh_experiment(200_000, eve_fraction=1.0, seed=3).s == pytest.approx(
        np.sqrt(2), abs=0.03
    )


def test_bbm92_qber_from_visibility():
    a, b = bbm92_key(100_000, visibility=0.9, seed=4)
    assert np.mean(a != b) == pytest.approx(0.05, abs=0.005)


def test_beam_splitter_is_fifty_fifty_and_detectors_bias_it():
    assert np.allclose(beam_splitter_probabilities(), [0.5, 0.5])
    assert bias(beam_splitter_bits(100_000, seed=5)) < 0.01
    assert bias(beam_splitter_bits(100_000, efficiency=(0.8, 0.4), seed=6)) > 0.1


def test_device_independent_entropy_bound():
    assert chsh_min_entropy(2.0) == pytest.approx(0)
    assert chsh_min_entropy(2 * np.sqrt(2)) == pytest.approx(1)
    # Pironio et al. 2010 measured I = 2.414: asymptotically 0.203 bits per run. Their 3,016
    # events gave > 42 certified bits (0.014 per run) because of finite-statistics penalties.
    assert chsh_min_entropy(2.414) == pytest.approx(0.2034, abs=1e-3)
    out = certified_bits(np.random.default_rng(7).integers(0, 2, 1000), 2.6, seed=1)
    assert len(out) == int(1000 * chsh_min_entropy(2.6))

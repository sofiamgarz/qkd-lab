"""BB84 (Bennett and Brassard, 1984), simulated photon by photon.

Alice encodes each bit in one of two polarisation bases:

    rectilinear (+):  0 -> |H>,  1 -> |V>
    diagonal    (x):  0 -> |D>,  1 -> |A>       |D>, |A> = (|H> +- |V>) / sqrt(2)

The bases are *mutually unbiased*: |<H|D>|^2 = 1/2. Measuring a diagonal
photon in the rectilinear basis gives a perfectly random answer and destroys
the original value. Bob measures each photon in a random basis; afterwards
they publicly compare bases (never bits) and keep only the positions where the
bases matched ("sifting"), about half of them.

An eavesdropper cannot copy an unknown photon (no-cloning theorem), so the
best she can do naively is intercept-resend: measure in a random basis and
send a fresh photon. Half the time she guesses the wrong basis, and then Bob's
result is random, so she causes an error on 1/2 x 1/2 = 25% of the sifted bits
she touched. Alice and Bob detect her by comparing a random sample of their
sifted key: the quantum bit error rate (QBER).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RECTILINEAR, DIAGONAL = 0, 1


@dataclass(frozen=True)
class Channel:
    eve_fraction: float = 0.0  # share of photons Eve intercepts and resends
    flip_probability: float = 0.0  # errors from optics and detectors, independent of Eve
    loss: float = 0.0  # probability a photon never reaches Bob's detector


@dataclass
class BB84Run:
    alice_bits: np.ndarray
    alice_bases: np.ndarray
    bob_bases: np.ndarray
    bob_bits: np.ndarray  # -1 where nothing was detected
    eve_bits: np.ndarray  # -1 where Eve did not intercept
    eve_bases: np.ndarray
    sifted: np.ndarray = field(init=False)  # indices with matching bases and a detection

    def __post_init__(self) -> None:
        detected = self.bob_bits >= 0
        self.sifted = np.flatnonzero(detected & (self.alice_bases == self.bob_bases))

    @property
    def sifted_alice(self) -> np.ndarray:
        return self.alice_bits[self.sifted]

    @property
    def sifted_bob(self) -> np.ndarray:
        return self.bob_bits[self.sifted]

    @property
    def qber(self) -> float:
        if len(self.sifted) == 0:
            return float("nan")
        return float(np.mean(self.sifted_alice != self.sifted_bob))


def measure(bits: np.ndarray, prep_bases: np.ndarray, meas_bases: np.ndarray, rng) -> np.ndarray:
    """Outcome of measuring photons prepared as (bit, basis) in another basis.

    Same basis: the bit comes back unchanged. Different (mutually unbiased)
    basis: the outcome is a fair coin, as |<H|D>|^2 = 1/2.
    """
    random_bits = rng.integers(0, 2, size=len(bits))
    return np.where(prep_bases == meas_bases, bits, random_bits)


def run(n: int, channel: Channel = Channel(), seed: int | None = None) -> BB84Run:
    rng = np.random.default_rng(seed)
    alice_bits = rng.integers(0, 2, n)
    alice_bases = rng.integers(0, 2, n)
    bob_bases = rng.integers(0, 2, n)

    # what travels on the fibre: (bit, basis) of the photon currently in flight
    photon_bits, photon_bases = alice_bits.copy(), alice_bases.copy()
    eve_bits = np.full(n, -1)
    eve_bases = np.full(n, -1)
    tapped = rng.random(n) < channel.eve_fraction
    if tapped.any():
        eb = rng.integers(0, 2, tapped.sum())
        eve_bits[tapped] = measure(alice_bits[tapped], alice_bases[tapped], eb, rng)
        eve_bases[tapped] = eb
        photon_bits[tapped] = eve_bits[tapped]  # she resends what she saw ...
        photon_bases[tapped] = eb  # ... in the basis she used

    bob_bits = measure(photon_bits, photon_bases, bob_bases, rng)
    flips = rng.random(n) < channel.flip_probability
    bob_bits = np.where(flips, 1 - bob_bits, bob_bits)
    lost = rng.random(n) < channel.loss
    bob_bits = np.where(lost, -1, bob_bits)
    return BB84Run(alice_bits, alice_bases, bob_bases, bob_bits, eve_bits, eve_bases)


def estimate_qber(
    run_: BB84Run, sample_fraction: float = 0.1, seed: int | None = None
) -> tuple[float, np.ndarray]:
    """Publicly compare a random sample of the sifted key; return (QBER estimate, kept indices).

    The compared bits are revealed, so they are discarded from the key.
    """
    rng = np.random.default_rng(seed)
    m = len(run_.sifted)
    sample = rng.random(m) < sample_fraction
    a, b = run_.sifted_alice, run_.sifted_bob
    estimate = float(np.mean(a[sample] != b[sample])) if sample.any() else float("nan")
    return estimate, np.flatnonzero(~sample)


def expected_qber(eve_fraction: float, flip_probability: float = 0.0) -> float:
    """Intercept-resend adds 25% errors on the tapped share; independent flips add on top."""
    e = eve_fraction / 4
    return e * (1 - flip_probability) + (1 - e) * flip_probability

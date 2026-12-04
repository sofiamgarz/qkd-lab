"""Quantum random number generators: a beam splitter, and randomness certified by Bell's theorem.

1. Beam-splitter QRNG. A single photon meets a 50:50 beam splitter,

       U_BS = 1/sqrt(2) [[1, i], [i, 1]]

   and is detected at output 0 or 1 with probability 1/2 each. Real
   detectors differ in efficiency and have dark counts, so the raw bits are
   biased and a randomness extractor is needed. Worse, you must *trust* the
   device: a broken or tampered source could output a predictable sequence
   that still passes statistical tests.

2. Device-independent QRNG (Pironio et al., 2010). If two separated boxes
   violate the CHSH inequality, their outputs cannot have been predetermined,
   whatever is inside the boxes. The violation S alone bounds the min-entropy
   per run:

       H_min >= 1 - log2(1 + sqrt(2 - S^2 / 4))

   which is 0 at the classical limit S = 2 and 1 bit at S = 2 sqrt(2). One
   number certifies the randomness; nothing inside needs to be characterised.
"""

from __future__ import annotations

import numpy as np

from .info import min_entropy, toeplitz_hash, von_neumann

BEAM_SPLITTER = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)


def beam_splitter_probabilities(unitary: np.ndarray = BEAM_SPLITTER) -> np.ndarray:
    """Output probabilities for one photon entering port 0."""
    return np.abs(unitary @ np.array([1, 0])) ** 2


def beam_splitter_bits(
    n: int,
    efficiency: tuple[float, float] = (1.0, 1.0),
    dark_count: tuple[float, float] = (0.0, 0.0),
    seed: int | None = None,
) -> np.ndarray:
    """Raw bits from a beam-splitter QRNG with imperfect detectors.

    Each time slot: the photon goes to port 0 or 1 (prob 1/2), is detected with
    that detector's efficiency, and either detector may also fire by itself
    (dark count). Slots with no click are discarded; double clicks are
    assigned at random (a common convention).
    """
    rng = np.random.default_rng(seed)
    port = rng.integers(0, 2, n)
    eff = np.asarray(efficiency)
    dark = np.asarray(dark_count)
    click0 = ((port == 0) & (rng.random(n) < eff[0])) | (rng.random(n) < dark[0])
    click1 = ((port == 1) & (rng.random(n) < eff[1])) | (rng.random(n) < dark[1])
    bits = np.where(click1 & ~click0, 1, 0)
    double = click0 & click1
    bits[double] = rng.integers(0, 2, double.sum())
    return bits[click0 | click1]


def bias(bits: np.ndarray) -> float:
    return float(abs(np.mean(bits) - 0.5))


def raw_min_entropy(bits: np.ndarray) -> float:
    p1 = float(np.mean(bits))
    return min_entropy(np.array([p1, 1 - p1]))


def chsh_min_entropy(s: float | np.ndarray) -> float | np.ndarray:
    """Pironio et al. (2010) bound on min-entropy per run from the CHSH value S."""
    s = np.clip(np.asarray(s, dtype=float), 2.0, 2 * np.sqrt(2))
    out = 1 - np.log2(1 + np.sqrt(np.maximum(0.0, 2 - s**2 / 4)))
    return float(out) if out.ndim == 0 else out


def certified_bits(outputs: np.ndarray, s: float, seed: int | None = None) -> np.ndarray:
    """Extract the certified randomness from raw Bell-test outputs with a Toeplitz hash."""
    rng = np.random.default_rng(seed)
    m = int(len(outputs) * chsh_min_entropy(s))
    if m == 0:
        return outputs[:0]
    return toeplitz_hash(outputs, m, rng.integers(0, 2, m + len(outputs) - 1))


__all__ = [
    "BEAM_SPLITTER",
    "beam_splitter_bits",
    "beam_splitter_probabilities",
    "bias",
    "certified_bits",
    "chsh_min_entropy",
    "raw_min_entropy",
    "von_neumann",
]

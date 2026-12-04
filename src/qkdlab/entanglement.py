"""Entanglement-based QKD (Ekert 1991, BBM92) and the CHSH Bell test.

A source sends one photon of the polarisation-entangled pair

    |psi-> = (|H>_A |V>_B - |V>_A |H>_B) / sqrt(2)

to Alice and the other to Bob. Measuring with polarisers at angles a and b,
quantum mechanics predicts the correlation

    E(a, b) = P(same) - P(different) = -cos 2(a - b)

so equal angles give perfectly anti-correlated results in *every* basis:
a shared random key that did not exist until it was measured.

CHSH (Clauser, Horne, Shimony and Holt, 1969) combines four settings:

    S = | E(a, b) - E(a, b') + E(a', b) + E(a', b') |

Any local realistic ("hidden variable") theory obeys S <= 2. Quantum
mechanics reaches 2 sqrt(2) (Tsirelson's bound) at a = 0, a' = 45 deg,
b = 22.5 deg, b' = 67.5 deg. In E91 the Bell test doubles as the
eavesdropping check: if Eve measures the photons, the pairs she resends are
no longer entangled and S drops to at most 2.

Imperfections are modelled by the visibility V (Werner state): E -> V E.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHSH_ANGLES = {"a": 0.0, "a'": np.pi / 4, "b": np.pi / 8, "b'": 3 * np.pi / 8}


def correlation(a: float, b: float, visibility: float = 1.0) -> float:
    return -visibility * np.cos(2 * (a - b))


def sample_pairs(
    a: np.ndarray, b: np.ndarray, rng, visibility: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Draw +-1 outcomes for each pair with P(equal) = (1 + E) / 2 and fair marginals."""
    e = correlation(a, b, visibility)
    alice = rng.choice([-1, 1], size=len(a))
    same = rng.random(len(a)) < (1 + e) / 2
    return alice, np.where(same, alice, -alice)


def lhv_outcomes(a: np.ndarray, b: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """A local hidden-variable model that reproduces the perfect anti-correlation.

    Each pair carries a hidden polarisation angle lambda; Alice gets
    sign(cos 2(a - lambda)) and Bob the opposite sign for his own angle. It
    matches quantum mechanics at equal angles but its correlations are linear
    in the angle (not a cosine), so it can never exceed S = 2.
    """
    lam = rng.uniform(0, np.pi, size=len(a))
    alice = np.sign(np.cos(2 * (a - lam)))
    bob = -np.sign(np.cos(2 * (b - lam)))
    return alice.astype(int), bob.astype(int)


@dataclass
class ChshResult:
    s: float
    correlations: dict[str, float]
    pairs: int


def chsh_experiment(
    pairs: int,
    visibility: float = 1.0,
    model: str = "quantum",
    eve_fraction: float = 0.0,
    seed: int | None = None,
) -> ChshResult:
    """Run the four CHSH settings with randomly chosen inputs, as in a real experiment."""
    rng = np.random.default_rng(seed)
    choice_a = rng.integers(0, 2, pairs)
    choice_b = rng.integers(0, 2, pairs)
    a = np.where(choice_a == 0, CHSH_ANGLES["a"], CHSH_ANGLES["a'"])
    b = np.where(choice_b == 0, CHSH_ANGLES["b"], CHSH_ANGLES["b'"])
    if model == "quantum":
        alice, bob = sample_pairs(a, b, rng, visibility)
        if eve_fraction:
            # Eve measures both photons in a random basis (0 or 45 deg) and resends product states:
            # the correlation for those pairs falls to E = -cos2(a-e)cos2(b-e), at most S = sqrt(2)
            tapped = rng.random(pairs) < eve_fraction
            e = rng.choice([0.0, np.pi / 4], size=tapped.sum())
            ea = rng.choice([-1, 1], size=tapped.sum())  # Eve's result on Alice's photon
            pa = (1 + np.cos(2 * (a[tapped] - e))) / 2  # Alice agrees with Eve's state
            alice_t = np.where(rng.random(tapped.sum()) < pa, ea, -ea)
            pb = (1 + np.cos(2 * (b[tapped] - e))) / 2  # Bob's photon is orthogonal to Eve's
            bob_t = np.where(rng.random(tapped.sum()) < pb, -ea, ea)
            alice[tapped], bob[tapped] = alice_t, bob_t
    elif model == "lhv":
        alice, bob = lhv_outcomes(a, b, rng)
    else:
        raise ValueError("model must be 'quantum' or 'lhv'")
    corr = {}
    for ia, na in ((0, "a"), (1, "a'")):
        for ib, nb in ((0, "b"), (1, "b'")):
            mask = (choice_a == ia) & (choice_b == ib)
            corr[f"E({na},{nb})"] = float(np.mean(alice[mask] * bob[mask]))
    s = abs(corr["E(a,b)"] - corr["E(a,b')"] + corr["E(a',b)"] + corr["E(a',b')"])
    return ChshResult(s=s, correlations=corr, pairs=pairs)


def bbm92_key(pairs: int, visibility: float = 1.0, seed: int | None = None):
    """BBM92: both measure in 0 or 45 degrees at random; matching bases give anti-correlated bits.

    Returns (alice_bits, bob_bits) after sifting, with Bob's bits flipped so
    that they should equal Alice's. The QBER is (1 - V) / 2.
    """
    rng = np.random.default_rng(seed)
    ba = rng.choice([0.0, np.pi / 4], size=pairs)
    bb = rng.choice([0.0, np.pi / 4], size=pairs)
    alice, bob = sample_pairs(ba, bb, rng, visibility)
    keep = ba == bb
    return (alice[keep] > 0).astype(int), (bob[keep] < 0).astype(int)


def tsirelson_bound() -> float:
    return 2 * np.sqrt(2)

"""The whole BB84 pipeline: send, sift, estimate the error rate, correct, amplify privacy.

    photons --> sifting --> QBER check --> error correction --> privacy amplification --> key
       n        ~n/2       abort if Q      Cascade leaks         shrink by what Eve
                           > threshold     ~1.15 n h(Q) bits     could know: n h(Q)

Asymptotic secure key fraction (Shor and Preskill, 2000), with error
correction of efficiency f:

    r = 1 - f h(Q) - h(Q)

The first h(Q) pays for error correction, the second removes Eve's possible
information (in BB84, the phase error rate equals the bit error rate Q). With
f = 1, r = 1 - 2 h(Q) hits zero at Q ~ 11%: above that, no key is possible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bb84 import BB84Run, Channel, estimate_qber, run
from .info import h2, toeplitz_hash
from .reconciliation import cascade

SHOR_PRESKILL_THRESHOLD = 0.110028  # root of 1 - 2 h(Q) = 0


def secret_fraction(qber: float, f: float = 1.0) -> float:
    return max(0.0, 1 - f * h2(qber) - h2(qber))


def xor_pairs(bits: np.ndarray) -> np.ndarray:
    """Privacy amplification as in the course notes: replace each pair by its XOR.

    If Eve guesses each bit with error e, she guesses the XOR with error
    2e(1 - e), which is larger. Simple, but it always halves the key whether or
    not Eve was there; universal hashing removes exactly what is needed.
    """
    pairs = bits[: len(bits) // 2 * 2].reshape(-1, 2)
    return pairs[:, 0] ^ pairs[:, 1]


@dataclass
class KeyExchange:
    sent: int
    sifted: int
    qber_estimate: float
    qber_true: float
    after_sampling: int
    leaked: int
    residual_errors: int
    final_length: int
    alice_key: np.ndarray
    bob_key: np.ndarray
    eve_agreement_before: float  # share of the reconciled key Eve guesses right
    eve_agreement_after: float  # same for the final key (0.5 = no information)
    aborted: bool

    @property
    def key_fraction(self) -> float:
        """Final key bits per sifted bit."""
        return self.final_length / self.sifted if self.sifted else 0.0


def eve_guess(r: BB84Run, positions: np.ndarray, rng) -> np.ndarray:
    """Eve's best guess of Alice's sifted bits: her measurement where she has one, else a coin."""
    guess = r.eve_bits[r.sifted][positions]
    coin = rng.integers(0, 2, len(guess))
    return np.where(guess >= 0, guess, coin)


def exchange(
    n: int,
    channel: Channel = Channel(),
    sample_fraction: float = 0.1,
    security_margin: int = 64,
    abort_threshold: float = SHOR_PRESKILL_THRESHOLD,
    seed: int | None = None,
) -> KeyExchange:
    rng = np.random.default_rng(seed)
    r = run(n, channel, seed=seed)
    q_est, keep = estimate_qber(r, sample_fraction, seed=seed)
    alice = r.sifted_alice[keep]
    bob = r.sifted_bob[keep]
    aborted = not q_est <= abort_threshold
    eve_raw = eve_guess(r, keep, rng)
    if aborted or len(alice) == 0:
        return KeyExchange(
            n,
            len(r.sifted),
            q_est,
            r.qber,
            len(alice),
            0,
            int(np.sum(alice != bob)),
            0,
            alice[:0],
            bob[:0],
            float(np.mean(eve_raw == alice)) if len(alice) else 0.5,
            0.5,
            True,
        )

    rec = cascade(alice, bob, max(q_est, 1e-3), seed=seed)
    # Eve also hears every Cascade parity; her guess is not improved here (a simplification),
    # but the leaked parities are subtracted from the final length below.
    m = len(alice)
    final = math.floor(m * (1 - h2(q_est)) - rec.leaked_bits - security_margin)
    final = max(final, 0)
    seed_bits = rng.integers(0, 2, final + m - 1) if final else np.zeros(0, dtype=np.int64)
    ka = toeplitz_hash(rec.alice, final, seed_bits) if final else rec.alice[:0]
    kb = toeplitz_hash(rec.bob, final, seed_bits) if final else rec.bob[:0]
    ke = toeplitz_hash(eve_raw, final, seed_bits) if final else rec.alice[:0]
    return KeyExchange(
        sent=n,
        sifted=len(r.sifted),
        qber_estimate=q_est,
        qber_true=r.qber,
        after_sampling=m,
        leaked=rec.leaked_bits,
        residual_errors=rec.residual_errors,
        final_length=final,
        alice_key=ka,
        bob_key=kb,
        eve_agreement_before=float(np.mean(eve_raw == rec.alice)),
        eve_agreement_after=float(np.mean(ke == ka)) if final else 0.5,
        aborted=False,
    )

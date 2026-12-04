"""Information-theory helpers shared by every protocol."""

from __future__ import annotations

import numpy as np


def h2(p: float | np.ndarray) -> float | np.ndarray:
    """Binary entropy h(p) = -p log2 p - (1-p) log2(1-p), with h(0) = h(1) = 0."""
    p = np.clip(np.asarray(p, dtype=float), 1e-300, 1 - 1e-16)
    out = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    out = np.where((np.asarray(p) <= 1e-300) | (np.asarray(p) >= 1 - 1e-16), 0.0, out)
    return float(out) if out.ndim == 0 else out


def min_entropy(probabilities: np.ndarray) -> float:
    """H_min = -log2 max_x p(x): the number of bits an optimal guesser cannot predict."""
    return float(-np.log2(np.max(probabilities)))


def toeplitz_hash(bits: np.ndarray, out_len: int, seed_bits: np.ndarray) -> np.ndarray:
    """Universal hashing with a random binary Toeplitz matrix (privacy amplification).

    A Toeplitz matrix is constant along diagonals, so an out_len x n matrix is
    fixed by out_len + n - 1 random seed bits. The family is 2-universal, so by
    the leftover hash lemma the output is close to uniform for anyone holding
    less than about n - out_len bits of information about the input.
    """
    n = len(bits)
    if len(seed_bits) != out_len + n - 1:
        raise ValueError("seed must have out_len + n - 1 bits")
    # T[i, j] = seed[i - j + n - 1]
    idx = np.arange(out_len)[:, None] - np.arange(n)[None, :] + n - 1
    matrix = seed_bits[idx].astype(np.int64)
    return (matrix @ bits.astype(np.int64)) % 2


def von_neumann(bits: np.ndarray) -> np.ndarray:
    """Von Neumann extractor: read pairs, 01 -> 0, 10 -> 1, discard 00 and 11.

    Removes any constant bias from independent bits at the cost of throughput:
    a bit with bias p yields p(1 - p) output bits per input pair.
    """
    pairs = bits[: len(bits) // 2 * 2].reshape(-1, 2)
    keep = pairs[:, 0] != pairs[:, 1]
    return pairs[keep, 0]

"""Error correction ("information reconciliation") over a public channel.

After sifting, Alice's and Bob's keys differ in a fraction Q of positions.
They must fix those errors by talking in public, and every parity they reveal
is information Eve also gets. Two methods:

* parity pairs: the simple scheme from the course notes. Pair up bits, announce
  each pair's parity, throw away pairs whose parities differ, and keep only the
  first bit of pairs that agree (the second is discarded because its parity
  was revealed, so Eve learns nothing). Simple and leak-free, but every round
  halves the key.
* Cascade (Brassard and Salvail, 1993): compare parities of blocks, find each
  error by binary search, and re-check earlier passes whose blocks the
  correction affects (the "cascade"). It reveals close to the Shannon minimum
  of n h(Q) bits and keeps every bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Reconciled:
    alice: np.ndarray
    bob: np.ndarray
    leaked_bits: int  # parities Eve has seen and which still constrain the kept key
    rounds: int

    @property
    def residual_errors(self) -> int:
        return int(np.sum(self.alice != self.bob))


def parity_pairs(
    alice: np.ndarray, bob: np.ndarray, clean_rounds: int = 2, seed: int | None = None
) -> Reconciled:
    """Repeat pair-parity rounds until `clean_rounds` rounds in a row show no mismatch."""
    rng = np.random.default_rng(seed)
    a, b = alice.copy(), bob.copy()
    rounds = clean = 0
    while clean < clean_rounds and len(a) >= 2:
        perm = rng.permutation(len(a) // 2 * 2)
        pa, pb = a[perm].reshape(-1, 2), b[perm].reshape(-1, 2)
        agree = (pa.sum(axis=1) % 2) == (pb.sum(axis=1) % 2)
        clean = clean + 1 if agree.all() else 0
        a, b = pa[agree, 0], pb[agree, 0]
        rounds += 1
    return Reconciled(a, b, leaked_bits=0, rounds=rounds)


def cascade(
    alice: np.ndarray, bob: np.ndarray, qber: float, passes: int = 4, seed: int | None = None
) -> Reconciled:
    """The Cascade protocol. Returns Bob's corrected key and the number of parities revealed."""
    rng = np.random.default_rng(seed)
    n = len(alice)
    a = alice.astype(np.int8)
    b = bob.astype(np.int8).copy()
    first = max(4, math.ceil(0.73 / max(qber, 1e-4)))  # standard choice: ~0.73/Q bits
    perms: list[np.ndarray] = []
    sizes: list[int] = []
    where: list[np.ndarray] = []  # where[p][i] = block of position i in pass p
    leaked = 0

    def members(p: int, block: int) -> np.ndarray:
        return perms[p][block * sizes[p] : (block + 1) * sizes[p]]

    def odd(idx: np.ndarray) -> bool:
        return bool((a[idx].sum() + b[idx].sum()) % 2)

    def binary_search(idx: np.ndarray) -> int:
        nonlocal leaked
        while len(idx) > 1:
            half = idx[: len(idx) // 2]
            leaked += 1  # Alice reveals the parity of the first half
            idx = half if odd(half) else idx[len(idx) // 2 :]
        return int(idx[0])

    for p in range(passes):
        perm = np.arange(n) if p == 0 else rng.permutation(n)
        size = first * 2**p
        perms.append(perm)
        sizes.append(size)
        block_of = np.empty(n, dtype=np.int64)
        block_of[perm] = np.arange(n) // size
        where.append(block_of)
        for block in range(math.ceil(n / size)):
            leaked += 1  # Alice reveals the block parity
            if not odd(members(p, block)):
                continue
            queue = [(p, block)]
            while queue:
                q, blk = queue.pop()
                idx = members(q, blk)
                if not odd(idx):
                    continue
                pos = binary_search(idx)
                b[pos] ^= 1
                # the flip changes the parity of pos's block in every other finished pass
                queue.extend((r, int(where[r][pos])) for r in range(p + 1) if r != q)
    return Reconciled(a, b, leaked_bits=leaked, rounds=passes)


def efficiency(leaked_bits: int, n: int, qber: float) -> float:
    """f = leaked / (n h(Q)). 1.0 is the Shannon limit; practical codes reach about 1.05-1.2."""
    from .info import h2

    return leaked_bits / (n * h2(qber)) if qber > 0 else float("inf")

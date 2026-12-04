"""The same protocols as quantum circuits, run on Qiskit Aer.

The numpy simulations elsewhere in this package use the known measurement
probabilities directly. These circuits derive them from the quantum state,
so the two can be checked against each other:

* BB84: |0>, |1>, |+>, |-> prepared with X and H; measurement in the
  diagonal basis is H then a Z measurement.
* CHSH: a Bell pair, each side rotated by Ry(-2 theta) before measuring,
  i.e. a polariser at angle theta (with |H> = |0>, |V> = |1>).
* Teleportation: Alice's Bell measurement plus two classical bits let Bob
  rebuild an unknown state, using mid-circuit measurement and classically
  controlled gates.
* Entanglement swapping: a Bell measurement on the middle qubits of two pairs
  entangles the outer qubits, which never interacted. This is the core
  operation of a quantum repeater.
"""

from __future__ import annotations

import numpy as np


def _simulator(seed: int | None = None):
    from qiskit_aer import AerSimulator

    return AerSimulator(seed_simulator=seed)


def bb84_circuit(bits, alice_bases, bob_bases, eve_bases=None):
    """One qubit per photon. Optional intercept-resend by Eve (basis list, None = no tap)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    n = len(bits)
    q = QuantumRegister(n, "photon")
    c = ClassicalRegister(n, "bob")
    qc = QuantumCircuit(q, c)
    eve = None
    if eve_bases is not None:
        eve = ClassicalRegister(n, "eve")
        qc.add_register(eve)
    for i in range(n):
        if bits[i]:
            qc.x(i)
        if alice_bases[i]:
            qc.h(i)
    if eve is not None:
        for i in range(n):
            if eve_bases[i] is None:
                continue
            if eve_bases[i]:
                qc.h(i)
            qc.measure(i, eve[i])  # collapse = what she learnt
            if eve_bases[i]:
                qc.h(i)  # resend in her basis
    for i in range(n):
        if bob_bases[i]:
            qc.h(i)
        qc.measure(i, c[i])
    return qc


def run_bb84_circuit(n: int, eve: bool = False, seed: int | None = None) -> dict[str, float]:
    """Run n photons in one shot each (batched as n qubits per circuit chunk)."""
    from qiskit import transpile

    rng = np.random.default_rng(seed)
    sim = _simulator(seed)
    errors = sifted = 0
    chunk = 20
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        bits = rng.integers(0, 2, m)
        ab = rng.integers(0, 2, m)
        bb = rng.integers(0, 2, m)
        eb = [int(x) for x in rng.integers(0, 2, m)] if eve else None
        qc = bb84_circuit(bits, ab, bb, eb)
        result = sim.run(transpile(qc, sim), shots=1).result().get_counts()
        key = next(iter(result))
        bob_str = key.split(" ")[-1]  # last register printed = first added (bob)
        bob = np.array([int(x) for x in bob_str[::-1]])
        match = ab == bb
        sifted += int(match.sum())
        errors += int(np.sum(bob[match] != bits[match]))
    return {"sifted": sifted, "qber": errors / sifted if sifted else float("nan")}


def chsh_circuit(theta_a: float, theta_b: float):
    """|psi-> pair measured by polarisers at theta_a and theta_b."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2, 2)
    qc.x([0, 1])
    qc.h(0)
    qc.cx(0, 1)  # (|01> - |10>)/sqrt2 = |psi->
    qc.ry(-2 * theta_a, 0)
    qc.ry(-2 * theta_b, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def chsh_on_simulator(shots: int = 8192, seed: int | None = None, noise=None) -> dict[str, float]:
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    from .entanglement import CHSH_ANGLES as ang

    sim = AerSimulator(seed_simulator=seed, noise_model=noise)
    corr = {}
    for na, nb in (("a", "b"), ("a", "b'"), ("a'", "b"), ("a'", "b'")):
        qc = transpile(chsh_circuit(ang[na], ang[nb]), sim)
        counts = sim.run(qc, shots=shots).result().get_counts()
        same = sum(c for k, c in counts.items() if k[0] == k[1])
        corr[f"E({na},{nb})"] = (2 * same - shots) / shots
    s = abs(corr["E(a,b)"] - corr["E(a,b')"] + corr["E(a',b)"] + corr["E(a',b')"])
    return {"S": s, **corr}


def teleportation_circuit(theta: float, phi: float):
    """Teleport Ry(theta) Rz(phi)|0> from qubit 0 to qubit 2, then undo it so success = |0>."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    q = QuantumRegister(3, "q")
    m = ClassicalRegister(2, "bell")
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, m, out)
    qc.ry(theta, 0)
    qc.rz(phi, 0)  # the unknown state
    qc.h(1)
    qc.cx(1, 2)  # shared Bell pair: qubit 1 with Alice, 2 with Bob
    qc.cx(0, 1)
    qc.h(0)  # Alice's Bell-basis measurement
    qc.measure(0, m[0])
    qc.measure(1, m[1])
    with qc.if_test((m[1], 1)):
        qc.x(2)
    with qc.if_test((m[0], 1)):
        qc.z(2)
    qc.rz(-phi, 2)
    qc.ry(-theta, 2)  # if teleportation worked, Bob now holds |0>
    qc.measure(2, out[0])
    return qc


def teleportation_fidelity(trials: int = 20, shots: int = 512, seed: int | None = None) -> float:
    from qiskit import transpile

    rng = np.random.default_rng(seed)
    sim = _simulator(seed)
    ok = 0
    for _ in range(trials):
        qc = teleportation_circuit(rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
        counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
        ok += sum(c for k, c in counts.items() if k.split(" ")[0] == "0")
    return ok / (trials * shots)


def swapping_circuit(theta_a: float, theta_b: float):
    """Two Bell pairs (0,1) and (2,3); Bell measurement on 1,2; CHSH-style readout of 0 and 3."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    q = QuantumRegister(4, "q")
    mid = ClassicalRegister(2, "mid")
    ends = ClassicalRegister(2, "ends")
    qc = QuantumCircuit(q, mid, ends)
    for x, y in ((0, 1), (2, 3)):
        qc.h(x)
        qc.cx(x, y)  # |phi+>
    qc.cx(1, 2)
    qc.h(1)
    qc.measure(1, mid[0])
    qc.measure(2, mid[1])
    with qc.if_test((mid[1], 1)):
        qc.x(3)
    with qc.if_test((mid[0], 1)):
        qc.z(3)  # qubits 0 and 3 now share |phi+>
    qc.ry(-2 * theta_a, 0)
    qc.ry(-2 * theta_b, 3)
    qc.measure(0, ends[0])
    qc.measure(3, ends[1])
    return qc


def swapping_chsh(shots: int = 4096, seed: int | None = None) -> float:
    """CHSH value between qubits that never met. |phi+> gives E = +cos 2(a - b)."""
    from qiskit import transpile

    from .entanglement import CHSH_ANGLES as ang

    sim = _simulator(seed)
    corr = {}
    for na, nb in (("a", "b"), ("a", "b'"), ("a'", "b"), ("a'", "b'")):
        qc = transpile(swapping_circuit(ang[na], ang[nb]), sim)
        counts = sim.run(qc, shots=shots).result().get_counts()
        same = sum(c for k, c in counts.items() if k.split(" ")[0][0] == k.split(" ")[0][1])
        corr[(na, nb)] = (2 * same - shots) / shots
    return abs(corr[("a", "b")] - corr[("a", "b'")] + corr[("a'", "b")] + corr[("a'", "b'")])

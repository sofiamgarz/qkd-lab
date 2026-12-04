# qkd-lab

**Quantum key distribution from the physics up: BB84 with a real eavesdropper, error correction and privacy amplification, laser pulses and decoy states, Bell tests, certified randomness, teleportation and repeaters.**

This repository turns my course notes on quantum cryptography (MIT xPRO quantum computing program) into working simulations. Every protocol is implemented twice:
- **numpy**, photon by photon, fast enough for millions of photons;
- **Qiskit**, as quantum circuits on the Aer simulator, to check the first against the quantum state itself.

| Part | Question it answers | Main result |
|---|---|---|
| [1. BB84, end to end](#1-bb84-end-to-end) | How can two people agree on a key that physics guarantees is secret? | A full key exchange: sifting, error estimate, Cascade error correction, Toeplitz privacy amplification. Eve's knowledge is driven back to a coin flip. |
| [2. Real hardware](#2-real-hardware-lasers-fibre-and-the-photon-splitting-attack) | Why does a laser instead of a single-photon source matter, and how far can QKD reach? | Decoy states take the maximum distance from 40 km to 142 km, matching the published 142.05 km. |
| [3. Entanglement and Bell's theorem](#3-entanglement-e91-bbm92-and-the-chsh-test) | Can entanglement itself detect Eve? | CHSH S = 2.82 for entangled pairs, 2.00 for the best hidden-variable model, 1.42 when Eve measures every pair. |
| [4. Randomness you can certify](#4-quantum-random-numbers-trusted-and-certified) | Where do the random bits come from, and can you trust the box? | Beam-splitter bias from mismatched detectors, and device-independent randomness from the CHSH value alone. |
| [5. Teleportation and repeaters](#5-teleportation-entanglement-swapping-and-repeaters) | How could QKD ever reach across continents? | Teleportation with fidelity 1.0, and entanglement swapping between qubits that never met (S = 2.82). |

```bash
pip install -e '.[quantum,dev]'
qkd bb84 --eve 0.2          # one full key exchange with Eve tapping 20% of photons
qkd chsh --visibility 0.8   # a Bell test with imperfect entanglement
qkd distance                # how far each kind of source can reach
qkd figures                 # rebuild every chart below
```

QKD is one answer to the quantum threat to cryptography; the other is post-quantum cryptography, which is new mathematics rather than new physics. That side, an ML-KEM implementation and a scan of who uses it, is in **[post-quantum-lab](https://github.com/sofiamgarz/post-quantum-lab)**.

---

## 1. BB84, end to end

### The idea (Bennett & Brassard, 1984)

Alice sends single photons, each encoding one bit in one of two polarisation bases:

| basis | bit 0 | bit 1 |
|---|---|---|
| rectilinear (+) | ⟷ \|H⟩ | ↕ \|V⟩ |
| diagonal (×) | ⤢ \|D⟩ = (\|H⟩ + \|V⟩)/√2 | ⤡ \|A⟩ = (\|H⟩ − \|V⟩)/√2 |

The two bases are **mutually unbiased**: |⟨H|D⟩|² = ½. Measuring a diagonal photon in the rectilinear basis gives a perfectly random result and destroys the original value.
- Bob measures each photon in a randomly chosen basis.
- Alice and Bob then announce their *bases*, never their bits.
- They keep only the positions where the bases matched. This is **sifting**, and it keeps about half the photons.

**Why Eve can't hide.**
- The *no-cloning theorem* forbids copying an unknown quantum state.
- So Eve's simplest attack is *intercept-resend*: she measures in a random basis and sends a fresh photon.
- Half the time she picks the wrong basis. Then Bob's result is random, which causes an error half of the time.
- That makes ¼ errors on every photon she touches.
- Alice and Bob compare a random sample of their sifted bits to measure the **quantum bit error rate (QBER)**.

![Eve's error trail](docs/figures/eavesdropper.svg)

### From raw bits to a secret key

```mermaid
flowchart LR
    A["n photons"] --> B["Sifting<br/>keep matching bases<br/>≈ n/2"]
    B --> C["QBER estimate<br/>reveal a random 10%"]
    C -->|"Q > 11%"| X["Abort"]
    C -->|"Q ≤ 11%"| D["Error correction<br/>Cascade: leaks ≈ 1.15·n·h(Q) parities"]
    D --> E["Privacy amplification<br/>Toeplitz hash to n(1 − h(Q)) − leaked bits"]
    E --> F["Identical secret keys"]
```

**Error correction (information reconciliation)** (`reconciliation.py`). Alice and Bob must remove their remaining differences by talking in public, and every parity they announce is also heard by Eve. Two methods are implemented:

- **Pair parities, the method in my notes.** Pair up the bits at random and announce each pair's parity:
  - If the parities differ, discard both bits.
  - If they agree, keep the first bit and discard the second, whose parity is now public.

  Eve learns nothing, but every round halves the key.
- **Cascade (Brassard & Salvail, 1993).**
  - Compare the parities of blocks of about 0.73/Q bits.
  - Find each error by binary search.
  - Every correction changes the parity of blocks from earlier passes, so recheck those. That chain reaction is the "cascade".
  - It keeps every bit and reveals only 12–20% more parities than the Shannon minimum n·h(Q).

![reconciliation](docs/figures/reconciliation.svg)

**Privacy amplification** (`info.py`, `protocol.py`). Eve may hold partial information:
- from intercepting some photons;
- from the parities she heard during error correction.

Alice and Bob both hash their corrected key with the same random **Toeplitz matrix**, a 2-universal hash family. By the leftover hash lemma, the output is nearly uniform to anyone who knew fewer bits than were removed. My notes describe a simpler version, which XORs random pairs of bits. It is also implemented, but it halves the key whether or not Eve was there.

![privacy amplification](docs/figures/privacy_amplification.svg)

**How much key survives.** Asymptotically, a fraction r = 1 − f·h(Q) − h(Q) of the sifted key is secret:
- the first term pays for error correction, where f ≥ 1 is the reconciliation inefficiency;
- the second term removes Eve's possible information.

With perfect error correction, r = 1 − 2h(Q), which reaches zero at **Q ≈ 11%** (Shor & Preskill, 2000). Above that error rate, no secret key can be extracted, so the protocol aborts. The simulated protocol, with finite keys and real Cascade, tracks the theory curve:

![key rate](docs/figures/key_rate.svg)

**Cross-check on Qiskit** (`circuits.py`). The same protocol as a circuit:
- Alice prepares states with X and H gates.
- Bob applies H to measure in the diagonal basis.
- Eve's intercept-resend is a mid-circuit measurement.

Without Eve the circuit gives a QBER of 0%. With Eve on every photon it gives about 25%, matching the numpy simulation.

---

## 2. Real hardware: lasers, fibre and the photon-splitting attack

### Sources and detectors

A **true single-photon source** emits exactly one photon each time it is triggered. Examples are a single atom, quantum dot or defect relaxing from an excited state, with emission time distributed as (1/τ)e<sup>−t/τ</sup>. These sources are hard to build. Most QKD systems instead use a **laser attenuated** to a mean photon number μ < 1 per pulse. The photon number is then Poisson distributed, P(n) = e<sup>−μ</sup>μ<sup>n</sup>/n!. The figure below shows the consequences.

**Detectors**, usually avalanche photodiodes or superconducting nanowires, have two main imperfections:
- *Quantum efficiency* below 1: some photons are never registered.
- *Dark counts*: clicks with no photon, which add errors. Over long fibres they dominate, because the signal falls exponentially with distance while dark counts do not.

### The photon-number-splitting attack and decoy states

![PNS](docs/figures/pns.svg)

A pulse with two photons is a gift to Eve (Brassard, Lütkenhaus, Mor & Sanders, 2000):
1. She keeps one photon in a quantum memory and forwards the other over a lossless line.
2. She blocks single-photon pulses entirely.
3. Once the fibre is lossy enough, Bob's detections can be explained by multi-photon pulses alone. Eve then knows the whole key without causing a single error.

**Decoy states** (Hwang, 2003; Lo, Ma & Chen, 2005) fix this:
- Alice randomly switches between a signal intensity and weaker "decoy" intensities.
- Eve cannot tell which pulse is which.
- If she treats single photons differently, the detection rates at the different intensities give her away.
- In turn, Alice and Bob can measure the single-photon yield Y₁ and error rate e₁ directly.

The key rate is (Lo, Ma & Chen 2005, Eq. 11, generalising GLLP):

> R ≥ q { −Q<sub>μ</sub> f h(E<sub>μ</sub>) + Q₁ [1 − h(e₁)] }

`photonics.py` implements this with the channel model and parameters of Ma, Qi, Zhao & Lo (2005), taken from the GYS experiment:
- fibre loss 0.21 dB/km;
- Bob's detection efficiency 4.5%;
- dark-count probability 1.7×10⁻⁶;
- detector error 3.3%;
- reconciliation inefficiency f = 1.22.

At each distance, the signal intensity μ is optimised.

![key rate vs distance](docs/figures/key_rate_distance.svg)

| Source | Maximum distance (this repo) | Published |
|---|---|---|
| Laser pulses, no decoys (worst-case PNS bound) | 40 km | "only about 30 km" (Lo, Ma & Chen 2005) |
| Laser pulses + decoy states | 142 km | 142.05 km (Ma, Qi, Zhao & Lo 2005) |
| Ideal single-photon source | 171 km | — |

The decoy result reproduces the published limit. The no-decoy bound here is somewhat more optimistic than the paper's rough figure, because exactly how the multi-photon fraction is charged differs between treatments.

The grey dashed line is the **repeaterless bound** −log₂(1 − η) of Pirandola, Laurenza, Ottaviani & Banchi (2017), often called PLOB. No protocol over a direct lossy link can beat it, which is why long-distance QKD needs trusted nodes, satellites or quantum repeaters (part 5). For scale, these records have been set beyond the simple point-to-point model above:
- twin-field QKD over 1,002 km of fibre (Liu et al., 2023);
- satellite-to-ground QKD at up to 1,200 km (Micius, Liao et al., 2017).

---

## 3. Entanglement: E91, BBM92 and the CHSH test

A source sends one photon of the entangled pair |ψ⁻⟩ = (|H⟩<sub>A</sub>|V⟩<sub>B</sub> − |V⟩<sub>A</sub>|H⟩<sub>B</sub>)/√2 to Alice and the other to Bob. With polarisers at angles a and b, quantum mechanics predicts the correlation

> E(a, b) = −cos 2(a − b)

So when both measure in the *same* basis, their results are perfectly anti-correlated, in every basis. That is a shared random key that did not exist until it was measured. This is **BBM92** (Bennett, Brassard & Mermin, 1992), and its QBER is (1 − V)/2 for a source of visibility V.

**Could the photons carry hidden instructions instead?**
- A local hidden-variable model can reproduce the perfect anti-correlation at equal angles. In `entanglement.py`, each pair carries a hidden polarisation angle.
- But its correlation is linear in the angle, not a cosine.
- **CHSH** (Clauser, Horne, Shimony & Holt, 1969) combines four settings:

> S = |E(a,b) − E(a,b′) + E(a′,b) + E(a′,b′)|

- Every local realistic theory obeys S ≤ 2.
- Quantum mechanics reaches 2√2 ≈ 2.83 at a = 0°, a′ = 45°, b = 22.5°, b′ = 67.5°.
- In **E91** (Ekert, 1991), the same test detects Eve: if she measures the photons, the pairs she resends are no longer entangled and S falls to at most 2. With intercept-resend on every pair it falls to √2.

![Bell test](docs/figures/bell.svg)

**Loopholes**, from my notes. A Bell test only rules out local realism if:
- Alice's and Bob's basis choices are space-like separated (*locality* loophole);
- the choices are independent of everything else (*free choice*);
- enough pairs are detected that a biased subset can't fake the violation (*detection* loophole).

All three were first closed in a single experiment in 2015, independently by three groups:
- Hensen et al., Delft: electron spins 1.3 km apart;
- Giustina et al., Vienna: photons;
- Shalm et al., NIST: photons.

The Qiskit version (`circuits.py`) prepares |ψ⁻⟩ and rotates each qubit by R<sub>y</sub>(−2θ) before measuring. It gives S = 2.80 from 8,192 shots per setting, with a statistical error of about ±0.02.

---

## 4. Quantum random numbers: trusted and certified

Every protocol above needs random choices of bits and bases. Where do they come from?

**Beam-splitter QRNG.** A single photon meets a 50:50 beam splitter,

> U<sub>BS</sub> = (1/√2) [[1, i], [i, 1]]

and leaves through either port with probability ½. In practice the two detectors never match:
- a 20% efficiency mismatch biases the raw bits by about 5%;
- the **von Neumann extractor** (01 → 0, 10 → 1, discard 00 and 11) removes the bias, at the cost of throughput.

But this device must be **trusted**: a broken or tampered source can output a predictable sequence that still looks random.

**Device-independent randomness** (Pironio et al., 2010). If two separated boxes violate CHSH, their outputs *cannot* have been predetermined, whatever is inside them. The violation alone bounds the min-entropy per run:

> H<sub>min</sub> ≥ 1 − log₂(1 + √(2 − S²/4))

This gives 0 bits at the classical limit S = 2 and 1 full bit at S = 2√2. If anything breaks, or an adversary tampers with the device, it shows up as a lower S, so one number monitors the whole system.

Milestones:
- **2010:** Pironio et al. first demonstrated it with two trapped ytterbium ions about 1 m apart, producing 42 certified bits at 99% confidence.
- **2018:** a loophole-free version at NIST produced 1,024 bits uniform to within 10⁻¹² (Bierhorst et al.).

![QRNG](docs/figures/qrng.svg)

---

## 5. Teleportation, entanglement swapping and repeaters

Photons cannot be amplified: amplification would copy them, and no-cloning forbids that. So loss caps direct QKD at a few hundred kilometres. The alternative is to *move entanglement* rather than photons.

- **Teleportation** (`teleportation_circuit`).
  1. Alice makes a Bell measurement on her unknown qubit and her half of a shared Bell pair.
  2. She sends two classical bits to Bob.
  3. Bob applies X and/or Z, using classically controlled gates, and ends up with the original state.

  On the simulator, random states teleport with fidelity 1.0.
- **Entanglement swapping** (`swapping_circuit`). Take two Bell pairs, (0,1) and (2,3), and make a Bell measurement on the middle qubits 1 and 2. Qubits 0 and 3 are now entangled, although they never interacted. A CHSH test on them gives S = 2.82. This is the elementary step of a **quantum repeater**: split the distance into segments, entangle each one, and swap at the nodes.
- **Why it helps.** A chain is limited by its weakest segment. With N ideal repeaters, the rate bound becomes −log₂(1 − η<sup>1/(N+1)</sup>) instead of −log₂(1 − η), which turns exponential loss into a much gentler one. These are the purple lines in the distance plot above. Real repeaters lose some of this gain to imperfect quantum memories and swaps.

---

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[quantum,dev]'
pytest           # 29 tests: theory values, published results, and numpy vs Qiskit agreement
qkd figures      # regenerates docs/figures/*.svg (about a minute)
```

```
src/qkdlab/
  bb84.py            photons, bases, sifting, intercept-resend, channel noise and loss
  reconciliation.py  pair parities (course notes) and Cascade
  protocol.py        the full pipeline, Shor-Preskill key fraction, XOR privacy amplification
  info.py            binary entropy, min-entropy, Toeplitz hashing, von Neumann extractor
  photonics.py       Poisson sources, PNS, GLLP / decoy-state key rates, PLOB and repeater bounds
  entanglement.py    E91 / BBM92, CHSH with quantum, hidden-variable and Eve models
  qrng.py            beam-splitter QRNG, device-independent min-entropy bound
  circuits.py        Qiskit: BB84, CHSH, teleportation, entanglement swapping
  figures.py, cli.py
```

## Limitations

- Security here is **asymptotic**. Real systems need finite-key analysis, with statistical fluctuations, a composable security parameter ε, and authentication of the classical channel. QKD needs an authenticated classical channel to begin with.
- Eve is limited to intercept-resend (part 1) and photon splitting (part 2). Security proofs consider arbitrary collective and coherent attacks. Practical attacks also target hardware, for example blinding detectors with bright light, which simulations like this cannot show.
- The decoy model assumes infinitely many decoy intensities. Practical protocols use two or three and get slightly shorter distances: 140.55 km for vacuum + weak decoys in Ma et al.

## References

- C. H. Bennett, G. Brassard, *Quantum cryptography: public key distribution and coin tossing*, Proc. Int. Conf. on Computers, Systems & Signal Processing, Bangalore, 175–179 (1984).
- A. K. Ekert, *Quantum cryptography based on Bell's theorem*, PRL 67, 661 (1991). C. H. Bennett, G. Brassard, N. D. Mermin, *Quantum cryptography without Bell's theorem*, PRL 68, 557 (1992).
- J. F. Clauser, M. A. Horne, A. Shimony, R. A. Holt, PRL 23, 880 (1969).
- G. Brassard, L. Salvail, *Secret-key reconciliation by public discussion*, EUROCRYPT '93, 410–423. C. H. Bennett, G. Brassard, C. Crépeau, U. M. Maurer, *Generalized privacy amplification*, IEEE Trans. Inf. Theory 41, 1915 (1995).
- P. W. Shor, J. Preskill, *Simple proof of security of the BB84 quantum key distribution protocol*, PRL 85, 441 (2000), [arXiv:quant-ph/0003004](https://arxiv.org/abs/quant-ph/0003004).
- G. Brassard, N. Lütkenhaus, T. Mor, B. C. Sanders, *Limitations on practical quantum cryptography*, PRL 85, 1330 (2000).
- D. Gottesman, H.-K. Lo, N. Lütkenhaus, J. Preskill, *Security of quantum key distribution with imperfect devices*, Quantum Inf. Comput. 4, 325 (2004).
- W.-Y. Hwang, PRL 91, 057901 (2003). H.-K. Lo, X. Ma, K. Chen, *Decoy state quantum key distribution*, PRL 94, 230504 (2005), [arXiv:quant-ph/0411004](https://arxiv.org/abs/quant-ph/0411004). X. Ma, B. Qi, Y. Zhao, H.-K. Lo, *Practical decoy state for quantum key distribution*, PRA 72, 012326 (2005), [arXiv:quant-ph/0503005](https://arxiv.org/abs/quant-ph/0503005).
- S. Pirandola, R. Laurenza, C. Ottaviani, L. Banchi, *Fundamental limits of repeaterless quantum communications*, Nat. Commun. 8, 15043 (2017).
- B. Hensen et al., Nature 526, 682 (2015). M. Giustina et al., PRL 115, 250401 (2015). L. K. Shalm et al., PRL 115, 250402 (2015).
- S. Pironio et al., *Random numbers certified by Bell's theorem*, Nature 464, 1021 (2010), [arXiv:0911.3427](https://arxiv.org/abs/0911.3427). P. Bierhorst et al., Nature 556, 223 (2018), [arXiv:1803.06219](https://arxiv.org/abs/1803.06219).
- Y. Liu et al., PRL 130, 210801 (2023), 1002 km twin-field QKD. S.-K. Liao et al., *Satellite-to-ground quantum key distribution*, Nature 549, 43 (2017).

MIT licensed.

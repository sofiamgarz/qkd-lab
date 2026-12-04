"""Real hardware: weak laser pulses, lossy fibre, imperfect detectors and decoy states.

A true single-photon source is hard to build, so most QKD systems use a laser
attenuated to a mean photon number mu < 1 per pulse. The photon number is then
Poisson distributed,

    P(n) = e^-mu mu^n / n!

and a fraction 1 - (1 + mu) e^-mu of pulses carry two or more photons. Those
enable the photon-number-splitting (PNS) attack: Eve keeps one photon of every
multi-photon pulse in a quantum memory, forwards the rest over a lossless line,
and blocks single-photon pulses. Once the channel is lossy enough, Bob's
detections can be explained by multi-photon pulses alone and Eve knows the
whole key without causing a single error.

Decoy states (Hwang 2003; Lo, Ma and Chen 2005) defeat this: Alice randomly
varies mu between a signal and "decoy" intensities. Eve cannot tell which
pulse is which, so if she treats single photons differently the yields at the
different intensities give her away. With decoys, Alice and Bob can estimate
the single-photon yield Y1 and error rate e1 directly.

Key rate per pulse (Lo, Ma and Chen 2005, eq. 11, generalising GLLP:
Gottesman, Lo, Lutkenhaus and Preskill, 2004):

    R >= q { -Q_mu f h(E_mu) + Q_1 [1 - h(e_1)] }

with the channel model of Ma, Qi, Zhao and Lo (2005):
Q_mu = Y0 + 1 - e^(-eta mu), E_mu Q_mu = Y0 / 2 + e_detector (1 - e^(-eta mu)),
Y_1 = Y0 + eta, e_1 = (Y0 / 2 + e_detector eta) / Y_1.

with q = 1/2 for BB84 sifting, Q_mu, E_mu the measured gain and error rate,
and Q_1, e_1 the single-photon gain and error rate (bounded without decoys,
measured with them).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .info import h2


@dataclass(frozen=True)
class Setup:
    """Hardware parameters. Defaults: the GYS experiment (Gobby, Yuan and Shields, 2004), as
    tabulated by Ma, Qi, Zhao and Lo (2005), with error-correction inefficiency f = 1.22."""

    alpha_db_per_km: float = 0.21  # fibre attenuation
    eta_bob: float = 0.045  # Bob's optics x detector efficiency
    y0: float = 1.7e-6  # dark-count probability per pulse
    e_detector: float = 0.033  # probability a detected photon hits the wrong detector
    f_ec: float = 1.22  # error-correction inefficiency
    q: float = 0.5  # sifting factor for BB84

    def transmittance(self, km: float | np.ndarray) -> float | np.ndarray:
        return self.eta_bob * 10 ** (-self.alpha_db_per_km * np.asarray(km) / 10)


def poisson(mu: float, n: int) -> float:
    return math.exp(-mu) * mu**n / math.factorial(n)


def multi_photon_probability(mu: float) -> float:
    return 1 - (1 + mu) * math.exp(-mu)


def gain_and_error(mu: float, eta: float, s: Setup) -> tuple[float, float]:
    """Overall detection probability Q_mu and error rate E_mu for intensity mu."""
    detected = 1 - math.exp(-eta * mu)
    gain = s.y0 + detected
    error = (0.5 * s.y0 + s.e_detector * detected) / gain
    return gain, error


def rate_single_photon_source(km: float, s: Setup = Setup()) -> float:
    """Ideal source that emits exactly one photon per pulse."""
    eta = float(s.transmittance(km))
    y1 = s.y0 + eta
    e1 = (0.5 * s.y0 + s.e_detector * eta) / y1
    return max(0.0, s.q * y1 * (1 - h2(e1) - s.f_ec * h2(e1)))


def rate_decoy(km: float, mu: float, s: Setup = Setup()) -> float:
    """Weak coherent pulses with (infinitely many) decoy states: Y1 and e1 known exactly."""
    eta = float(s.transmittance(km))
    q_mu, e_mu = gain_and_error(mu, eta, s)
    y1 = s.y0 + eta
    e1 = (0.5 * s.y0 + s.e_detector * eta) / y1
    q1 = y1 * mu * math.exp(-mu)
    return max(0.0, s.q * (-q_mu * s.f_ec * h2(e_mu) + q1 * (1 - h2(e1))))


def rate_no_decoy(km: float, mu: float, s: Setup = Setup()) -> float:
    """Weak coherent pulses without decoys: assume every multi-photon pulse is fully tagged.

    Worst case (PNS): Bob's detections from multi-photon pulses can be as many
    as P(n >= 2); only the remainder Q_1 >= Q_mu - P(n >= 2) is trusted, and all
    errors are charged to it: e_1 <= E_mu Q_mu / Q_1.
    """
    eta = float(s.transmittance(km))
    q_mu, e_mu = gain_and_error(mu, eta, s)
    q1 = q_mu - multi_photon_probability(mu)
    if q1 <= 0:
        return 0.0
    e1 = min(0.5, e_mu * q_mu / q1)
    return max(0.0, s.q * (-q_mu * s.f_ec * h2(e_mu) + q1 * (1 - h2(e1))))


def best_rate(rate_fn, km: float, s: Setup = Setup(), grid=None) -> tuple[float, float]:
    """Optimise the signal intensity mu at each distance. Returns (rate, mu)."""
    grid = np.geomspace(1e-4, 1.0, 200) if grid is None else grid
    rates = [rate_fn(km, mu, s) for mu in grid]
    i = int(np.argmax(rates))
    return rates[i], float(grid[i])


def plob_bound(km: float | np.ndarray, s: Setup = Setup()) -> float | np.ndarray:
    """Repeaterless bound -log2(1 - eta) of a lossy channel (Pirandola et al., 2017, "PLOB").

    Uses the fibre transmittance only (perfect detectors), per channel use.
    """
    eta = 10 ** (-s.alpha_db_per_km * np.asarray(km) / 10)
    return -np.log2(1 - eta)


def max_distance(rate_fn, s: Setup = Setup(), step: float = 0.5) -> float:
    """Longest fibre (to within `step` km) that still gives a positive key rate."""
    km = 0.0
    while km < 400:
        r = rate_fn(km, s) if rate_fn is rate_single_photon_source else best_rate(rate_fn, km, s)[0]
        if r <= 0:
            return km - step
        km += step
    return km


def pns_attack_table(mu: float, km: float, s: Setup = Setup()) -> dict[str, float]:
    """How much of Bob's detection rate a PNS attacker could supply from multi-photon pulses."""
    eta = float(s.transmittance(km))
    q_mu, _ = gain_and_error(mu, eta, s)
    multi = multi_photon_probability(mu)
    return {
        "bob_detection_probability": q_mu,
        "multi_photon_probability": multi,
        "eve_can_explain_everything": float(multi * s.eta_bob >= q_mu),
    }


def repeater_chain_bound(
    km: float | np.ndarray, nodes: int, s: Setup = Setup()
) -> float | np.ndarray:
    """Upper bound for an ideal chain of `nodes` equally spaced repeaters.

    A chain is only as good as its weakest link, so with perfect memories and
    swapping its rate is capped by the PLOB bound of one segment of length
    L / (nodes + 1): -log2(1 - eta^(1 / (nodes + 1))). Every repeater turns
    an exponential loss into a gentler one; real repeaters lose some of this
    to memory decoherence and imperfect swaps.
    """
    eta = 10 ** (-s.alpha_db_per_km * np.asarray(km) / 10)
    return -np.log2(1 - eta ** (1 / (nodes + 1)))

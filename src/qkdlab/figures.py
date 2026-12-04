"""Every figure in the README. Each one runs its own simulation (seeded, a few seconds each)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .bb84 import Channel, expected_qber, run  # noqa: E402
from .entanglement import chsh_experiment, correlation, lhv_outcomes  # noqa: E402
from .info import h2  # noqa: E402
from .photonics import (  # noqa: E402
    Setup,
    best_rate,
    multi_photon_probability,
    plob_bound,
    poisson,
    rate_decoy,
    rate_no_decoy,
    rate_single_photon_source,
    repeater_chain_bound,
)
from .protocol import SHOR_PRESKILL_THRESHOLD, exchange, secret_fraction  # noqa: E402
from .qrng import beam_splitter_bits, bias, chsh_min_entropy, von_neumann  # noqa: E402
from .reconciliation import cascade, efficiency, parity_pairs  # noqa: E402

INK, GREY = "#1f2933", "#9aa5b1"
BLUE, ORANGE, GREEN, RED, PURPLE = "#2f6fdf", "#e8833a", "#2e9e6b", "#d64545", "#7b5ea7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.grid": True,
        "grid.color": "#e4e7eb",
        "legend.frameon": False,
        "svg.fonttype": "none",
    }
)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


def eavesdropper(out: Path) -> Path:
    fractions = np.linspace(0, 1, 11)
    qbers = [run(40_000, Channel(eve_fraction=f), seed=i).qber for i, f in enumerate(fractions)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(
        fractions,
        [expected_qber(f) for f in fractions],
        color=GREY,
        lw=2,
        label="theory: QBER = fraction / 4",
    )
    ax.scatter(fractions, qbers, color=BLUE, zorder=3, label="simulated, 40,000 photons each")
    ax.axhline(SHOR_PRESKILL_THRESHOLD, color=RED, ls="--")
    ax.text(
        0.02,
        SHOR_PRESKILL_THRESHOLD + 0.007,
        "abort above 11%: no secure key possible",
        color=RED,
        fontsize=9,
    )
    ax.set(
        xlabel="share of photons Eve intercepts and resends",
        ylabel="quantum bit error rate (QBER)",
        title="Intercept-resend: Eve leaves a 25% error trail",
    )
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92), fontsize=8.5)
    return _save(fig, out, "eavesdropper")


def key_rate(out: Path) -> Path:
    q = np.linspace(0.0005, 0.13, 300)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(
        q,
        [secret_fraction(x) for x in q],
        color=GREY,
        lw=2,
        label="Shor-Preskill limit 1 - 2h(Q) (perfect error correction)",
    )
    ax.plot(
        q,
        [secret_fraction(x, 1.15) for x in q],
        color=ORANGE,
        lw=2,
        label="with Cascade-like efficiency f = 1.15",
    )
    sim_q, sim_r = [], []
    for i, p in enumerate(np.linspace(0.0, 0.1, 11)):
        k = exchange(40_000, Channel(flip_probability=p), seed=100 + i)
        sim_q.append(k.qber_true)
        sim_r.append(k.final_length / k.after_sampling if not k.aborted else 0.0)
    ax.scatter(sim_q, sim_r, color=BLUE, zorder=3, label="full simulated protocol (40,000 photons)")
    ax.axvline(SHOR_PRESKILL_THRESHOLD, color=RED, ls="--", lw=1)
    ax.set(
        xlabel="QBER",
        ylabel="secret key bits per sifted bit",
        ylim=(0, 1.02),
        title="How much key survives: error correction + privacy amplification",
    )
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(fontsize=8.5)
    return _save(fig, out, "key_rate")


def reconciliation(out: Path) -> Path:
    qs = [0.01, 0.02, 0.03, 0.05, 0.07, 0.09]
    effs, cascade_kept, pairs_kept = [], [], []
    for i, p in enumerate(qs):
        r = run(60_000, Channel(flip_probability=p), seed=200 + i)
        a, b = r.sifted_alice, r.sifted_bob
        c = cascade(a, b, r.qber, seed=i)
        effs.append(efficiency(c.leaked_bits, len(a), r.qber))
        cascade_kept.append(1 - c.leaked_bits / len(a))
        pp = parity_pairs(a, b, seed=i)
        pairs_kept.append(len(pp.alice) / len(a))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.plot(qs, effs, "o-", color=BLUE, lw=2, label="Cascade, 4 passes (this repo)")
    a1.axhline(1, color=GREY, ls="--", label="Shannon limit (f = 1)")
    a1.set(
        xlabel="QBER",
        ylabel="leaked bits / (n h(Q))",
        ylim=(0.9, 1.4),
        title="Cascade reveals close to the minimum",
    )
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.legend(fontsize=8.5)
    a2.plot(qs, cascade_kept, "o-", color=BLUE, lw=2, label="Cascade: key length minus leaked bits")
    a2.plot(
        qs, pairs_kept, "s-", color=ORANGE, lw=2, label="pair parities (course notes): bits left"
    )
    a2.set(
        xlabel="QBER",
        ylabel="share of the sifted key left",
        ylim=(0, 1),
        title="Pair parities are simple but waste the key",
    )
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.legend(fontsize=8.5)
    return _save(fig, out, "reconciliation")


def privacy_amplification(out: Path) -> Path:
    fractions = [0.0, 0.1, 0.2, 0.3, 0.4]
    before, after = [], []
    for i, f in enumerate(fractions):
        k = exchange(40_000, Channel(eve_fraction=f), seed=300 + i)
        before.append(k.eve_agreement_before)
        after.append(k.eve_agreement_after)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(fractions))
    ax.bar(x - 0.2, before, 0.4, color=RED, label="before privacy amplification")
    ax.bar(x + 0.2, after, 0.4, color=GREEN, label="after (Toeplitz hashing)")
    ax.axhline(0.5, color=INK, ls=":", lw=1)
    ax.text(len(fractions) - 0.5, 0.505, "coin flip", ha="right", fontsize=9)
    ax.set(
        xticks=x,
        xticklabels=[f"{f:.0%}" for f in fractions],
        ylim=(0.4, 0.65),
        xlabel="share of photons Eve intercepted",
        ylabel="Eve's bits that match the key",
        title="Privacy amplification erases what Eve learnt",
    )
    ax.legend(fontsize=8.5, loc="upper left")
    return _save(fig, out, "privacy_amplification")


def distance(out: Path, s: Setup = Setup()) -> Path:
    km = np.arange(1, 301, 2)
    single = [rate_single_photon_source(k, s) for k in km]
    decoy = [best_rate(rate_decoy, k, s)[0] for k in km]
    no_decoy = [best_rate(rate_no_decoy, k, s)[0] for k in km]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))

    def plot(y, **kw):
        y = np.array(y, dtype=float)
        ax.plot(km[y > 0], y[y > 0], lw=2, **kw)

    plot(
        plob_bound(km),
        color=GREY,
        ls="--",
        label="repeaterless bound (PLOB): no direct link beats this",
    )
    plot(repeater_chain_bound(km, 1), color=PURPLE, ls=":", label="ideal chain, 1 repeater")
    plot(repeater_chain_bound(km, 3), color=PURPLE, ls="-.", label="ideal chain, 3 repeaters")
    plot(single, color=GREEN, label="ideal single-photon source")
    plot(decoy, color=BLUE, label="laser pulses + decoy states")
    plot(no_decoy, color=RED, label="laser pulses, no decoys (PNS-safe bound)")
    ax.set_yscale("log")
    ax.set(
        xlabel="fibre length (km)",
        ylabel="secret bits per pulse",
        ylim=(1e-9, 1),
        title="Key rate vs distance: decoys and repeaters push the limit out",
    )
    ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, out, "key_rate_distance")


def pns(out: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    ns = np.arange(0, 5)
    for mu, colour, off in ((0.1, BLUE, -0.2), (0.5, ORANGE, 0.2)):
        a1.bar(ns + off, [poisson(mu, n) for n in ns], 0.4, color=colour, label=f"μ = {mu}")
    a1.set_yscale("log")
    a1.set(
        xlabel="photons in the pulse",
        ylabel="probability",
        ylim=(1e-5, 1.5),
        title="Weak laser pulses sometimes carry 2+ photons",
    )
    a1.legend(fontsize=8.5)
    mus = np.geomspace(0.01, 1, 100)
    a2.plot(mus, [multi_photon_probability(m) / (1 - np.exp(-m)) for m in mus], color=RED, lw=2)
    a2.set(
        xscale="log",
        xlabel="mean photon number μ",
        ylabel="multi-photon share of non-empty pulses",
        title="Those are the pulses Eve can split",
    )
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    return _save(fig, out, "pns")


def bell(out: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    theta = np.linspace(0, np.pi, 200)
    a1.plot(np.degrees(theta), correlation(0, theta), color=BLUE, lw=2, label="quantum: -cos 2θ")
    rng = np.random.default_rng(1)
    lhv = []
    for t in theta:
        a, b = lhv_outcomes(np.zeros(4000), np.full(4000, t), rng)
        lhv.append(np.mean(a * b))
    a1.plot(np.degrees(theta), lhv, color=ORANGE, lw=2, label="best hidden-variable model")
    a1.set(
        xlabel="angle between polarisers θ (degrees)",
        ylabel="correlation E",
        title="Same at 0° and 90°, different in between",
    )
    a1.legend(fontsize=8.5)
    vis = np.linspace(0.5, 1, 11)
    sim = [chsh_experiment(100_000, visibility=v, seed=i).s for i, v in enumerate(vis)]
    a2.plot(vis, 2 * np.sqrt(2) * vis, color=GREY, lw=2, label="theory: S = 2√2 V")
    a2.scatter(vis, sim, color=BLUE, zorder=3, label="simulated, 100,000 pairs each")
    a2.axhline(2, color=ORANGE, ls="--", label="local realism: S ≤ 2")
    eve = chsh_experiment(100_000, eve_fraction=1.0, seed=9).s
    a2.scatter(
        [1.0],
        [eve],
        color=RED,
        marker="X",
        s=80,
        zorder=4,
        label=f"Eve measures every pair: S = {eve:.2f}",
    )
    a2.set(
        xlabel="visibility V (entanglement quality)",
        ylabel="CHSH value S",
        title="CHSH: S > 2 rules out hidden variables (and Eve)",
    )
    a2.legend(fontsize=8.5, loc="upper left")
    return _save(fig, out, "bell")


def qrng(out: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    ratios = np.linspace(0.5, 1.0, 11)
    raw, vn = [], []
    for i, r in enumerate(ratios):
        bits = beam_splitter_bits(200_000, (0.6, 0.6 * r), (1e-4, 1e-4), seed=i)
        raw.append(bias(bits))
        vn.append(bias(von_neumann(bits)))
    a1.plot(ratios, raw, "o-", color=RED, lw=2, label="raw detector bits")
    a1.plot(ratios, vn, "s-", color=GREEN, lw=2, label="after von Neumann extraction")
    a1.set(
        xlabel="detector 1 efficiency / detector 0 efficiency",
        ylabel="bias |P(1) - 1/2|",
        title="Beam splitter: unequal detectors bias the bits",
    )
    a1.legend(fontsize=8.5)
    s = np.linspace(2, 2 * np.sqrt(2), 200)
    a2.plot(s, chsh_min_entropy(s), color=BLUE, lw=2)
    a2.fill_between(s, 0, chsh_min_entropy(s), color=BLUE, alpha=0.12)
    a2.set(
        xlabel="measured CHSH value S",
        ylabel="certified random bits per run",
        title="Device-independent: S certifies the randomness",
    )
    a2.axvline(2, color=ORANGE, ls="--")
    a2.text(2.01, 0.85, "S ≤ 2: nothing certified", color=ORANGE, fontsize=9)
    return _save(fig, out, "qrng")


def build_all(out: Path) -> list[Path]:
    return [
        eavesdropper(out),
        key_rate(out),
        reconciliation(out),
        privacy_amplification(out),
        pns(out),
        distance(out),
        bell(out),
        qrng(out),
    ]


def entropy_curve() -> tuple[np.ndarray, np.ndarray]:  # small helper used by tests
    q = np.linspace(0, 0.5, 51)
    return q, h2(q)

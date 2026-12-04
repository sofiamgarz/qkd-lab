"""Command line.

qkd bb84 [--photons N] [--eve F] [--noise P]   one full BB84 key exchange, step by step
qkd chsh [--visibility V] [--eve F]            a CHSH Bell test
qkd distance                                   maximum distance per source type
qkd figures [--out DIR]                        rebuild docs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path


def cmd_bb84(args) -> int:
    from .bb84 import Channel
    from .protocol import exchange

    k = exchange(
        args.photons, Channel(eve_fraction=args.eve, flip_probability=args.noise), seed=args.seed
    )
    print(f"photons sent            {k.sent:>8}")
    print(f"sifted (bases matched)  {k.sifted:>8}")
    print(f"QBER estimate           {k.qber_estimate:>8.2%}   (true {k.qber_true:.2%})")
    if k.aborted:
        print("ABORT: error rate above 11%, an eavesdropper may know too much")
        return 1
    print(f"after QBER sample       {k.after_sampling:>8}")
    print(f"Cascade parities leaked {k.leaked:>8}   residual errors {k.residual_errors}")
    print(
        f"final secret key        {k.final_length:>8}   keys identical: "
        f"{bool((k.alice_key == k.bob_key).all())}"
    )
    print(
        f"Eve agrees with key     {k.eve_agreement_before:.1%} before, "
        f"{k.eve_agreement_after:.1%} after privacy amplification"
    )
    return 0


def cmd_chsh(args) -> int:
    from .entanglement import chsh_experiment

    r = chsh_experiment(
        args.pairs, visibility=args.visibility, eve_fraction=args.eve, seed=args.seed
    )
    for name, value in r.correlations.items():
        print(f"{name:<10}{value:+.3f}")
    verdict = "violates local realism" if r.s > 2 else "consistent with hidden variables"
    print(f"S = {r.s:.3f}  ({verdict}; quantum maximum 2.828)")
    return 0


def cmd_distance(_args) -> int:
    from .photonics import max_distance, rate_decoy, rate_no_decoy, rate_single_photon_source

    for name, fn in (
        ("laser, no decoys", rate_no_decoy),
        ("laser + decoys", rate_decoy),
        ("single-photon source", rate_single_photon_source),
    ):
        print(f"{name:<22}{max_distance(fn):>6.0f} km")
    return 0


def cmd_figures(args) -> int:
    from .figures import build_all

    for p in build_all(args.out):
        print(f"wrote {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="qkd", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bb84")
    b.add_argument("--photons", type=int, default=50_000)
    b.add_argument("--eve", type=float, default=0.0, help="share of photons intercepted")
    b.add_argument("--noise", type=float, default=0.01, help="channel bit-flip probability")
    b.add_argument("--seed", type=int, default=None)
    b.set_defaults(func=cmd_bb84)
    c = sub.add_parser("chsh")
    c.add_argument("--pairs", type=int, default=100_000)
    c.add_argument("--visibility", type=float, default=1.0)
    c.add_argument("--eve", type=float, default=0.0)
    c.add_argument("--seed", type=int, default=None)
    c.set_defaults(func=cmd_chsh)
    sub.add_parser("distance").set_defaults(func=cmd_distance)
    f = sub.add_parser("figures")
    f.add_argument("--out", type=Path, default=Path("docs/figures"))
    f.set_defaults(func=cmd_figures)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

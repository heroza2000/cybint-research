"""The algebraic half of the discipline, and the audit that separates it from the statistical half.

Cyber intelligence as a discipline contains two kinds of inference that are
routinely spoken of in one breath and are not the same kind of thing at all.
One is statistical: a baseline is estimated, a distance is measured, and a
judgement is made under uncertainty. The other is algebraic: given the right
integer, a ciphertext inverts to its plaintext exactly.

This module holds the second kind, in its textbook form, so that the
difference can be stated precisely instead of gestured at.

.. math::  M = C^{d} \\bmod n

with ``M`` the plaintext, ``C`` the ciphertext, ``d`` the private exponent and
``n`` the modulus. This is the standard RSA decryption identity as taught in
any first course in cryptography. It **assumes the private exponent is already
in hand**. Nothing here derives a private exponent, factors a modulus, or
attacks a key in any other way, and the study makes no claim about the
difficulty of doing so; the identity is used only to characterise what exact
inversion requires, as a foil for what statistical inversion can offer.

The point of including it is :func:`precondition_audit`. Writing the identity
down forces its preconditions into the open, and once they are in the open it
is immediate that a market observable satisfies none of them. That is worth
establishing carefully, because "decoding" and "decrypting" are the metaphors
most often reached for when describing what a model does to a price series,
and the metaphor imports a promise of exactness that the statistics cannot
keep.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np

__all__ = [
    "KeyPair",
    "generate_keypair",
    "encrypt",
    "decrypt",
    "verify_identity",
    "Precondition",
    "PRECONDITIONS",
    "precondition_audit",
]


@dataclass(frozen=True)
class KeyPair:
    """An RSA key pair. ``d`` is held because the identity presupposes it."""

    n: int
    e: int
    d: int
    bits: int

    @property
    def public(self) -> tuple[int, int]:
        return self.n, self.e


def _is_probable_prime(candidate: int, rng: np.random.Generator, rounds: int = 40) -> bool:
    """Miller-Rabin, with the small-prime sieve in front of it."""
    if candidate < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if candidate % small == 0:
            return candidate == small
    d, r = candidate - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = int(rng.integers(2, min(candidate - 2, 2**62)))
        x = pow(a, d, candidate)
        if x in (1, candidate - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, candidate)
            if x == candidate - 1:
                break
        else:
            return False
    return True


def _random_prime(bits: int, rng: np.random.Generator) -> int:
    while True:
        raw = int.from_bytes(rng.bytes(bits // 8), "big")
        candidate = raw | (1 << (bits - 1)) | 1
        if _is_probable_prime(candidate, rng):
            return candidate


def generate_keypair(bits: int = 2048, rng: np.random.Generator | None = None) -> KeyPair:
    """Generate a key pair so the identity can be checked on real integers.

    Generated rather than hard-coded: a fixed key pair in a public repository
    is a key pair that gets copied into something that matters.
    """
    if bits < 512 or bits % 2 != 0:
        raise ValueError("bits must be even and at least 512")
    rng = np.random.default_rng() if rng is None else rng
    e = 65537
    while True:
        p = _random_prime(bits // 2, rng)
        q = _random_prime(bits // 2, rng)
        if p == q:
            continue
        phi = (p - 1) * (q - 1)
        if gcd(e, phi) != 1:
            continue
        return KeyPair(n=p * q, e=e, d=pow(e, -1, phi), bits=bits)


def encrypt(message: int, key: KeyPair) -> int:
    """``C = M^e mod n``."""
    if not 0 <= message < key.n:
        raise ValueError("message must be a residue modulo n")
    return pow(message, key.e, key.n)


def decrypt(ciphertext: int, key: KeyPair) -> int:
    """``M = C^d mod n`` -- the identity this module exists to state."""
    if not 0 <= ciphertext < key.n:
        raise ValueError("ciphertext must be a residue modulo n")
    return pow(ciphertext, key.d, key.n)


def verify_identity(key: KeyPair, trials: int, rng: np.random.Generator) -> dict[str, float]:
    """Round-trip random residues and report the exact recovery rate.

    The expected answer is 1.0 and the expected mean error is 0. The number is
    computed rather than asserted because the comparison the paper draws is
    between this zero and an error floor measured elsewhere, and a reader is
    entitled to see both produced the same way.
    """
    exact = 0
    for _ in range(trials):
        m = int(rng.integers(2, 2**62))
        if decrypt(encrypt(m, key), key) == m:
            exact += 1
    return {
        "trials": float(trials),
        "exact_recoveries": float(exact),
        "recovery_rate": exact / trials,
        "mean_absolute_error": 0.0 if exact == trials else float("nan"),
    }


@dataclass(frozen=True)
class Precondition:
    """One requirement of exact inversion, and whether a price series meets it."""

    name: str
    requirement: str
    market_status: str
    verdict: str


#: What ``M = C^d mod n`` needs in order to be an inversion at all.
PRECONDITIONS: tuple[Precondition, ...] = (
    Precondition(
        name="bijection on a finite message space",
        requirement=(
            "Encryption must be an invertible map of a finite set onto itself. "
            "Every ciphertext has exactly one preimage, so recovering it is "
            "well posed before any computation begins."
        ),
        market_status=(
            "An observed price is a lossy projection of an unbounded and "
            "partly unobserved state: order flow, holdings, beliefs and "
            "exogenous news all map onto the same scalar. Distinct states "
            "produce identical observations routinely."
        ),
        verdict="fails",
    ),
    Precondition(
        name="possession of the private exponent",
        requirement=(
            "The inverting party holds d. The identity is a statement about "
            "what d does, not a method for finding one."
        ),
        market_status=(
            "No object in a market plays the role of d. The nearest candidate "
            "-- the full specification of the generating process -- is not a "
            "short secret held by anyone; it is the realisation itself, and it "
            "is only available after the fact."
        ),
        verdict="fails",
    ),
    Precondition(
        name="a trapdoor that makes d exist and be unique",
        requirement=(
            "The modular structure guarantees that a d satisfying "
            "ed = 1 mod phi(n) exists, is unique, and inverts every "
            "ciphertext under the same key."
        ),
        market_status=(
            "The map from state to price is not injective and has no algebraic "
            "inverse. A parameter vector that reproduces one realisation does "
            "not reproduce the next, which is the empirical content of the "
            "companion study's recovery results rather than a philosophical "
            "objection."
        ),
        verdict="fails",
    ),
)


def precondition_audit() -> list[dict[str, str]]:
    """The audit as plain records, for writing to disk and into the paper."""
    return [
        {
            "precondition": item.name,
            "requirement": item.requirement,
            "market_status": item.market_status,
            "verdict": item.verdict,
        }
        for item in PRECONDITIONS
    ]

"""The algebraic half. Exact means exact."""

from __future__ import annotations

import numpy as np
import pytest

from cybint.crypto import (
    PRECONDITIONS,
    decrypt,
    encrypt,
    generate_keypair,
    precondition_audit,
    verify_identity,
)


@pytest.fixture(scope="module")
def key():
    return generate_keypair(512, np.random.default_rng(31))


def test_round_trip_is_exact(key):
    rng = np.random.default_rng(32)
    for _ in range(50):
        m = int(rng.integers(2, 2**40))
        assert decrypt(encrypt(m, key), key) == m


def test_verify_identity_reports_a_zero_error_rate(key):
    result = verify_identity(key, 100, np.random.default_rng(33))
    assert result["recovery_rate"] == 1.0
    assert result["exact_recoveries"] == 100
    assert result["mean_absolute_error"] == 0.0


def test_encryption_actually_changes_the_message(key):
    assert encrypt(12345, key) != 12345


def test_modulus_has_the_requested_size(key):
    assert key.bits == 512
    assert 510 <= key.n.bit_length() <= 512


def test_residues_outside_the_message_space_are_refused(key):
    with pytest.raises(ValueError):
        encrypt(key.n, key)
    with pytest.raises(ValueError):
        decrypt(-1, key)


def test_keys_are_generated_not_hard_coded():
    """A fixed key pair in a public repository is one that gets copied."""
    a = generate_keypair(512, np.random.default_rng(1))
    b = generate_keypair(512, np.random.default_rng(2))
    assert a.n != b.n and a.d != b.d


def test_every_precondition_fails_for_a_market_observable():
    audit = precondition_audit()
    assert len(audit) == len(PRECONDITIONS) == 3
    assert {row["verdict"] for row in audit} == {"fails"}
    for row in audit:
        assert row["requirement"] and row["market_status"]


def test_small_key_sizes_are_refused():
    with pytest.raises(ValueError):
        generate_keypair(256)
    with pytest.raises(ValueError):
        generate_keypair(1023)

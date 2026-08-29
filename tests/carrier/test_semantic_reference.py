from __future__ import annotations

import numpy as np

from dashi_core.carrier import Carrier
from dashi_core.carrier_semantics import (
    exhaustive_scalar_semantic_table,
    from_signed_scalar,
    scalar_roundtrip,
)


def test_scalar_reference_roundtrip_is_exhaustive() -> None:
    table = exhaustive_scalar_semantic_table()
    assert set(table) == {-1, 0, 1}
    assert all(scalar_roundtrip(value) for value in table)


def test_vector_carrier_matches_scalar_reference_on_entire_ternary_domain() -> None:
    values = np.array([-1, 0, 1], dtype=np.int8)
    carrier = Carrier.from_signed(values)
    table = exhaustive_scalar_semantic_table()

    expected_support = np.array([table[int(v)].support for v in values], dtype=bool)
    expected_sign = np.array([table[int(v)].sign for v in values], dtype=np.int8)

    assert np.array_equal(carrier.support, expected_support)
    assert np.array_equal(carrier.sign, expected_sign)
    assert np.array_equal(carrier.to_signed(), values)


def test_inactive_reference_has_no_spurious_orientation() -> None:
    zero = from_signed_scalar(0)
    assert zero.support is False
    assert zero.sign == 0

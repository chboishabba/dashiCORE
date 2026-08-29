"""Finite semantic reference for the canonical balanced-ternary Carrier.

Unlike StateFingerprint, this file is intended to describe the actual semantic
object implemented by `Carrier.from_signed` / `Carrier.to_signed` on one scalar
coordinate.  The domain is exactly {-1, 0, +1}, so the reference table is
finite and can be exhaustively compared with the vectorized implementation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SupportSignScalar:
    support: bool
    sign: int

    def validate(self) -> None:
        if self.sign not in (-1, 0, 1):
            raise ValueError("sign must be ternary")
        if not self.support and self.sign != 0:
            raise ValueError("inactive support must carry zero sign")
        if self.support and self.sign not in (-1, 1):
            raise ValueError("active support must carry orientation ±1")


def from_signed_scalar(value: int) -> SupportSignScalar:
    if value not in (-1, 0, 1):
        raise ValueError("value must be balanced ternary")
    result = SupportSignScalar(
        support=value != 0,
        sign=0 if value == 0 else (-1 if value < 0 else 1),
    )
    result.validate()
    return result


def to_signed_scalar(value: SupportSignScalar) -> int:
    value.validate()
    return value.sign if value.support else 0


def scalar_roundtrip(value: int) -> bool:
    return to_signed_scalar(from_signed_scalar(value)) == value


def exhaustive_scalar_semantic_table() -> dict[int, SupportSignScalar]:
    return {value: from_signed_scalar(value) for value in (-1, 0, 1)}

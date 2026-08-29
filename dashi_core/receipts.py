"""Typed executable receipts for dashiCORE backend parity.

A matching StateFingerprint is useful regression evidence, but it is not
semantic equality.  This module keeps the cheap observation and the stronger
semantic/reference-commutation check separate and fails closed when only the
fingerprint is available.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class BackendParityReceipt:
    reference_backend: str
    candidate_backend: str
    reference_fingerprint: int
    candidate_fingerprint: int
    fingerprint_matches: bool
    semantic_check_supplied: bool
    semantic_commutation_observed: bool | None
    receipt_scope: str = "finite_execution"
    fingerprint_is_semantic_equality: bool = False
    performance_is_correctness: bool = False
    runtime_failure_is_formal_counterexample: bool = False

    @property
    def theorem_facing_parity(self) -> bool:
        return bool(
            self.fingerprint_matches
            and self.semantic_check_supplied
            and self.semantic_commutation_observed is True
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["theorem_facing_parity"] = self.theorem_facing_parity
        return data


def build_backend_parity_receipt(
    *,
    reference_state: Any,
    candidate_state: Any,
    fingerprint: Callable[[Any], int],
    semantic_equivalent: Callable[[Any, Any], bool] | None = None,
    reference_backend: str = "cpu",
    candidate_backend: str = "candidate",
) -> BackendParityReceipt:
    """Build a finite execution receipt without promoting hash equality.

    ``semantic_equivalent`` is intentionally optional so existing benchmarks
    can emit a useful receipt immediately.  But theorem-facing parity is false
    unless that stronger consumer-owned relation is actually supplied and
    passes.
    """

    reference_fp = int(fingerprint(reference_state))
    candidate_fp = int(fingerprint(candidate_state))
    semantic_observed = (
        None
        if semantic_equivalent is None
        else bool(semantic_equivalent(reference_state, candidate_state))
    )
    return BackendParityReceipt(
        reference_backend=reference_backend,
        candidate_backend=candidate_backend,
        reference_fingerprint=reference_fp,
        candidate_fingerprint=candidate_fp,
        fingerprint_matches=reference_fp == candidate_fp,
        semantic_check_supplied=semantic_equivalent is not None,
        semantic_commutation_observed=semantic_observed,
    )

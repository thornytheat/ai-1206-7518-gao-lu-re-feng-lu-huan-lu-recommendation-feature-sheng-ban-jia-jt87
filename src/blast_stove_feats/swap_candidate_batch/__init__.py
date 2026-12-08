"""Public facade for multi-stove swap candidate batch coordination and idempotent delivery."""

from .contracts import (
    BATCH_REASON_CODES,
    COMPARABLE_DISPOSITIONS,
    BatchDeliveryReceipt,
    CandidateBatchReport,
    CandidateDisposition,
    ContractSkewEvent,
    EligibilityPolicy,
    EligibilityPolicyError,
    EligibilityVerdict,
    StoveCandidate,
    StoveCandidateRequest,
)
from .service import SwapCandidateBatchCoordinator

__all__ = [
    "BATCH_REASON_CODES",
    "COMPARABLE_DISPOSITIONS",
    "BatchDeliveryReceipt",
    "CandidateBatchReport",
    "CandidateDisposition",
    "ContractSkewEvent",
    "EligibilityPolicy",
    "EligibilityPolicyError",
    "EligibilityVerdict",
    "StoveCandidate",
    "StoveCandidateRequest",
    "SwapCandidateBatchCoordinator",
]

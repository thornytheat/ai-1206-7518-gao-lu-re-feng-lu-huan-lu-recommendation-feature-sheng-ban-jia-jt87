"""Public facade for hot-blast feature provenance audit and atomic export."""

from .contracts import (
    GENESIS_PROVENANCE_HASH,
    AtomicExportReceipt,
    ChainVerificationReport,
    ProvenanceEntry,
)
from .service import (
    HotblastFeatAudit,
    compute_provenance_entry_hash,
    get_default_auditor,
    invalidate_audit_cache,
)

__all__ = [
    "GENESIS_PROVENANCE_HASH",
    "AtomicExportReceipt",
    "ChainVerificationReport",
    "HotblastFeatAudit",
    "ProvenanceEntry",
    "compute_provenance_entry_hash",
    "get_default_auditor",
    "invalidate_audit_cache",
]

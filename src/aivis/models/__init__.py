"""Shared Pydantic v2 data contracts for AIVIS."""

from aivis.models.catalog import (
    AudioStemExport,
    CalibratedClipScores,
    CandidateShortlistResponse,
    CatalogClip,
    ClipCatalogManifest,
    FocalRegion9x16,
    RefinedClipAnalysis,
    ShortlistedCandidate,
    TranscriptSegment,
)
from aivis.models.index import (
    BaseVideoIndex,
    CanaryCheckResult,
    MicroBeat,
    VisualProofAnchor,
    WatchIntegrityCertificate,
    WindowAuditRecord,
    WindowWatchResponse,
)
from aivis.models.media import (
    AudioStreamMeta,
    CachedMediaEntry,
    DriveVideoAsset,
    GeminiFileLease,
    VideoProbeMeta,
)

__all__ = [
    "AudioStemExport",
    "AudioStreamMeta",
    "BaseVideoIndex",
    "CachedMediaEntry",
    "CalibratedClipScores",
    "CanaryCheckResult",
    "CandidateShortlistResponse",
    "CatalogClip",
    "ClipCatalogManifest",
    "DriveVideoAsset",
    "FocalRegion9x16",
    "GeminiFileLease",
    "MicroBeat",
    "RefinedClipAnalysis",
    "ShortlistedCandidate",
    "TranscriptSegment",
    "VideoProbeMeta",
    "VisualProofAnchor",
    "WatchIntegrityCertificate",
    "WindowAuditRecord",
    "WindowWatchResponse",
]

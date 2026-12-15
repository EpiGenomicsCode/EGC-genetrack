"""Modernized GeneTrack, CWPair, and RepMatch suite."""

from .models import (
    CalledPeak,
    ChromosomeReads,
    CWPairResult,
    MatchedGroup,
    PeakPair,
    RepMatchResult,
    ReplicatePeak,
)

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "ChromosomeReads",
    "CalledPeak",
    "PeakPair",
    "CWPairResult",
    "ReplicatePeak",
    "MatchedGroup",
    "RepMatchResult",
]

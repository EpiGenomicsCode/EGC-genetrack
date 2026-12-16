from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray


@dataclass
class ChromosomeReads:
    """Sparse 1-based strand-specific tag counts for a single chromosome."""

    chrom: str
    fwd_pos: NDArray[np.int64]  # Sorted unique 1-based positions with forward (+) reads
    fwd_cnt: NDArray[np.int64]  # Positive counts corresponding to fwd_pos
    rev_pos: NDArray[np.int64]  # Sorted unique 1-based positions with reverse (-) reads
    rev_cnt: NDArray[np.int64]  # Positive counts corresponding to rev_pos


@dataclass(slots=True)
class CalledPeak:
    """A single strand-specific peak called by GeneTrack (1-based inclusive coordinates)."""

    chrom: str
    strand: str  # '+' or '-'
    index: int  # 1-based summit coordinate in smoothed landscape
    start: int  # 1-based start: max(1, index - neg_width)
    end: int  # 1-based end: index + pos_width
    value: float  # Read count sum within [start, end]
    stddev: float = 0.0  # Population std dev of read coordinates in [start, end]
    height: float = 0.0  # Smoothed Gaussian height at `index`
    explicit_index: bool = False
    neg_log10_pvalue: float = -1.0
    neg_log10_qvalue: float = -1.0
    local_bg: float = -1.0

    @property
    def midpoint(self) -> int:
        return self.index

    @property
    def center2(self) -> int:
        if self.explicit_index or self.index != (self.start + self.end) // 2:
            return 2 * self.index
        return self.start + self.end


@dataclass(slots=True)
class PeakPair:
    """A matched Watson (+) and Crick (-) peak pair from CWPair."""

    chrom: str
    watson: CalledPeak
    crick: CalledPeak
    midpoint: int  # (watson.start + watson.end + crick.start + crick.end) // 4
    value: float  # watson.value + crick.value
    cw_distance: int  # crick.midpoint - watson.midpoint (exact int)
    neg_log10_pvalue: float = -1.0
    neg_log10_qvalue: float = -1.0


@dataclass(slots=True)
class CWPairResult:
    """Complete result of running CWPair on a peak set."""

    method: str
    pairs: list[PeakPair]
    orphans: list[CalledPeak]
    preview_mode: int | float | None
    final_mode: int | float | None
    perc95: float
    preview_dist: dict[float, int] = field(default_factory=dict)
    final_dist: dict[float, int] = field(default_factory=dict)


@dataclass(slots=True)
class ReplicatePeak:
    """Input peak or peak-pair belonging to a single replicate in RepMatch."""

    chrom: str
    midpoint: int  # 1-based center coordinate ((start + end) // 2)
    value: float
    distance: int  # cw_distance (0 if unpaired / direct GeneTrack peak)
    replicate_id: int  # 1-based replicate index (1..R)
    strand: str = "."


@dataclass
class MatchedGroup:
    """A group of matched peaks across >= num_required replicates in RepMatch."""

    chrom: str
    peaks: dict[int, ReplicatePeak]
    normalized_values: dict[int, float] = field(default_factory=dict)

    @property
    def midpoint(self) -> int:
        mids = sorted(p.midpoint for p in self.peaks.values())
        n = len(mids)
        if n == 0:
            return 0
        return mids[n // 2] if n % 2 == 1 else (mids[n // 2 - 1] + mids[n // 2]) // 2

    @property
    def num_replicates(self) -> int:
        return len(self.peaks)

    @property
    def median_distance(self) -> int:
        dists = sorted(p.distance for p in self.peaks.values())
        n = len(dists)
        if n == 0:
            return 0
        return dists[n // 2] if n % 2 == 1 else (dists[n // 2 - 1] + dists[n // 2]) // 2

    @property
    def value_sum(self) -> float:
        return float(sum(p.value for p in self.peaks.values()))

    @property
    def normalized_value(self) -> float:
        vals = (
            sorted(self.normalized_values.values())
            if self.normalized_values
            else sorted(p.value for p in self.peaks.values())
        )
        n = len(vals)
        if n == 0:
            return 0.0
        return float(vals[n // 2]) if n % 2 == 1 else float((vals[n // 2 - 1] + vals[n // 2]) / 2.0)

    @property
    def peakpeak_distance(self) -> int:
        mids = [p.midpoint for p in self.peaks.values()]
        return (max(mids) - min(mids)) if len(mids) >= 2 else 0


@dataclass
class RepMatchResult:
    """Complete result of running RepMatch across 2+ replicates."""

    method: str
    groups: list[MatchedGroup]
    orphans: list[ReplicatePeak]
    replicate_medians: dict[int, float]
    replicate_files: dict[int, str]
    global_median: float
    global_median_distance: float
    replicate_count_hist: dict[int, int]
    empirical_fdr: float | None = None
    null_shifted_groups: int | None = None

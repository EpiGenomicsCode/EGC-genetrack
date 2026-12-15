"""Modernized Watson-Crick peak pairing (CWPair) for GeneTrack / ChIP-exo.

Pairs Watson (+) and Crick (-) strand peaks called by GeneTrack into unified
binding-site midpoints, fixing all known legacy ``cwpair_v2.py`` bugs:

1. Headerless row-1 retention (never blindly skips the first row of GFF/BED/TXT).
2. Exact integer midpoint sorting + O(1)-amortized Union-Find jump-array
   deletion (eliminating Python 3 ``/ 2`` Crick deletion corruption, duplicate
   midpoint mishandling, ``IndexError`` on last peak, and O(N^2) ``del``).
3. Exact integer ``cw_distance`` and integer pair midpoint.
4. Unbiased ``FrequencyDistribution`` (exact integer bin/mode when ``binsize=1``,
   centered bins when ``binsize > 1``, empty-safe ``mode() -> None``).
5. Pre-serialization natural chromosome sorting (``chr1 < chr2 < chr10 < chrX``)
   and score sorting for both GFF and TXT outputs.
6. Safe relative 95th-percentile (``0 < threshold < 1``) and absolute
   (``threshold >= 1``) filtering on empty peak sets, plus leak-free headless
   ``Agg`` plotting with explicit ``pyplot.close(fig)``.
"""

from __future__ import annotations

from array import array
from contextlib import ExitStack
import csv
import gzip
import os
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import IO, Any, Sequence

import numpy as np
from numpy.typing import NDArray

from genetrack.models import CalledPeak, CWPairResult, PeakPair

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

VALID_PAIR_METHODS = ("mode", "closest", "largest")
VALID_CLI_METHODS = ("mode", "closest", "largest", "all")
VALID_SORT_ORDERS = ("asc", "desc", "none")
VALID_FORMATS = ("gff", "gff3", "txt")
VALID_PLOT_FORMATS = ("pdf", "png", "svg")

_METHOD_TO_ID = {"mode": 0, "closest": 1, "largest": 2}
_MAX_DENSE_HIST_BINS = 10_000_001
_WRITE_CHUNK_SIZE = 16_384

_TOKEN_RE = re.compile(r"(\d+|\D+)")


def natural_chrom_key(chrom: str) -> tuple[int, int, tuple[tuple[int, int, str], ...], str]:
    """Return a total-order natural sort key for chromosome names.

    Ordering:
        ``chr1 < chr2 < chr10 < chrX < chrY < chrM (== chrMT) < other``

    Works identically with or without a ``chr`` prefix and never raises
    ``TypeError`` when comparing arbitrary contig names.
    """
    body = chrom[3:] if chrom.lower().startswith("chr") else chrom
    upper = body.upper()
    if body.isdigit():
        return (0, int(body), (), chrom)
    if upper == "X":
        return (1, 0, (), chrom)
    if upper == "Y":
        return (2, 1, (), chrom)
    if upper in ("M", "MT"):
        return (3, 2, (), chrom)
    tokens = tuple(
        (0, int(tok), "") if tok.isdigit() else (1, 0, tok.lower())
        for tok in _TOKEN_RE.findall(chrom)
    )
    return (4, 0, tokens, chrom)


class FrequencyDistribution:
    """Histogram of Crick-Watson peak distances.

    When ``binsize == 1`` ("no bins"), ``get_bin(x)`` returns ``int(x)`` so
    ``mode()`` returns the exact integer mode rather than ``d + 0.5``.
    When ``binsize > 1``, each bin covers ``[bin_left, bin_left + binsize)``
    with center ``start + ((x - start) // binsize) * binsize + binsize / 2.0``.
    """

    __slots__ = ("start", "end", "binsize", "counts")

    def __init__(self, start: int, end: int, binsize: int = 1) -> None:
        if binsize < 1:
            raise ValueError(f"binsize must be >= 1, got {binsize}")
        self.start: int = int(start)
        self.end: int = int(end)
        self.binsize: int = int(binsize)
        self.counts: dict[int | float, int] = {}

    def get_bin(self, x: int | float) -> int | float:
        """Map distance ``x`` to its exact bin key."""
        if self.binsize == 1:
            return int(x)
        return self.start + ((x - self.start) // self.binsize) * self.binsize + self.binsize / 2.0

    def add(self, x: int | float, count: int = 1) -> None:
        """Record ``count`` observations at distance ``x``."""
        b = self.get_bin(x)
        self.counts[b] = self.counts.get(b, 0) + count

    def mode(self) -> int | float | None:
        """Return the bin with highest frequency, or ``None`` if empty."""
        nonzero = [(b, c) for b, c in self.counts.items() if c > 0]
        if not nonzero:
            return None
        nonzero.sort(key=lambda kv: kv[0])
        best_bin, _ = max(nonzero, key=lambda kv: kv[1])
        return best_bin

    def total(self) -> int:
        """Return the sum of all recorded counts."""
        return sum(c for c in self.counts.values() if c > 0)

    def to_dict(self) -> dict[float, int]:
        """Return a sorted dictionary of non-zero bin counts."""
        return {b: self.counts[b] for b in sorted(self.counts) if self.counts[b] > 0}


def _try_int(value: str) -> int | None:
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _try_float(value: str, default: float = 0.0) -> float:
    if not value or value == ".":
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _parse_gff_attrs(attr_str: str) -> tuple[float, float]:
    """Extract optional ``stddev`` and ``height`` from a GFF3 column-9 string."""
    stddev = 0.0
    height = 0.0
    if not attr_str or attr_str == ".":
        return stddev, height
    for part in attr_str.split(";"):
        part = part.strip()
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        key = key.strip().lower()
        if key == "stddev":
            stddev = _try_float(val.strip(), 0.0)
        elif key == "height":
            height = _try_float(val.strip(), 0.0)
    return stddev, height


def _is_gzip_file(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _open_text_read(path: Path) -> IO[str]:
    if _is_gzip_file(path):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, "r", encoding="utf-8", newline="")


def _open_text_write(path: Path, gzip_output: bool) -> IO[str]:
    if gzip_output:
        return gzip.open(path, "wt", encoding="utf-8", newline="")
    return open(path, "w", encoding="utf-8", newline="")


def parse_peak_file(path: str | Path) -> list[CalledPeak]:
    """Parse peaks from 9-col GFF3, 6-col BED, or 5-col TXT (plain or ``.gz``).

    Blank lines, ``#`` comments, UCSC ``track``/``browser`` headers, and
    non-numeric header rows are skipped cleanly without ever dropping row 1 of
    headerless peak files.
    """
    file_path = Path(path)
    peaks: list[CalledPeak] = []

    with _open_text_read(file_path) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            lower = line.lower()
            if lower.startswith("track ") or lower.startswith("browser "):
                continue

            cols = line.split("\t")
            if len(cols) < 5:
                cols = line.split()
            n_cols = len(cols)
            if n_cols < 5:
                continue

            # 1) 9-column GFF3: chrom, source, feature, start, end, score, strand, frame, attr
            if n_cols >= 9:
                start = _try_int(cols[3])
                end = _try_int(cols[4])
                if start is not None and end is not None:
                    chrom = cols[0]
                    value = _try_float(cols[5], 0.0)
                    strand = cols[6]
                    stddev, height = _parse_gff_attrs(cols[8])
                    peaks.append(
                        CalledPeak(
                            chrom=chrom,
                            strand=strand,
                            index=(start + end) // 2,
                            start=start,
                            end=end,
                            value=value,
                            stddev=stddev,
                            height=height,
                        )
                    )
                    continue

            # 2) 5-column (or 6-column with stddev) TXT: chrom, strand, start, end, value[, stddev]
            if cols[1] in ("+", "-", "."):
                start = _try_int(cols[2])
                end = _try_int(cols[3])
                if start is not None and end is not None:
                    chrom = cols[0]
                    strand = cols[1]
                    value = _try_float(cols[4], 0.0)
                    stddev = _try_float(cols[5], 0.0) if n_cols >= 6 else 0.0
                    peaks.append(
                        CalledPeak(
                            chrom=chrom,
                            strand=strand,
                            index=(start + end) // 2,
                            start=start,
                            end=end,
                            value=value,
                            stddev=stddev,
                        )
                    )
                    continue

            # 3) 6-column BED: chrom, start(0-based), end(1-based), name, score, strand
            if n_cols >= 6 and cols[5] in ("+", "-", "."):
                start0 = _try_int(cols[1])
                end1 = _try_int(cols[2])
                if start0 is not None and end1 is not None:
                    chrom = cols[0]
                    start = start0 + 1 if end1 > start0 else start0
                    end = end1
                    value = _try_float(cols[4], 0.0)
                    strand = cols[5]
                    peaks.append(
                        CalledPeak(
                            chrom=chrom,
                            strand=strand,
                            index=(start + end) // 2,
                            start=start,
                            end=end,
                            value=value,
                        )
                    )
                    continue

    return peaks


def compute_perc95(peaks: Sequence[CalledPeak]) -> float:
    """Compute the 95th-percentile peak score safely (returns ``0.0`` if empty)."""
    if not peaks:
        return 0.0
    values = sorted(p.value for p in peaks)
    idx = min(int(len(values) * 0.95), len(values) - 1)
    return float(values[idx])


def _filter_tag(threshold: float) -> str:
    if threshold >= 1.0:
        return f"fa{int(threshold)}"
    if threshold > 0.0:
        return f"f{int(round(threshold * 100))}"
    return "f0"


def _apply_threshold(
    peaks: Sequence[CalledPeak], threshold: float, perc95: float
) -> list[CalledPeak]:
    if threshold <= 0.0:
        return list(peaks)
    cutoff = float(threshold) if threshold >= 1.0 else threshold * perc95
    return [p for p in peaks if p.value > cutoff]


def _group_by_chrom_strand(
    peaks: Sequence[CalledPeak],
) -> tuple[dict[str, list[CalledPeak]], dict[str, list[CalledPeak]], list[str]]:
    watson_by_chrom: dict[str, list[CalledPeak]] = defaultdict(list)
    crick_by_chrom: dict[str, list[CalledPeak]] = defaultdict(list)
    chrom_order: list[str] = []
    seen_chroms: set[str] = set()

    for p in peaks:
        if p.chrom not in seen_chroms:
            seen_chroms.add(p.chrom)
            chrom_order.append(p.chrom)
        if p.strand == "+":
            watson_by_chrom[p.chrom].append(p)
        elif p.strand == "-":
            crick_by_chrom[p.chrom].append(p)

    return watson_by_chrom, crick_by_chrom, chrom_order


def _compute_preview_distribution(
    watson_by_chrom: dict[str, list[CalledPeak]],
    crick_sorted_by_chrom: dict[str, tuple[list[CalledPeak], list[int]]],
    up_distance: int,
    down_distance: int,
    binsize: int,
) -> FrequencyDistribution:
    dist = FrequencyDistribution(-up_distance, down_distance, binsize=binsize)
    counts = dist.counts
    start = dist.start
    is_unit_bin = binsize == 1

    for chrom, watsons in watson_by_chrom.items():
        crick_entry = crick_sorted_by_chrom.get(chrom)
        if not crick_entry:
            continue
        _, crick_mids = crick_entry
        if not crick_mids:
            continue

        if is_unit_bin:
            for w in watsons:
                w_mid = w.midpoint
                lo = bisect_left(crick_mids, w_mid - up_distance)
                hi = bisect_right(crick_mids, w_mid + down_distance)
                for idx in range(lo, hi):
                    d = crick_mids[idx] - w_mid
                    counts[d] = counts.get(d, 0) + 1
        else:
            half_bin = binsize / 2.0
            for w in watsons:
                w_mid = w.midpoint
                lo = bisect_left(crick_mids, w_mid - up_distance)
                hi = bisect_right(crick_mids, w_mid + down_distance)
                for idx in range(lo, hi):
                    d = crick_mids[idx] - w_mid
                    b = start + ((d - start) // binsize) * binsize + half_bin
                    counts[b] = counts.get(b, 0) + 1

    return dist


def _sort_pairs(pairs: list[PeakPair], sort_chrom: str, sort_score: str) -> None:
    """Sort ``PeakPair`` objects in place before serialization.

    When ``sort_score == "none"``, pairs are ordered by chromosome
    (``sort_chrom``) and ascending midpoint. When ``sort_score`` is ``"asc"``
    or ``"desc"``, pairs are ordered by score with chromosome and midpoint
    acting as deterministic tie-breakers (matching legacy ``cwpair_v2.py``).
    """
    if sort_chrom == "none" and sort_score == "none":
        return

    # Deterministic base order by midpoint within chromosome.
    pairs.sort(key=lambda p: (p.midpoint, p.watson.start, p.crick.start))

    if sort_chrom == "asc":
        pairs.sort(key=lambda p: natural_chrom_key(p.chrom))
    elif sort_chrom == "desc":
        pairs.sort(key=lambda p: natural_chrom_key(p.chrom), reverse=True)

    if sort_score == "asc":
        pairs.sort(key=lambda p: p.value)
    elif sort_score == "desc":
        pairs.sort(key=lambda p: p.value, reverse=True)


def pair_peaks(
    peaks: Sequence[CalledPeak],
    *,
    method: str = "mode",
    up_distance: int = 50,
    down_distance: int = 100,
    binsize: int = 1,
    threshold: float = 0.0,
    sort_chrom: str = "asc",
    sort_score: str = "none",
) -> CWPairResult:
    """Pair Watson (+) and Crick (-) peaks into unified binding-site pairs.

    Parameters
    ----------
    peaks:
        Sequence of strand-specific ``CalledPeak`` objects.
    method:
        Pairing heuristic: ``"mode"``, ``"closest"``, or ``"largest"``.
    up_distance:
        Maximum upstream distance (Crick upstream of Watson, i.e. ``d >= -up_distance``).
    down_distance:
        Maximum downstream distance (Crick downstream of Watson, i.e. ``d <= down_distance``).
    binsize:
        Histogram bin width for mode estimation (``1`` = exact integer distances).
    threshold:
        Peak score filter: ``0.0`` disables filtering, ``0 < threshold < 1``
        filters at ``threshold * perc95``, and ``threshold >= 1`` filters at
        absolute value ``>= threshold``.
    sort_chrom:
        Natural chromosome sort order: ``"asc"``, ``"desc"``, or ``"none"``.
    sort_score:
        Pair score sort order: ``"asc"``, ``"desc"``, or ``"none"``.
    """
    method_norm = method.lower()
    if method_norm not in VALID_PAIR_METHODS:
        if method_norm == "all":
            raise ValueError(
                "method='all' runs all three pairing methods and is supported by "
                "process_cwpair_file(); pass 'mode', 'closest', or 'largest' to pair_peaks()."
            )
        raise ValueError(f"Unsupported pairing method {method!r}; expected one of {VALID_PAIR_METHODS}")

    if binsize < 1:
        raise ValueError(f"binsize must be >= 1, got {binsize}")
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    if -up_distance > down_distance:
        raise ValueError(
            f"Invalid distance window: -up_distance ({-up_distance}) > down_distance ({down_distance})"
        )

    sort_chrom_norm = sort_chrom.lower()
    sort_score_norm = sort_score.lower()
    if sort_chrom_norm not in VALID_SORT_ORDERS:
        raise ValueError(f"Invalid sort_chrom {sort_chrom!r}; expected one of {VALID_SORT_ORDERS}")
    if sort_score_norm not in VALID_SORT_ORDERS:
        raise ValueError(f"Invalid sort_score {sort_score!r}; expected one of {VALID_SORT_ORDERS}")

    # Only strand-specific Watson (+) / Crick (-) peaks participate in pairing.
    stranded_peaks = [p for p in peaks if p.strand in ("+", "-")]
    perc95 = compute_perc95(stranded_peaks)
    filtered = _apply_threshold(stranded_peaks, threshold, perc95)

    watson_by_chrom, crick_by_chrom, chrom_order = _group_by_chrom_strand(filtered)

    # Sort Crick peaks explicitly by (midpoint, start, end, -value) per chromosome.
    crick_sorted_by_chrom: dict[str, tuple[list[CalledPeak], list[int]]] = {}
    for chrom, cricks in crick_by_chrom.items():
        cricks_sorted = sorted(cricks, key=lambda c: (c.midpoint, c.start, c.end, -c.value))
        crick_mids = [c.midpoint for c in cricks_sorted]
        crick_sorted_by_chrom[chrom] = (cricks_sorted, crick_mids)

    preview_dist_obj = _compute_preview_distribution(
        watson_by_chrom, crick_sorted_by_chrom, up_distance, down_distance, binsize
    )
    preview_mode = preview_dist_obj.mode()

    pairs: list[PeakPair] = []
    orphans: list[CalledPeak] = []
    final_dist_obj = FrequencyDistribution(-up_distance, down_distance, binsize=binsize)

    for chrom in chrom_order:
        watsons = watson_by_chrom.get(chrom, [])
        crick_entry = crick_sorted_by_chrom.get(chrom)

        if not crick_entry or not crick_entry[0]:
            orphans.extend(watsons)
            continue

        cricks, crick_mids = crick_entry
        if not watsons:
            orphans.extend(cricks)
            continue

        # For mode method, if preview_mode is None there are no valid pairs at all.
        if method_norm == "mode" and preview_mode is None:
            orphans.extend(watsons)
            orphans.extend(cricks)
            continue

        # Sort Watson peaks by descending value so strongest peaks match first.
        watsons_sorted = sorted(
            watsons, key=lambda w: (-w.value, w.midpoint, w.start, w.end)
        )

        # Path-compressed Union-Find "next available index" jump array.
        n_crick = len(cricks)
        parent = list(range(n_crick + 1))

        def find_next(i: int) -> int:
            root = i
            while parent[root] != root:
                root = parent[root]
            cur = i
            while parent[cur] != root:
                nxt = parent[cur]
                parent[cur] = root
                cur = nxt
            return root

        if method_norm == "mode":
            assert preview_mode is not None
            target_mode = preview_mode
            for w in watsons_sorted:
                w_mid = w.midpoint
                lo = bisect_left(crick_mids, w_mid - up_distance)
                hi = bisect_right(crick_mids, w_mid + down_distance)

                best_idx = -1
                best_diff: float = float("inf")
                best_val: float = float("-inf")

                idx = find_next(lo)
                while idx < hi:
                    c = cricks[idx]
                    diff = abs((crick_mids[idx] - w_mid) - target_mode)
                    if diff < best_diff or (diff == best_diff and c.value > best_val):
                        best_diff = diff
                        best_val = c.value
                        best_idx = idx
                    idx = find_next(idx + 1)

                if best_idx != -1:
                    c = cricks[best_idx]
                    parent[best_idx] = find_next(best_idx + 1)
                    cw_dist = int(crick_mids[best_idx] - w_mid)
                    pair_mid = (w.start + w.end + c.start + c.end) // 4
                    pairs.append(
                        PeakPair(
                            chrom=chrom,
                            watson=w,
                            crick=c,
                            midpoint=pair_mid,
                            value=float(w.value + c.value),
                            cw_distance=cw_dist,
                        )
                    )
                    final_dist_obj.add(cw_dist)
                else:
                    orphans.append(w)

        elif method_norm == "closest":
            for w in watsons_sorted:
                w_mid = w.midpoint
                lo = bisect_left(crick_mids, w_mid - up_distance)
                hi = bisect_right(crick_mids, w_mid + down_distance)

                best_idx = -1
                # Legacy match_closest preference: non-negative distances (d >= 0,
                # smallest first) preferred over negative distances (less negative
                # / closest to 0 preferred); tie-break by higher Crick value.
                best_is_neg = 2
                best_mag = 0
                best_val = float("-inf")

                idx = find_next(lo)
                while idx < hi:
                    c = cricks[idx]
                    d = crick_mids[idx] - w_mid
                    if d >= 0:
                        is_neg = 0
                        mag = d
                    else:
                        is_neg = 1
                        mag = -d

                    if (
                        is_neg < best_is_neg
                        or (is_neg == best_is_neg and mag < best_mag)
                        or (is_neg == best_is_neg and mag == best_mag and c.value > best_val)
                    ):
                        best_is_neg = is_neg
                        best_mag = mag
                        best_val = c.value
                        best_idx = idx
                    idx = find_next(idx + 1)

                if best_idx != -1:
                    c = cricks[best_idx]
                    parent[best_idx] = find_next(best_idx + 1)
                    cw_dist = int(crick_mids[best_idx] - w_mid)
                    pair_mid = (w.start + w.end + c.start + c.end) // 4
                    pairs.append(
                        PeakPair(
                            chrom=chrom,
                            watson=w,
                            crick=c,
                            midpoint=pair_mid,
                            value=float(w.value + c.value),
                            cw_distance=cw_dist,
                        )
                    )
                    final_dist_obj.add(cw_dist)
                else:
                    orphans.append(w)

        else:  # method_norm == "largest"
            for w in watsons_sorted:
                w_mid = w.midpoint
                lo = bisect_left(crick_mids, w_mid - up_distance)
                hi = bisect_right(crick_mids, w_mid + down_distance)

                best_idx = -1
                best_val = float("-inf")
                best_abs_d = 0
                best_is_neg = 2

                idx = find_next(lo)
                while idx < hi:
                    c = cricks[idx]
                    d = crick_mids[idx] - w_mid
                    abs_d = d if d >= 0 else -d
                    is_neg = 0 if d >= 0 else 1

                    if (
                        c.value > best_val
                        or (c.value == best_val and abs_d < best_abs_d)
                        or (c.value == best_val and abs_d == best_abs_d and is_neg < best_is_neg)
                    ):
                        best_val = c.value
                        best_abs_d = abs_d
                        best_is_neg = is_neg
                        best_idx = idx
                    idx = find_next(idx + 1)

                if best_idx != -1:
                    c = cricks[best_idx]
                    parent[best_idx] = find_next(best_idx + 1)
                    cw_dist = int(crick_mids[best_idx] - w_mid)
                    pair_mid = (w.start + w.end + c.start + c.end) // 4
                    pairs.append(
                        PeakPair(
                            chrom=chrom,
                            watson=w,
                            crick=c,
                            midpoint=pair_mid,
                            value=float(w.value + c.value),
                            cw_distance=cw_dist,
                        )
                    )
                    final_dist_obj.add(cw_dist)
                else:
                    orphans.append(w)

        # Collect all remaining unmatched Crick peaks as orphans.
        idx = find_next(0)
        while idx < n_crick:
            orphans.append(cricks[idx])
            idx = find_next(idx + 1)

    _sort_pairs(pairs, sort_chrom_norm, sort_score_norm)
    orphans.sort(key=lambda p: (natural_chrom_key(p.chrom), p.start, p.end, p.strand))

    return CWPairResult(
        method=method_norm,
        pairs=pairs,
        orphans=orphans,
        preview_mode=preview_mode,
        final_mode=final_dist_obj.mode(),
        perc95=perc95,
        preview_dist=preview_dist_obj.to_dict(),
        final_dist=final_dist_obj.to_dict(),
    )


def _clean_stem(path: Path) -> str:
    """Strip optional ``.gz`` and peak file extension while preserving multi-dot stems."""
    name = path.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    stem, _ = os.path.splitext(name)
    return stem or name


def _write_summary(
    pairs: Sequence[PeakPair],
    output_path: Path,
    fmt: str,
    gzip_output: bool,
) -> None:
    fmt_norm = fmt.lower()
    with _open_text_write(output_path, gzip_output) as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        if fmt_norm in ("gff", "gff3"):
            for pair in pairs:
                writer.writerow(
                    [
                        pair.chrom,
                        "cwpair",
                        ".",
                        pair.midpoint,
                        pair.midpoint + 1,
                        pair.value,
                        ".",
                        ".",
                        f"cw_distance={int(pair.cw_distance)}",
                    ]
                )
        else:
            writer.writerow(
                ["chrom", "midpoint", "midpoint+1", "c-w reads sum", "c-w distance (bp)"]
            )
            for pair in pairs:
                writer.writerow(
                    [
                        pair.chrom,
                        pair.midpoint,
                        pair.midpoint + 1,
                        pair.value,
                        int(pair.cw_distance),
                    ]
                )


def _write_details(
    pairs: Sequence[PeakPair],
    output_path: Path,
    gzip_output: bool,
) -> None:
    with _open_text_write(output_path, gzip_output) as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "chrom",
                "start",
                "end",
                "value",
                "strand",
                "chrom",
                "start",
                "end",
                "value",
                "strand",
                "midpoint",
                "c-w reads sum",
                "c-w distance (bp)",
            ]
        )
        for pair in pairs:
            w = pair.watson
            c = pair.crick
            writer.writerow(
                [
                    pair.chrom,
                    w.start,
                    w.end,
                    w.value,
                    "+",
                    pair.chrom,
                    c.start,
                    c.end,
                    c.value,
                    "-",
                    pair.midpoint,
                    pair.value,
                    int(pair.cw_distance),
                ]
            )


def _write_orphans(
    orphans: Sequence[CalledPeak],
    output_path: Path,
    gzip_output: bool,
) -> None:
    with _open_text_write(output_path, gzip_output) as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["chrom", "strand", "start", "end", "value"])
        for peak in orphans:
            writer.writerow([peak.chrom, peak.strand, peak.start, peak.end, peak.value])


def _render_histogram_ax(
    ax: Any,
    dist: dict[float, int],
    mode_val: int | float | None,
    *,
    up_distance: int,
    down_distance: int,
    binsize: int,
    title: str,
    color: str,
) -> None:
    if dist:
        xs = list(dist.keys())
        ys = list(dist.values())
        bar_width = max(0.8 * binsize, 0.8)
        ax.bar(xs, ys, width=bar_width, color=color, edgecolor="none", alpha=0.85)
        if mode_val is not None:
            ax.axvline(
                mode_val,
                color="#d62728",
                linestyle="--",
                linewidth=1.2,
                label=f"mode = {mode_val}",
            )
            ax.legend(loc="upper right", frameon=False, fontsize=9)
    else:
        ax.text(
            0.5,
            0.5,
            "No pairs in window",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#666666",
            fontsize=10,
        )

    ax.set_xlim(-up_distance - binsize, down_distance + binsize)
    ax.set_xlabel("C-W distance (bp)")
    ax.set_ylabel("Pair count")
    ax.set_title(title, fontsize=10)


def _write_plots_data(
    *,
    method: str,
    num_pairs: int,
    preview_dist: dict[float, int],
    preview_mode: int | float | None,
    final_dist: dict[float, int],
    final_mode: int | float | None,
    output_dir: Path,
    stem: str,
    up_distance: int,
    down_distance: int,
    binsize: int,
    plot_format: str,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ext = plot_format.lower().lstrip(".")
    if ext not in VALID_PLOT_FORMATS:
        raise ValueError(
            f"Unsupported plot_format {plot_format!r}; expected one of {VALID_PLOT_FORMATS}"
        )

    preview_path = output_dir / f"P_{stem}.{ext}"
    final_path = output_dir / f"F_{stem}.{ext}"
    combined_path = output_dir / f"C_{stem}.{ext}"

    # 1) Preview plot (P_)
    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        _render_histogram_ax(
            ax,
            preview_dist,
            preview_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=f"Preview C-W Distance Distribution ({method}, mode={preview_mode})",
            color="#4c78a8",
        )
        fig.tight_layout()
        fig.savefig(preview_path, format=ext)
    finally:
        plt.close(fig)

    # 2) Final paired plot (F_)
    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        _render_histogram_ax(
            ax,
            final_dist,
            final_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=(
                f"Final C-W Distance Distribution ({method}, "
                f"pairs={num_pairs}, mode={final_mode})"
            ),
            color="#54a24b",
        )
        fig.tight_layout()
        fig.savefig(final_path, format=ext)
    finally:
        plt.close(fig)

    # 3) Combined plot (C_)
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    try:
        _render_histogram_ax(
            ax_top,
            preview_dist,
            preview_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=f"Preview Distribution (mode={preview_mode})",
            color="#4c78a8",
        )
        ax_top.set_xlabel("")
        _render_histogram_ax(
            ax_bot,
            final_dist,
            final_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=f"Final Paired Distribution ({method}, mode={final_mode})",
            color="#54a24b",
        )
        fig.tight_layout()
        fig.savefig(combined_path, format=ext)
    finally:
        plt.close(fig)

    return {
        "preview_plot": str(preview_path),
        "final_plot": str(final_path),
        "combined_plot": str(combined_path),
    }


def _write_plots(
    result: CWPairResult,
    output_dir: Path,
    stem: str,
    *,
    up_distance: int,
    down_distance: int,
    binsize: int,
    plot_format: str,
) -> dict[str, str]:
    return _write_plots_data(
        method=result.method,
        num_pairs=len(result.pairs),
        preview_dist=result.preview_dist,
        preview_mode=result.preview_mode,
        final_dist=result.final_dist,
        final_mode=result.final_mode,
        output_dir=output_dir,
        stem=stem,
        up_distance=up_distance,
        down_distance=down_distance,
        binsize=binsize,
        plot_format=plot_format,
    )


def _write_all_methods_combined_plot_data(
    summaries_by_method: dict[str, tuple[dict[float, int], int, int | float | None]],
    output_path: Path,
    *,
    up_distance: int,
    down_distance: int,
    binsize: int,
    plot_format: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ext = plot_format.lower().lstrip(".")
    colors = {"mode": "#1f77b4", "closest": "#d62728", "largest": "#2ca02c"}

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    try:
        has_data = False
        for method_name, (final_dist, num_pairs, final_mode) in summaries_by_method.items():
            if final_dist:
                has_data = True
                xs = list(final_dist.keys())
                ys = list(final_dist.values())
                ax.plot(
                    xs,
                    ys,
                    label=f"{method_name} (n={num_pairs}, mode={final_mode})",
                    color=colors.get(method_name, "#333333"),
                    linewidth=1.8,
                )
        if has_data:
            ax.legend(loc="upper right", frameon=False, fontsize=9)
        else:
            ax.text(
                0.5,
                0.5,
                "No pairs in window",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#666666",
                fontsize=10,
            )
        ax.set_xlim(-up_distance - binsize, down_distance + binsize)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("C-W distance (bp)")
        ax.set_ylabel("Pair count")
        ax.set_title("Combined C-W Distance Distribution Across Methods", fontsize=10)
        fig.tight_layout()
        fig.savefig(output_path, format=ext)
    finally:
        plt.close(fig)


def _write_all_methods_combined_plot(
    results_by_method: dict[str, CWPairResult],
    output_path: Path,
    *,
    up_distance: int,
    down_distance: int,
    binsize: int,
    plot_format: str,
) -> None:
    summaries = {
        method_name: (res.final_dist, len(res.pairs), res.final_mode)
        for method_name, res in results_by_method.items()
    }
    _write_all_methods_combined_plot_data(
        summaries,
        output_path,
        up_distance=up_distance,
        down_distance=down_distance,
        binsize=binsize,
        plot_format=plot_format,
    )


def write_cwpair_statistics(stats_list: Sequence[dict]) -> None:
    """Write ``statistics.txt`` summary tables grouped by output directory."""
    if not stats_list:
        return

    by_file: dict[Path, list[dict]] = defaultdict(list)
    for entry in stats_list:
        if not entry:
            continue
        stats_path = entry.get("stats_path")
        if stats_path is not None:
            by_file[Path(stats_path)].append(entry)
            continue
        out_dir = entry.get("path") or entry.get("output_dir")
        if out_dir is not None:
            by_file[Path(out_dir) / "statistics.txt"].append(entry)

    headers = ["fname", "final_mode", "preview_mode", "perc95", "paired", "orphans"]

    for stats_path, entries in by_file.items():
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(headers)
            for row in entries:
                final_mode = row.get("final_mode")
                preview_mode = row.get("preview_mode")
                writer.writerow(
                    [
                        row.get("fname", ""),
                        "NA" if final_mode is None else final_mode,
                        "NA" if preview_mode is None else preview_mode,
                        f"{float(row.get('perc95', 0.0)):.4f}",
                        row.get("paired", row.get("paired_peaks", 0)),
                        row.get("orphans", row.get("orphan_peaks", 0)),
                    ]
                )


# ---------------------------------------------------------------------------
# Compact Columnar NumPy + Numba Pairing Backend (Low-Memory Streaming Mode)
# ---------------------------------------------------------------------------

ChromPeakColumns = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
]

_PreparedChrom = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
]


def _array_to_i64(arr: array) -> NDArray[np.int64]:
    if len(arr) == 0:
        return np.empty(0, dtype=np.int64)
    if arr.itemsize == 8:
        return np.frombuffer(arr, dtype=np.int64)
    return np.asarray(arr, dtype=np.int64)


def _array_to_f64(arr: array) -> NDArray[np.float64]:
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    if arr.itemsize == 8:
        return np.frombuffer(arr, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _load_compact_peak_columns(
    path: str | Path,
) -> tuple[dict[str, ChromPeakColumns], list[str]]:
    """Parse 9-col GFF3, 6-col BED, or 5-col TXT directly into compact columns.

    Retains only Watson (``+``) and Crick (``-``) peaks as per-chromosome
    ``(w_starts, w_ends, w_vals, c_starts, c_ends, c_vals)`` NumPy arrays
    (24 bytes/peak vs ~220 bytes for boxed ``CalledPeak`` objects), preserving
    headerless row 1 and skipping blank/comment/header lines identically to
    :func:`parse_peak_file`.
    """
    file_path = Path(path)
    raw_store: dict[str, tuple[array, array, array, array, array, array]] = {}
    chrom_order: list[str] = []

    last_chrom: str | None = None
    ws_app: Any = None
    we_app: Any = None
    wv_app: Any = None
    cs_app: Any = None
    ce_app: Any = None
    cv_app: Any = None

    with _open_text_read(file_path) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line[0] == "#":
                continue
            c0 = line[0]
            if c0 in ("t", "T", "b", "B"):
                lower = line.lower()
                if lower.startswith("track ") or lower.startswith("browser "):
                    continue

            cols = line.split("\t")
            n_cols = len(cols)
            if n_cols < 5:
                cols = line.split()
                n_cols = len(cols)
                if n_cols < 5:
                    continue

            chrom = ""
            strand = ""
            start = 0
            end = 0
            val_str = ""
            matched = False

            # 1) 9-column GFF3: chrom, source, feature, start, end, score, strand, frame, attr
            if n_cols >= 9:
                try:
                    start = int(cols[3])
                    end = int(cols[4])
                except ValueError:
                    pass
                else:
                    chrom = cols[0]
                    strand = cols[6]
                    val_str = cols[5]
                    matched = True

            # 2) 5-column (or 6-column with stddev) TXT: chrom, strand, start, end, value[, stddev]
            if not matched and cols[1] in ("+", "-", "."):
                try:
                    start = int(cols[2])
                    end = int(cols[3])
                except ValueError:
                    pass
                else:
                    chrom = cols[0]
                    strand = cols[1]
                    val_str = cols[4]
                    matched = True

            # 3) 6-column BED: chrom, start(0-based), end(1-based), name, score, strand
            if not matched and n_cols >= 6 and cols[5] in ("+", "-", "."):
                try:
                    start0 = int(cols[1])
                    end1 = int(cols[2])
                except ValueError:
                    pass
                else:
                    chrom = cols[0]
                    start = start0 + 1 if end1 > start0 else start0
                    end = end1
                    val_str = cols[4]
                    strand = cols[5]
                    matched = True

            if not matched or (strand != "+" and strand != "-"):
                continue

            if not val_str or val_str == ".":
                val = 0.0
            else:
                try:
                    val = float(val_str)
                except ValueError:
                    val = 0.0

            if chrom != last_chrom:
                entry = raw_store.get(chrom)
                if entry is None:
                    entry = (
                        array("q"),
                        array("q"),
                        array("d"),
                        array("q"),
                        array("q"),
                        array("d"),
                    )
                    raw_store[chrom] = entry
                    chrom_order.append(chrom)
                ws_app = entry[0].append
                we_app = entry[1].append
                wv_app = entry[2].append
                cs_app = entry[3].append
                ce_app = entry[4].append
                cv_app = entry[5].append
                last_chrom = chrom

            if strand == "+":
                ws_app(start)
                we_app(end)
                wv_app(val)
            else:
                cs_app(start)
                ce_app(end)
                cv_app(val)

    chrom_columns: dict[str, ChromPeakColumns] = {}
    for chrom in chrom_order:
        ws, we, wv, cs, ce, cv = raw_store.pop(chrom)
        chrom_columns[chrom] = (
            _array_to_i64(ws),
            _array_to_i64(we),
            _array_to_f64(wv),
            _array_to_i64(cs),
            _array_to_i64(ce),
            _array_to_f64(cv),
        )

    return chrom_columns, chrom_order


def _compute_perc95_compact(chrom_columns: dict[str, ChromPeakColumns]) -> float:
    """Compute global 95th-percentile score matching :func:`compute_perc95`."""
    parts: list[NDArray[np.float64]] = []
    for _, _, w_vals, _, _, c_vals in chrom_columns.values():
        if w_vals.size > 0:
            parts.append(w_vals)
        if c_vals.size > 0:
            parts.append(c_vals)
    if not parts:
        return 0.0
    all_vals = np.concatenate(parts) if len(parts) > 1 else parts[0]
    sorted_vals = np.sort(all_vals)
    n = int(sorted_vals.size)
    idx = min(int(n * 0.95), n - 1)
    return float(sorted_vals[idx])


def _filter_compact_columns(
    chrom_columns: dict[str, ChromPeakColumns],
    chrom_order: list[str],
    threshold: float,
    perc95: float,
) -> tuple[dict[str, ChromPeakColumns], list[str]]:
    """Filter compact per-chromosome peak arrays via boolean masks."""
    if threshold <= 0.0:
        return chrom_columns, chrom_order

    cutoff = float(threshold) if threshold >= 1.0 else threshold * perc95
    filtered: dict[str, ChromPeakColumns] = {}
    kept_order: list[str] = []

    for chrom in chrom_order:
        w_s, w_e, w_v, c_s, c_e, c_v = chrom_columns[chrom]
        if w_v.size > 0:
            w_mask = w_v > cutoff
            if not bool(w_mask.all()):
                w_s = w_s[w_mask]
                w_e = w_e[w_mask]
                w_v = w_v[w_mask]
        if c_v.size > 0:
            c_mask = c_v > cutoff
            if not bool(c_mask.all()):
                c_s = c_s[c_mask]
                c_e = c_e[c_mask]
                c_v = c_v[c_mask]
        if w_v.size > 0 or c_v.size > 0:
            filtered[chrom] = (w_s, w_e, w_v, c_s, c_e, c_v)
            kept_order.append(chrom)

    return filtered, kept_order


def _accumulate_preview_hist_numpy(
    w_mids: NDArray[np.int64],
    c_mids: NDArray[np.int64],
    up_distance: int,
    down_distance: int,
    binsize: int,
    counts: NDArray[np.int64],
) -> None:
    """Pure-NumPy vectorized preview histogram accumulator (fallback)."""
    if w_mids.size == 0 or c_mids.size == 0:
        return
    start = -up_distance
    lo_arr = np.searchsorted(c_mids, w_mids - up_distance, side="left")
    hi_arr = np.searchsorted(c_mids, w_mids + down_distance, side="right")
    spans = hi_arr - lo_arr
    active = np.flatnonzero(spans > 0)
    if active.size == 0:
        return

    chunk_size = 65_536
    n_bins = counts.size
    for pos in range(0, active.size, chunk_size):
        idx = active[pos : pos + chunk_size]
        los = lo_arr[idx]
        sp = spans[idx]
        total = int(sp.sum())
        if total == 0:
            continue
        w_rep = np.repeat(w_mids[idx], sp)
        offsets = np.arange(total, dtype=np.int64)
        starts_cum = np.repeat(np.cumsum(sp) - sp, sp)
        c_idx = np.repeat(los, sp) + (offsets - starts_cum)
        dists = c_mids[c_idx] - w_rep
        bins = (dists - start) if binsize == 1 else ((dists - start) // binsize)
        counts += np.bincount(bins, minlength=n_bins)


def _pair_chrom_fallback(
    w_starts: NDArray[np.int64],
    w_ends: NDArray[np.int64],
    w_mids: NDArray[np.int64],
    w_vals: NDArray[np.float64],
    c_starts: NDArray[np.int64],
    c_ends: NDArray[np.int64],
    c_mids: NDArray[np.int64],
    c_vals: NDArray[np.float64],
    method_id: int,
    target_mode: float,
    up_distance: int,
    down_distance: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Pure-Python/NumPy fallback pairing kernel with exact tie-breaking parity."""
    n_w = int(w_mids.shape[0])
    n_c = int(c_mids.shape[0])

    ws_list = w_starts.tolist()
    we_list = w_ends.tolist()
    wm_list = w_mids.tolist()
    wv_list = w_vals.tolist()
    cs_list = c_starts.tolist()
    ce_list = c_ends.tolist()
    cm_list = c_mids.tolist()
    cv_list = c_vals.tolist()

    parent = list(range(n_c + 1))

    def find_next(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        cur = i
        while parent[cur] != root:
            nxt = parent[cur]
            parent[cur] = root
            cur = nxt
        return root

    p_w_idx: list[int] = []
    p_c_idx: list[int] = []
    p_mid: list[int] = []
    p_val: list[float] = []
    p_dist: list[int] = []
    o_w_idx: list[int] = []

    if method_id == 0:  # mode
        for i in range(n_w):
            w_mid = wm_list[i]
            lo = bisect_left(cm_list, w_mid - up_distance)
            hi = bisect_right(cm_list, w_mid + down_distance)

            best_idx = -1
            best_diff = float("inf")
            best_val = float("-inf")

            idx = find_next(lo)
            while idx < hi:
                diff = abs((cm_list[idx] - w_mid) - target_mode)
                cv = cv_list[idx]
                if diff < best_diff or (diff == best_diff and cv > best_val):
                    best_diff = diff
                    best_val = cv
                    best_idx = idx
                idx = find_next(idx + 1)

            if best_idx != -1:
                parent[best_idx] = find_next(best_idx + 1)
                p_w_idx.append(i)
                p_c_idx.append(best_idx)
                p_mid.append((ws_list[i] + we_list[i] + cs_list[best_idx] + ce_list[best_idx]) // 4)
                p_val.append(float(wv_list[i] + cv_list[best_idx]))
                p_dist.append(cm_list[best_idx] - w_mid)
            else:
                o_w_idx.append(i)
    elif method_id == 1:  # closest
        for i in range(n_w):
            w_mid = wm_list[i]
            lo = bisect_left(cm_list, w_mid - up_distance)
            hi = bisect_right(cm_list, w_mid + down_distance)

            best_idx = -1
            best_is_neg = 2
            best_mag = 0
            best_val = float("-inf")

            idx = find_next(lo)
            while idx < hi:
                d = cm_list[idx] - w_mid
                if d >= 0:
                    is_neg = 0
                    mag = d
                else:
                    is_neg = 1
                    mag = -d
                cv = cv_list[idx]
                if (
                    is_neg < best_is_neg
                    or (is_neg == best_is_neg and mag < best_mag)
                    or (is_neg == best_is_neg and mag == best_mag and cv > best_val)
                ):
                    best_is_neg = is_neg
                    best_mag = mag
                    best_val = cv
                    best_idx = idx
                idx = find_next(idx + 1)

            if best_idx != -1:
                parent[best_idx] = find_next(best_idx + 1)
                p_w_idx.append(i)
                p_c_idx.append(best_idx)
                p_mid.append((ws_list[i] + we_list[i] + cs_list[best_idx] + ce_list[best_idx]) // 4)
                p_val.append(float(wv_list[i] + cv_list[best_idx]))
                p_dist.append(cm_list[best_idx] - w_mid)
            else:
                o_w_idx.append(i)
    else:  # largest
        for i in range(n_w):
            w_mid = wm_list[i]
            lo = bisect_left(cm_list, w_mid - up_distance)
            hi = bisect_right(cm_list, w_mid + down_distance)

            best_idx = -1
            best_val = float("-inf")
            best_abs_d = 0
            best_is_neg = 2

            idx = find_next(lo)
            while idx < hi:
                d = cm_list[idx] - w_mid
                if d >= 0:
                    abs_d = d
                    is_neg = 0
                else:
                    abs_d = -d
                    is_neg = 1
                cv = cv_list[idx]
                if (
                    cv > best_val
                    or (cv == best_val and abs_d < best_abs_d)
                    or (cv == best_val and abs_d == best_abs_d and is_neg < best_is_neg)
                ):
                    best_val = cv
                    best_abs_d = abs_d
                    best_is_neg = is_neg
                    best_idx = idx
                idx = find_next(idx + 1)

            if best_idx != -1:
                parent[best_idx] = find_next(best_idx + 1)
                p_w_idx.append(i)
                p_c_idx.append(best_idx)
                p_mid.append((ws_list[i] + we_list[i] + cs_list[best_idx] + ce_list[best_idx]) // 4)
                p_val.append(float(wv_list[i] + cv_list[best_idx]))
                p_dist.append(cm_list[best_idx] - w_mid)
            else:
                o_w_idx.append(i)

    o_c_idx: list[int] = []
    idx = find_next(0)
    while idx < n_c:
        o_c_idx.append(idx)
        idx = find_next(idx + 1)

    return (
        np.asarray(p_w_idx, dtype=np.int64),
        np.asarray(p_c_idx, dtype=np.int64),
        np.asarray(p_mid, dtype=np.int64),
        np.asarray(p_val, dtype=np.float64),
        np.asarray(p_dist, dtype=np.int64),
        np.asarray(o_w_idx, dtype=np.int64),
        np.asarray(o_c_idx, dtype=np.int64),
    )


if _HAS_NUMBA:

    @njit(cache=True)
    def _bisect_left_i64(arr: NDArray[np.int64], target: int) -> int:
        lo = 0
        hi = arr.shape[0]
        while lo < hi:
            mid = (lo + hi) >> 1
            if arr[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @njit(cache=True)
    def _bisect_right_i64(arr: NDArray[np.int64], target: int) -> int:
        lo = 0
        hi = arr.shape[0]
        while lo < hi:
            mid = (lo + hi) >> 1
            if arr[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @njit(cache=True)
    def _find_next_numba(parent: NDArray[np.int64], i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        cur = i
        while parent[cur] != root:
            nxt = parent[cur]
            parent[cur] = root
            cur = nxt
        return root

    @njit(cache=True)
    def _accumulate_preview_hist_numba(
        w_mids: NDArray[np.int64],
        c_mids: NDArray[np.int64],
        up_distance: int,
        down_distance: int,
        binsize: int,
        counts: NDArray[np.int64],
    ) -> None:
        n_w = w_mids.shape[0]
        n_c = c_mids.shape[0]
        if n_w == 0 or n_c == 0:
            return
        start = -up_distance
        if binsize == 1:
            for i in range(n_w):
                w_mid = w_mids[i]
                lo = _bisect_left_i64(c_mids, w_mid - up_distance)
                hi = _bisect_right_i64(c_mids, w_mid + down_distance)
                for j in range(lo, hi):
                    d = c_mids[j] - w_mid
                    counts[d - start] += 1
        else:
            for i in range(n_w):
                w_mid = w_mids[i]
                lo = _bisect_left_i64(c_mids, w_mid - up_distance)
                hi = _bisect_right_i64(c_mids, w_mid + down_distance)
                for j in range(lo, hi):
                    d = c_mids[j] - w_mid
                    counts[(d - start) // binsize] += 1

    @njit(cache=True)
    def _pair_chrom_numba(
        w_starts: NDArray[np.int64],
        w_ends: NDArray[np.int64],
        w_mids: NDArray[np.int64],
        w_vals: NDArray[np.float64],
        c_starts: NDArray[np.int64],
        c_ends: NDArray[np.int64],
        c_mids: NDArray[np.int64],
        c_vals: NDArray[np.float64],
        method_id: int,
        target_mode: float,
        up_distance: int,
        down_distance: int,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
    ]:
        n_w = w_mids.shape[0]
        n_c = c_mids.shape[0]
        max_pairs = n_w if n_w < n_c else n_c

        p_w_idx = np.empty(max_pairs, dtype=np.int64)
        p_c_idx = np.empty(max_pairs, dtype=np.int64)
        p_mid = np.empty(max_pairs, dtype=np.int64)
        p_val = np.empty(max_pairs, dtype=np.float64)
        p_dist = np.empty(max_pairs, dtype=np.int64)
        o_w_idx = np.empty(n_w, dtype=np.int64)

        parent = np.arange(n_c + 1, dtype=np.int64)
        n_pairs = 0
        n_o_w = 0

        if method_id == 0:  # mode
            for i in range(n_w):
                w_mid = w_mids[i]
                lo = _bisect_left_i64(c_mids, w_mid - up_distance)
                hi = _bisect_right_i64(c_mids, w_mid + down_distance)

                best_idx = -1
                best_diff = np.inf
                best_val = -np.inf

                idx = _find_next_numba(parent, lo)
                while idx < hi:
                    diff = abs(float(c_mids[idx] - w_mid) - target_mode)
                    cv = c_vals[idx]
                    if diff < best_diff or (diff == best_diff and cv > best_val):
                        best_diff = diff
                        best_val = cv
                        best_idx = idx
                    idx = _find_next_numba(parent, idx + 1)

                if best_idx != -1:
                    parent[best_idx] = _find_next_numba(parent, best_idx + 1)
                    p_w_idx[n_pairs] = i
                    p_c_idx[n_pairs] = best_idx
                    p_mid[n_pairs] = (
                        w_starts[i] + w_ends[i] + c_starts[best_idx] + c_ends[best_idx]
                    ) // 4
                    p_val[n_pairs] = w_vals[i] + c_vals[best_idx]
                    p_dist[n_pairs] = c_mids[best_idx] - w_mid
                    n_pairs += 1
                else:
                    o_w_idx[n_o_w] = i
                    n_o_w += 1

        elif method_id == 1:  # closest
            for i in range(n_w):
                w_mid = w_mids[i]
                lo = _bisect_left_i64(c_mids, w_mid - up_distance)
                hi = _bisect_right_i64(c_mids, w_mid + down_distance)

                best_idx = -1
                best_is_neg = 2
                best_mag = 0
                best_val = -np.inf

                idx = _find_next_numba(parent, lo)
                while idx < hi:
                    d = c_mids[idx] - w_mid
                    if d >= 0:
                        is_neg = 0
                        mag = d
                    else:
                        is_neg = 1
                        mag = -d
                    cv = c_vals[idx]
                    if (
                        is_neg < best_is_neg
                        or (is_neg == best_is_neg and mag < best_mag)
                        or (is_neg == best_is_neg and mag == best_mag and cv > best_val)
                    ):
                        best_is_neg = is_neg
                        best_mag = mag
                        best_val = cv
                        best_idx = idx
                    idx = _find_next_numba(parent, idx + 1)

                if best_idx != -1:
                    parent[best_idx] = _find_next_numba(parent, best_idx + 1)
                    p_w_idx[n_pairs] = i
                    p_c_idx[n_pairs] = best_idx
                    p_mid[n_pairs] = (
                        w_starts[i] + w_ends[i] + c_starts[best_idx] + c_ends[best_idx]
                    ) // 4
                    p_val[n_pairs] = w_vals[i] + c_vals[best_idx]
                    p_dist[n_pairs] = c_mids[best_idx] - w_mid
                    n_pairs += 1
                else:
                    o_w_idx[n_o_w] = i
                    n_o_w += 1

        else:  # largest
            for i in range(n_w):
                w_mid = w_mids[i]
                lo = _bisect_left_i64(c_mids, w_mid - up_distance)
                hi = _bisect_right_i64(c_mids, w_mid + down_distance)

                best_idx = -1
                best_val = -np.inf
                best_abs_d = 0
                best_is_neg = 2

                idx = _find_next_numba(parent, lo)
                while idx < hi:
                    d = c_mids[idx] - w_mid
                    if d >= 0:
                        abs_d = d
                        is_neg = 0
                    else:
                        abs_d = -d
                        is_neg = 1
                    cv = c_vals[idx]
                    if (
                        cv > best_val
                        or (cv == best_val and abs_d < best_abs_d)
                        or (cv == best_val and abs_d == best_abs_d and is_neg < best_is_neg)
                    ):
                        best_val = cv
                        best_abs_d = abs_d
                        best_is_neg = is_neg
                        best_idx = idx
                    idx = _find_next_numba(parent, idx + 1)

                if best_idx != -1:
                    parent[best_idx] = _find_next_numba(parent, best_idx + 1)
                    p_w_idx[n_pairs] = i
                    p_c_idx[n_pairs] = best_idx
                    p_mid[n_pairs] = (
                        w_starts[i] + w_ends[i] + c_starts[best_idx] + c_ends[best_idx]
                    ) // 4
                    p_val[n_pairs] = w_vals[i] + c_vals[best_idx]
                    p_dist[n_pairs] = c_mids[best_idx] - w_mid
                    n_pairs += 1
                else:
                    o_w_idx[n_o_w] = i
                    n_o_w += 1

        n_o_c_cap = n_c - n_pairs
        o_c_idx = np.empty(n_o_c_cap, dtype=np.int64)
        n_o_c = 0
        idx = _find_next_numba(parent, 0)
        while idx < n_c:
            o_c_idx[n_o_c] = idx
            n_o_c += 1
            idx = _find_next_numba(parent, idx + 1)

        return (
            p_w_idx[:n_pairs],
            p_c_idx[:n_pairs],
            p_mid[:n_pairs],
            p_val[:n_pairs],
            p_dist[:n_pairs],
            o_w_idx[:n_o_w],
            o_c_idx[:n_o_c],
        )


def _hist_counts_to_dict_and_mode(
    counts: NDArray[np.int64],
    start: int,
    binsize: int,
) -> tuple[dict[float, int], int | float | None]:
    nz = np.flatnonzero(counts)
    if nz.size == 0:
        return {}, None
    best_idx = int(np.argmax(counts))
    if binsize == 1:
        dist: dict[float, int] = {int(start + int(i)): int(counts[i]) for i in nz}
        mode_val: int | float | None = int(start + best_idx)
    else:
        half_bin = binsize / 2.0
        dist = {float(start + int(i) * binsize + half_bin): int(counts[i]) for i in nz}
        mode_val = float(start + best_idx * binsize + half_bin)
    return dist, mode_val


def _needs_csv_quoting(s: str) -> bool:
    return ("\t" in s) or ('"' in s) or ("\n" in s) or ("\r" in s)


def _write_summary_chrom_rows(
    fh: IO[str],
    chrom: str,
    pair_mid: NDArray[np.int64],
    pair_val: NDArray[np.float64],
    cw_dist: NDArray[np.int64],
    is_gff: bool,
) -> None:
    n = int(pair_mid.size)
    if n == 0:
        return
    if _needs_csv_quoting(chrom):
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for s in range(0, n, _WRITE_CHUNK_SIZE):
            e = min(s + _WRITE_CHUNK_SIZE, n)
            mids = pair_mid[s:e].tolist()
            vals = pair_val[s:e].tolist()
            dists = cw_dist[s:e].tolist()
            if is_gff:
                for m, v, d in zip(mids, vals, dists):
                    writer.writerow([chrom, "cwpair", ".", m, m + 1, v, ".", ".", f"cw_distance={d}"])
            else:
                for m, v, d in zip(mids, vals, dists):
                    writer.writerow([chrom, m, m + 1, v, d])
        return

    if is_gff:
        prefix = f"{chrom}\tcwpair\t.\t"
        for s in range(0, n, _WRITE_CHUNK_SIZE):
            e = min(s + _WRITE_CHUNK_SIZE, n)
            mids = pair_mid[s:e].tolist()
            vals = pair_val[s:e].tolist()
            dists = cw_dist[s:e].tolist()
            fh.write(
                "".join(
                    f"{prefix}{m}\t{m + 1}\t{v}\t.\t.\tcw_distance={d}\n"
                    for m, v, d in zip(mids, vals, dists)
                )
            )
    else:
        prefix = f"{chrom}\t"
        for s in range(0, n, _WRITE_CHUNK_SIZE):
            e = min(s + _WRITE_CHUNK_SIZE, n)
            mids = pair_mid[s:e].tolist()
            vals = pair_val[s:e].tolist()
            dists = cw_dist[s:e].tolist()
            fh.write(
                "".join(
                    f"{prefix}{m}\t{m + 1}\t{v}\t{d}\n"
                    for m, v, d in zip(mids, vals, dists)
                )
            )


def _write_details_chrom_rows(
    fh: IO[str],
    chrom: str,
    w_start: NDArray[np.int64],
    w_end: NDArray[np.int64],
    w_val: NDArray[np.float64],
    c_start: NDArray[np.int64],
    c_end: NDArray[np.int64],
    c_val: NDArray[np.float64],
    pair_mid: NDArray[np.int64],
    pair_val: NDArray[np.float64],
    cw_dist: NDArray[np.int64],
) -> None:
    n = int(pair_mid.size)
    if n == 0:
        return
    if _needs_csv_quoting(chrom):
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for s in range(0, n, _WRITE_CHUNK_SIZE):
            e = min(s + _WRITE_CHUNK_SIZE, n)
            for ws, we, wv, cs, ce, cv, m, v, d in zip(
                w_start[s:e].tolist(),
                w_end[s:e].tolist(),
                w_val[s:e].tolist(),
                c_start[s:e].tolist(),
                c_end[s:e].tolist(),
                c_val[s:e].tolist(),
                pair_mid[s:e].tolist(),
                pair_val[s:e].tolist(),
                cw_dist[s:e].tolist(),
            ):
                writer.writerow([chrom, ws, we, wv, "+", chrom, cs, ce, cv, "-", m, v, d])
        return

    c_pref = f"{chrom}\t"
    c_mid = f"\t+\t{chrom}\t"
    for s in range(0, n, _WRITE_CHUNK_SIZE):
        e = min(s + _WRITE_CHUNK_SIZE, n)
        fh.write(
            "".join(
                f"{c_pref}{ws}\t{we}\t{wv}{c_mid}{cs}\t{ce}\t{cv}\t-\t{m}\t{v}\t{d}\n"
                for ws, we, wv, cs, ce, cv, m, v, d in zip(
                    w_start[s:e].tolist(),
                    w_end[s:e].tolist(),
                    w_val[s:e].tolist(),
                    c_start[s:e].tolist(),
                    c_end[s:e].tolist(),
                    c_val[s:e].tolist(),
                    pair_mid[s:e].tolist(),
                    pair_val[s:e].tolist(),
                    cw_dist[s:e].tolist(),
                )
            )
        )


def _write_orphans_chrom_rows(
    fh: IO[str],
    chrom: str,
    o_start: NDArray[np.int64],
    o_end: NDArray[np.int64],
    o_val: NDArray[np.float64],
    o_is_crick: NDArray[np.uint8],
) -> None:
    n = int(o_start.size)
    if n == 0:
        return
    if _needs_csv_quoting(chrom):
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for s in range(0, n, _WRITE_CHUNK_SIZE):
            e = min(s + _WRITE_CHUNK_SIZE, n)
            for st, en, va, ic in zip(
                o_start[s:e].tolist(),
                o_end[s:e].tolist(),
                o_val[s:e].tolist(),
                o_is_crick[s:e].tolist(),
            ):
                writer.writerow([chrom, "-" if ic else "+", st, en, va])
        return

    w_pref = f"{chrom}\t+\t"
    c_pref = f"{chrom}\t-\t"
    for s in range(0, n, _WRITE_CHUNK_SIZE):
        e = min(s + _WRITE_CHUNK_SIZE, n)
        fh.write(
            "".join(
                f"{c_pref if ic else w_pref}{st}\t{en}\t{va}\n"
                for st, en, va, ic in zip(
                    o_start[s:e].tolist(),
                    o_end[s:e].tolist(),
                    o_val[s:e].tolist(),
                    o_is_crick[s:e].tolist(),
                )
            )
        )


def _write_summary_and_details_sorted_global(
    summary_path: Path,
    detail_path: Path,
    is_gff: bool,
    gzip_output: bool,
    chrom_names: list[str],
    chrom_ids: NDArray[np.int32],
    w_start: NDArray[np.int64],
    w_end: NDArray[np.int64],
    w_val: NDArray[np.float64],
    c_start: NDArray[np.int64],
    c_end: NDArray[np.int64],
    c_val: NDArray[np.float64],
    pair_mid: NDArray[np.int64],
    pair_val: NDArray[np.float64],
    cw_dist: NDArray[np.int64],
    order: NDArray[np.intp],
) -> None:
    n = int(order.size)
    any_quote = any(_needs_csv_quoting(ch) for ch in chrom_names)

    with (
        _open_text_write(summary_path, gzip_output) as s_fh,
        _open_text_write(detail_path, gzip_output) as d_fh,
    ):
        if not is_gff:
            s_fh.write("chrom\tmidpoint\tmidpoint+1\tc-w reads sum\tc-w distance (bp)\n")
        d_fh.write(
            "chrom\tstart\tend\tvalue\tstrand\tchrom\tstart\tend\tvalue\tstrand\t"
            "midpoint\tc-w reads sum\tc-w distance (bp)\n"
        )
        if n == 0:
            return

        if any_quote:
            s_writer = csv.writer(s_fh, delimiter="\t", lineterminator="\n")
            d_writer = csv.writer(d_fh, delimiter="\t", lineterminator="\n")
            for s in range(0, n, _WRITE_CHUNK_SIZE):
                idx = order[s : min(s + _WRITE_CHUNK_SIZE, n)]
                for cid, ws, we, wv, cs, ce, cv, m, v, d in zip(
                    chrom_ids[idx].tolist(),
                    w_start[idx].tolist(),
                    w_end[idx].tolist(),
                    w_val[idx].tolist(),
                    c_start[idx].tolist(),
                    c_end[idx].tolist(),
                    c_val[idx].tolist(),
                    pair_mid[idx].tolist(),
                    pair_val[idx].tolist(),
                    cw_dist[idx].tolist(),
                ):
                    ch = chrom_names[cid]
                    if is_gff:
                        s_writer.writerow([ch, "cwpair", ".", m, m + 1, v, ".", ".", f"cw_distance={d}"])
                    else:
                        s_writer.writerow([ch, m, m + 1, v, d])
                    d_writer.writerow([ch, ws, we, wv, "+", ch, cs, ce, cv, "-", m, v, d])
            return

        for s in range(0, n, _WRITE_CHUNK_SIZE):
            idx = order[s : min(s + _WRITE_CHUNK_SIZE, n)]
            cids = chrom_ids[idx].tolist()
            ws_l = w_start[idx].tolist()
            we_l = w_end[idx].tolist()
            wv_l = w_val[idx].tolist()
            cs_l = c_start[idx].tolist()
            ce_l = c_end[idx].tolist()
            cv_l = c_val[idx].tolist()
            m_l = pair_mid[idx].tolist()
            v_l = pair_val[idx].tolist()
            d_l = cw_dist[idx].tolist()

            if is_gff:
                s_fh.write(
                    "".join(
                        f"{chrom_names[cid]}\tcwpair\t.\t{m}\t{m + 1}\t{v}\t.\t.\tcw_distance={d}\n"
                        for cid, m, v, d in zip(cids, m_l, v_l, d_l)
                    )
                )
            else:
                s_fh.write(
                    "".join(
                        f"{chrom_names[cid]}\t{m}\t{m + 1}\t{v}\t{d}\n"
                        for cid, m, v, d in zip(cids, m_l, v_l, d_l)
                    )
                )
            d_fh.write(
                "".join(
                    f"{chrom_names[cid]}\t{ws}\t{we}\t{wv}\t+\t{chrom_names[cid]}\t"
                    f"{cs}\t{ce}\t{cv}\t-\t{m}\t{v}\t{d}\n"
                    for cid, ws, we, wv, cs, ce, cv, m, v, d in zip(
                        cids, ws_l, we_l, wv_l, cs_l, ce_l, cv_l, m_l, v_l, d_l
                    )
                )
            )


def _process_cwpair_file_low_memory(
    in_path: Path,
    output_dir: str | Path | None,
    *,
    method_norm: str,
    methods: list[str],
    up_distance: int,
    down_distance: int,
    binsize: int,
    threshold: float,
    fmt_norm: str,
    plot_ext: str,
    sort_chrom_norm: str,
    sort_score_norm: str,
    gzip_output: bool,
    generate_plots: bool,
) -> list[dict]:
    stem = _clean_stem(in_path)
    attrs = f"{_filter_tag(threshold)}u{up_distance}d{down_distance}b{binsize}"
    is_gff = fmt_norm in ("gff", "gff3")
    summary_ext = "gff" if is_gff else "txt"
    gz_suffix = ".gz" if gzip_output else ""

    raw_chrom_cols, raw_chrom_order = _load_compact_peak_columns(in_path)
    perc95 = _compute_perc95_compact(raw_chrom_cols)
    chrom_cols, chrom_order = _filter_compact_columns(
        raw_chrom_cols, raw_chrom_order, threshold, perc95
    )
    del raw_chrom_cols

    # Pre-sort Crick arrays once per chromosome by (midpoint, start, end, -value).
    prepared: dict[str, _PreparedChrom] = {}
    for chrom in chrom_order:
        w_s, w_e, w_v, c_s, c_e, c_v = chrom_cols.pop(chrom)
        if c_s.size > 0:
            c_m = (c_s + c_e) // 2
            if c_s.size > 1:
                c_ord = np.lexsort((-c_v, c_e, c_s, c_m))
                c_s = np.ascontiguousarray(c_s[c_ord])
                c_e = np.ascontiguousarray(c_e[c_ord])
                c_m = np.ascontiguousarray(c_m[c_ord])
                c_v = np.ascontiguousarray(c_v[c_ord])
        else:
            c_m = np.empty(0, dtype=np.int64)
        prepared[chrom] = (w_s, w_e, w_v, c_s, c_e, c_m, c_v)
    del chrom_cols

    # Compute global preview distance histogram & mode once across all chromosomes.
    hist_start = -up_distance
    n_bins = (down_distance - hist_start) // binsize + 1
    use_dense_hist = n_bins <= _MAX_DENSE_HIST_BINS

    if use_dense_hist:
        preview_counts = np.zeros(n_bins, dtype=np.int64)
        hist_fn = _accumulate_preview_hist_numba if _HAS_NUMBA else _accumulate_preview_hist_numpy
        for chrom in chrom_order:
            w_s, w_e, _, _, _, c_m, _ = prepared[chrom]
            if w_s.size > 0 and c_m.size > 0:
                w_m = (w_s + w_e) // 2
                hist_fn(w_m, c_m, up_distance, down_distance, binsize, preview_counts)
        preview_dist, preview_mode = _hist_counts_to_dict_and_mode(
            preview_counts, hist_start, binsize
        )
        del preview_counts
    else:
        preview_dist_obj = FrequencyDistribution(-up_distance, down_distance, binsize=binsize)
        for chrom in chrom_order:
            w_s, w_e, _, _, _, c_m, _ = prepared[chrom]
            if w_s.size > 0 and c_m.size > 0:
                w_m_list = ((w_s + w_e) // 2).tolist()
                c_m_list = c_m.tolist()
                for wm in w_m_list:
                    lo = bisect_left(c_m_list, wm - up_distance)
                    hi = bisect_right(c_m_list, wm + down_distance)
                    for j in range(lo, hi):
                        preview_dist_obj.add(c_m_list[j] - wm)
        preview_dist = preview_dist_obj.to_dict()
        preview_mode = preview_dist_obj.mode()

    nat_chrom_order = sorted(chrom_order, key=natural_chrom_key)
    if sort_chrom_norm == "asc":
        pair_chrom_order = nat_chrom_order
    elif sort_chrom_norm == "desc":
        pair_chrom_order = list(reversed(nat_chrom_order))
    else:
        pair_chrom_order = list(chrom_order)

    pair_fn = _pair_chrom_numba if _HAS_NUMBA else _pair_chrom_fallback
    target_mode_f64 = float(preview_mode) if preview_mode is not None else 0.0
    stream_pairs = sort_score_norm == "none"
    stream_orphans = sort_chrom_norm == "asc"

    stats_list: list[dict] = []
    summaries_by_method: dict[str, tuple[dict[float, int], int, int | float | None]] = {}

    for m_idx, m in enumerate(methods):
        release_chroms = m_idx == len(methods) - 1
        method_id = _METHOD_TO_ID[m]

        if output_dir is None:
            method_dir = in_path.parent / f"cwpair_output_{m}_{attrs}"
        elif method_norm == "all":
            method_dir = Path(output_dir) / f"cwpair_output_{m}_{attrs}"
        else:
            method_dir = Path(output_dir)

        method_dir.mkdir(parents=True, exist_ok=True)

        summary_path = method_dir / f"S_{stem}.{summary_ext}{gz_suffix}"
        detail_path = method_dir / f"D_{stem}.txt{gz_suffix}"
        orphan_path = method_dir / f"O_{stem}.txt{gz_suffix}"

        final_counts: NDArray[np.int64] | None = (
            np.zeros(n_bins, dtype=np.int64) if use_dense_hist else None
        )
        final_dist_obj: FrequencyDistribution | None = (
            None
            if use_dense_hist
            else FrequencyDistribution(-up_distance, down_distance, binsize=binsize)
        )

        num_pairs = 0
        num_orphans = 0

        deferred_orphans: dict[
            str,
            tuple[
                NDArray[np.int64],
                NDArray[np.int64],
                NDArray[np.float64],
                NDArray[np.uint8],
            ],
        ] = {}

        # Compact scalar pair buffers used only when sort_score in ("asc", "desc").
        g_chrom_ids: list[NDArray[np.int32]] = []
        g_w_start: list[NDArray[np.int64]] = []
        g_w_end: list[NDArray[np.int64]] = []
        g_w_val: list[NDArray[np.float64]] = []
        g_c_start: list[NDArray[np.int64]] = []
        g_c_end: list[NDArray[np.int64]] = []
        g_c_val: list[NDArray[np.float64]] = []
        g_pair_mid: list[NDArray[np.int64]] = []
        g_pair_val: list[NDArray[np.float64]] = []
        g_cw_dist: list[NDArray[np.int64]] = []

        with ExitStack() as stack:
            s_fh: IO[str] | None = None
            d_fh: IO[str] | None = None
            o_fh: IO[str] | None = None

            if stream_pairs:
                s_fh = stack.enter_context(_open_text_write(summary_path, gzip_output))
                d_fh = stack.enter_context(_open_text_write(detail_path, gzip_output))
                if not is_gff:
                    s_fh.write(
                        "chrom\tmidpoint\tmidpoint+1\tc-w reads sum\tc-w distance (bp)\n"
                    )
                d_fh.write(
                    "chrom\tstart\tend\tvalue\tstrand\tchrom\tstart\tend\tvalue\tstrand\t"
                    "midpoint\tc-w reads sum\tc-w distance (bp)\n"
                )

            if stream_orphans:
                o_fh = stack.enter_context(_open_text_write(orphan_path, gzip_output))
                o_fh.write("chrom\tstrand\tstart\tend\tvalue\n")

            for chrom_id_idx, chrom in enumerate(pair_chrom_order):
                w_s, w_e, w_v, c_s, c_e, c_m, c_v = (
                    prepared.pop(chrom) if release_chroms else prepared[chrom]
                )

                o_s: NDArray[np.int64]
                o_e: NDArray[np.int64]
                o_v: NDArray[np.float64]
                o_ic: NDArray[np.uint8]

                if c_s.size == 0:
                    o_s, o_e, o_v = w_s, w_e, w_v
                    o_ic = np.zeros(w_s.size, dtype=np.uint8)
                elif w_s.size == 0:
                    o_s, o_e, o_v = c_s, c_e, c_v
                    o_ic = np.ones(c_s.size, dtype=np.uint8)
                elif m == "mode" and preview_mode is None:
                    o_s = np.concatenate((w_s, c_s))
                    o_e = np.concatenate((w_e, c_e))
                    o_v = np.concatenate((w_v, c_v))
                    o_ic = np.empty(o_s.size, dtype=np.uint8)
                    o_ic[: w_s.size] = 0
                    o_ic[w_s.size :] = 1
                else:
                    w_m = (w_s + w_e) // 2
                    if w_s.size > 1:
                        w_ord = np.lexsort((w_e, w_s, w_m, -w_v))
                        ws = np.ascontiguousarray(w_s[w_ord])
                        we = np.ascontiguousarray(w_e[w_ord])
                        wm = np.ascontiguousarray(w_m[w_ord])
                        wv = np.ascontiguousarray(w_v[w_ord])
                    else:
                        ws, we, wm, wv = w_s, w_e, w_m, w_v

                    p_w_idx, p_c_idx, p_mid, p_val, p_dist, o_w_idx, o_c_idx = pair_fn(
                        ws,
                        we,
                        wm,
                        wv,
                        c_s,
                        c_e,
                        c_m,
                        c_v,
                        method_id,
                        target_mode_f64,
                        up_distance,
                        down_distance,
                    )

                    n_p = int(p_mid.size)
                    if n_p > 0:
                        num_pairs += n_p
                        if final_counts is not None:
                            bins = (
                                (p_dist - hist_start)
                                if binsize == 1
                                else ((p_dist - hist_start) // binsize)
                            )
                            final_counts += np.bincount(bins, minlength=n_bins)
                        else:
                            assert final_dist_obj is not None
                            for d_val in p_dist.tolist():
                                final_dist_obj.add(d_val)

                        pw_s = ws[p_w_idx]
                        pw_e = we[p_w_idx]
                        pw_v = wv[p_w_idx]
                        pc_s = c_s[p_c_idx]
                        pc_e = c_e[p_c_idx]
                        pc_v = c_v[p_c_idx]

                        if sort_chrom_norm != "none" and n_p > 1:
                            p_ord = np.lexsort((pc_s, pw_s, p_mid))
                            pw_s = pw_s[p_ord]
                            pw_e = pw_e[p_ord]
                            pw_v = pw_v[p_ord]
                            pc_s = pc_s[p_ord]
                            pc_e = pc_e[p_ord]
                            pc_v = pc_v[p_ord]
                            p_mid = p_mid[p_ord]
                            p_val = p_val[p_ord]
                            p_dist = p_dist[p_ord]

                        if stream_pairs:
                            assert s_fh is not None and d_fh is not None
                            _write_summary_chrom_rows(s_fh, chrom, p_mid, p_val, p_dist, is_gff)
                            _write_details_chrom_rows(
                                d_fh,
                                chrom,
                                pw_s,
                                pw_e,
                                pw_v,
                                pc_s,
                                pc_e,
                                pc_v,
                                p_mid,
                                p_val,
                                p_dist,
                            )
                        else:
                            g_chrom_ids.append(np.full(n_p, chrom_id_idx, dtype=np.int32))
                            g_w_start.append(pw_s)
                            g_w_end.append(pw_e)
                            g_w_val.append(pw_v)
                            g_c_start.append(pc_s)
                            g_c_end.append(pc_e)
                            g_c_val.append(pc_v)
                            g_pair_mid.append(p_mid)
                            g_pair_val.append(p_val)
                            g_cw_dist.append(p_dist)

                    if o_w_idx.size > 0 and o_c_idx.size > 0:
                        o_s = np.concatenate((ws[o_w_idx], c_s[o_c_idx]))
                        o_e = np.concatenate((we[o_w_idx], c_e[o_c_idx]))
                        o_v = np.concatenate((wv[o_w_idx], c_v[o_c_idx]))
                        o_ic = np.empty(o_s.size, dtype=np.uint8)
                        o_ic[: o_w_idx.size] = 0
                        o_ic[o_w_idx.size :] = 1
                    elif o_w_idx.size > 0:
                        o_s = ws[o_w_idx]
                        o_e = we[o_w_idx]
                        o_v = wv[o_w_idx]
                        o_ic = np.zeros(o_s.size, dtype=np.uint8)
                    elif o_c_idx.size > 0:
                        o_s = c_s[o_c_idx]
                        o_e = c_e[o_c_idx]
                        o_v = c_v[o_c_idx]
                        o_ic = np.ones(o_s.size, dtype=np.uint8)
                    else:
                        o_s = np.empty(0, dtype=np.int64)
                        o_e = np.empty(0, dtype=np.int64)
                        o_v = np.empty(0, dtype=np.float64)
                        o_ic = np.empty(0, dtype=np.uint8)

                if o_s.size > 0:
                    num_orphans += int(o_s.size)
                    if o_s.size > 1:
                        o_ord = np.lexsort((o_ic, o_e, o_s))
                        o_s = o_s[o_ord]
                        o_e = o_e[o_ord]
                        o_v = o_v[o_ord]
                        o_ic = o_ic[o_ord]
                    if stream_orphans:
                        assert o_fh is not None
                        _write_orphans_chrom_rows(o_fh, chrom, o_s, o_e, o_v, o_ic)
                    else:
                        deferred_orphans[chrom] = (o_s, o_e, o_v, o_ic)

        if not stream_orphans:
            with _open_text_write(orphan_path, gzip_output) as o_fh_out:
                o_fh_out.write("chrom\tstrand\tstart\tend\tvalue\n")
                for chrom in nat_chrom_order:
                    entry = deferred_orphans.pop(chrom, None)
                    if entry is not None:
                        _write_orphans_chrom_rows(o_fh_out, chrom, *entry)

        if not stream_pairs:
            if g_pair_mid:
                all_cids = np.concatenate(g_chrom_ids) if len(g_chrom_ids) > 1 else g_chrom_ids[0]
                all_ws = np.concatenate(g_w_start) if len(g_w_start) > 1 else g_w_start[0]
                all_we = np.concatenate(g_w_end) if len(g_w_end) > 1 else g_w_end[0]
                all_wv = np.concatenate(g_w_val) if len(g_w_val) > 1 else g_w_val[0]
                all_cs = np.concatenate(g_c_start) if len(g_c_start) > 1 else g_c_start[0]
                all_ce = np.concatenate(g_c_end) if len(g_c_end) > 1 else g_c_end[0]
                all_cv = np.concatenate(g_c_val) if len(g_c_val) > 1 else g_c_val[0]
                all_mid = np.concatenate(g_pair_mid) if len(g_pair_mid) > 1 else g_pair_mid[0]
                all_val = np.concatenate(g_pair_val) if len(g_pair_val) > 1 else g_pair_val[0]
                all_dist = np.concatenate(g_cw_dist) if len(g_cw_dist) > 1 else g_cw_dist[0]
                g_chrom_ids.clear()
                g_w_start.clear()
                g_w_end.clear()
                g_w_val.clear()
                g_c_start.clear()
                g_c_end.clear()
                g_c_val.clear()
                g_pair_mid.clear()
                g_pair_val.clear()
                g_cw_dist.clear()

                score_key = all_val if sort_score_norm == "asc" else -all_val
                if sort_chrom_norm == "none":
                    order = np.lexsort((all_cs, all_ws, all_mid, score_key))
                else:
                    order = np.argsort(score_key, kind="stable")

                _write_summary_and_details_sorted_global(
                    summary_path,
                    detail_path,
                    is_gff,
                    gzip_output,
                    pair_chrom_order,
                    all_cids,
                    all_ws,
                    all_we,
                    all_wv,
                    all_cs,
                    all_ce,
                    all_cv,
                    all_mid,
                    all_val,
                    all_dist,
                    order,
                )
            else:
                empty_i32 = np.empty(0, dtype=np.int32)
                empty_i64 = np.empty(0, dtype=np.int64)
                empty_f64 = np.empty(0, dtype=np.float64)
                empty_idx = np.empty(0, dtype=np.intp)
                _write_summary_and_details_sorted_global(
                    summary_path,
                    detail_path,
                    is_gff,
                    gzip_output,
                    pair_chrom_order,
                    empty_i32,
                    empty_i64,
                    empty_i64,
                    empty_f64,
                    empty_i64,
                    empty_i64,
                    empty_f64,
                    empty_i64,
                    empty_f64,
                    empty_i64,
                    empty_idx,
                )

        if final_counts is not None:
            final_dist, final_mode = _hist_counts_to_dict_and_mode(
                final_counts, hist_start, binsize
            )
        else:
            assert final_dist_obj is not None
            final_dist = final_dist_obj.to_dict()
            final_mode = final_dist_obj.mode()

        summaries_by_method[m] = (final_dist, num_pairs, final_mode)

        plot_paths: dict[str, str] = {}
        if generate_plots:
            plot_paths = _write_plots_data(
                method=m,
                num_pairs=num_pairs,
                preview_dist=preview_dist,
                preview_mode=preview_mode,
                final_dist=final_dist,
                final_mode=final_mode,
                output_dir=method_dir,
                stem=stem,
                up_distance=up_distance,
                down_distance=down_distance,
                binsize=binsize,
                plot_format=plot_ext,
            )

        paired_peaks = num_pairs * 2
        orphan_peaks = num_orphans
        total_peaks = paired_peaks + orphan_peaks
        paired_fraction = (paired_peaks / total_peaks) if total_peaks > 0 else 0.0
        stats_path = method_dir / "statistics.txt"

        stat: dict[str, Any] = {
            "fname": in_path.name,
            "path": str(method_dir),
            "output_dir": str(method_dir),
            "stats_path": str(stats_path),
            "method": m,
            "summary_file": str(summary_path),
            "detail_file": str(detail_path),
            "orphan_file": str(orphan_path),
            "final_mode": final_mode,
            "preview_mode": preview_mode,
            "perc95": perc95,
            "paired": paired_peaks,
            "orphans": orphan_peaks,
            "num_pairs": num_pairs,
            "paired_peaks": paired_peaks,
            "orphan_peaks": orphan_peaks,
            "total_peaks": total_peaks,
            "paired_fraction": paired_fraction,
            "up_distance": up_distance,
            "down_distance": down_distance,
            "binsize": binsize,
            "threshold": threshold,
            **plot_paths,
        }
        stats_list.append(stat)

    if method_norm == "all" and generate_plots and stats_list:
        combined_target = Path(stats_list[0]["combined_plot"])
        _write_all_methods_combined_plot_data(
            summaries_by_method,
            combined_target,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            plot_format=plot_ext,
        )

    write_cwpair_statistics(stats_list)
    return stats_list


def process_cwpair_file(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    method: str = "mode",
    up_distance: int = 50,
    down_distance: int = 100,
    binsize: int = 1,
    threshold: float = 0.0,
    fmt: str = "gff",
    plot_format: str = "pdf",
    sort_chrom: str = "asc",
    sort_score: str = "none",
    gzip_output: bool = False,
    generate_plots: bool = True,
    low_memory: bool = True,
) -> list[dict]:
    """Run CWPair on a peak file and write legacy-compatible outputs.

    Writes ``S_`` (summary), ``D_`` (detailed pairs), ``O_`` (orphans),
    ``statistics.txt``, and (when ``generate_plots=True``) ``P_``, ``F_``,
    and ``C_`` histogram plots. Supports ``method`` in
    ``{"mode", "closest", "largest", "all"}``.

    When ``low_memory=True`` (the default), uses a compact columnar NumPy +
    Numba streaming backend (24 bytes/peak) that avoids boxing ``CalledPeak``
    and ``PeakPair`` objects in RAM while maintaining exact output parity with
    :func:`pair_peaks`.
    """
    method_norm = method.lower()
    if method_norm not in VALID_CLI_METHODS:
        raise ValueError(
            f"Unsupported method {method!r}; expected one of {VALID_CLI_METHODS}"
        )

    if binsize < 1:
        raise ValueError(f"binsize must be >= 1, got {binsize}")
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    if -up_distance > down_distance:
        raise ValueError(
            f"Invalid distance window: -up_distance ({-up_distance}) > down_distance ({down_distance})"
        )

    sort_chrom_norm = sort_chrom.lower()
    sort_score_norm = sort_score.lower()
    if sort_chrom_norm not in VALID_SORT_ORDERS:
        raise ValueError(f"Invalid sort_chrom {sort_chrom!r}; expected one of {VALID_SORT_ORDERS}")
    if sort_score_norm not in VALID_SORT_ORDERS:
        raise ValueError(f"Invalid sort_score {sort_score!r}; expected one of {VALID_SORT_ORDERS}")

    fmt_norm = fmt.lower()
    if fmt_norm not in VALID_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; expected one of {VALID_FORMATS}")

    plot_ext = plot_format.lower().lstrip(".")
    if generate_plots and plot_ext not in VALID_PLOT_FORMATS:
        raise ValueError(
            f"Unsupported plot_format {plot_format!r}; expected one of {VALID_PLOT_FORMATS}"
        )

    in_path = Path(input_path)
    methods = list(VALID_PAIR_METHODS) if method_norm == "all" else [method_norm]

    if low_memory:
        return _process_cwpair_file_low_memory(
            in_path,
            output_dir,
            method_norm=method_norm,
            methods=methods,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            threshold=threshold,
            fmt_norm=fmt_norm,
            plot_ext=plot_ext,
            sort_chrom_norm=sort_chrom_norm,
            sort_score_norm=sort_score_norm,
            gzip_output=gzip_output,
            generate_plots=generate_plots,
        )

    peaks = parse_peak_file(in_path)
    stem = _clean_stem(in_path)
    attrs = f"{_filter_tag(threshold)}u{up_distance}d{down_distance}b{binsize}"

    summary_ext = "gff" if fmt_norm in ("gff", "gff3") else "txt"
    gz_suffix = ".gz" if gzip_output else ""

    stats_list: list[dict] = []
    results_by_method: dict[str, CWPairResult] = {}

    for m in methods:
        if output_dir is None:
            method_dir = in_path.parent / f"cwpair_output_{m}_{attrs}"
        elif method_norm == "all":
            method_dir = Path(output_dir) / f"cwpair_output_{m}_{attrs}"
        else:
            method_dir = Path(output_dir)

        method_dir.mkdir(parents=True, exist_ok=True)

        result = pair_peaks(
            peaks,
            method=m,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            threshold=threshold,
            sort_chrom=sort_chrom_norm,
            sort_score=sort_score_norm,
        )
        results_by_method[m] = result

        summary_path = method_dir / f"S_{stem}.{summary_ext}{gz_suffix}"
        detail_path = method_dir / f"D_{stem}.txt{gz_suffix}"
        orphan_path = method_dir / f"O_{stem}.txt{gz_suffix}"

        _write_summary(result.pairs, summary_path, fmt_norm, gzip_output)
        _write_details(result.pairs, detail_path, gzip_output)
        _write_orphans(result.orphans, orphan_path, gzip_output)

        plot_paths: dict[str, str] = {}
        if generate_plots:
            plot_paths = _write_plots(
                result,
                method_dir,
                stem,
                up_distance=up_distance,
                down_distance=down_distance,
                binsize=binsize,
                plot_format=plot_ext,
            )

        paired_peaks = len(result.pairs) * 2
        orphan_peaks = len(result.orphans)
        total_peaks = paired_peaks + orphan_peaks
        paired_fraction = (paired_peaks / total_peaks) if total_peaks > 0 else 0.0
        stats_path = method_dir / "statistics.txt"

        stat: dict[str, Any] = {
            "fname": in_path.name,
            "path": str(method_dir),
            "output_dir": str(method_dir),
            "stats_path": str(stats_path),
            "method": m,
            "summary_file": str(summary_path),
            "detail_file": str(detail_path),
            "orphan_file": str(orphan_path),
            "final_mode": result.final_mode,
            "preview_mode": result.preview_mode,
            "perc95": result.perc95,
            "paired": paired_peaks,
            "orphans": orphan_peaks,
            "num_pairs": len(result.pairs),
            "paired_peaks": paired_peaks,
            "orphan_peaks": orphan_peaks,
            "total_peaks": total_peaks,
            "paired_fraction": paired_fraction,
            "up_distance": up_distance,
            "down_distance": down_distance,
            "binsize": binsize,
            "threshold": threshold,
            **plot_paths,
        }
        stats_list.append(stat)

    if method_norm == "all" and generate_plots and stats_list:
        combined_target = Path(stats_list[0]["combined_plot"])
        _write_all_methods_combined_plot(
            results_by_method,
            combined_target,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            plot_format=plot_ext,
        )

    write_cwpair_statistics(stats_list)
    return stats_list

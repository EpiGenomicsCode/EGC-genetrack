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

import csv
import gzip
import os
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import IO, Any, Sequence

from genetrack.models import CalledPeak, CWPairResult, PeakPair

VALID_PAIR_METHODS = ("mode", "closest", "largest")
VALID_CLI_METHODS = ("mode", "closest", "largest", "all")
VALID_SORT_ORDERS = ("asc", "desc", "none")
VALID_FORMATS = ("gff", "gff3", "txt")
VALID_PLOT_FORMATS = ("pdf", "png", "svg")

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
            result.preview_dist,
            result.preview_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=f"Preview C-W Distance Distribution ({result.method}, mode={result.preview_mode})",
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
            result.final_dist,
            result.final_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=(
                f"Final C-W Distance Distribution ({result.method}, "
                f"pairs={len(result.pairs)}, mode={result.final_mode})"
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
            result.preview_dist,
            result.preview_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=f"Preview Distribution (mode={result.preview_mode})",
            color="#4c78a8",
        )
        ax_top.set_xlabel("")
        _render_histogram_ax(
            ax_bot,
            result.final_dist,
            result.final_mode,
            up_distance=up_distance,
            down_distance=down_distance,
            binsize=binsize,
            title=f"Final Paired Distribution ({result.method}, mode={result.final_mode})",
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


def _write_all_methods_combined_plot(
    results_by_method: dict[str, CWPairResult],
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
        for method_name, res in results_by_method.items():
            if res.final_dist:
                has_data = True
                xs = list(res.final_dist.keys())
                ys = list(res.final_dist.values())
                ax.plot(
                    xs,
                    ys,
                    label=f"{method_name} (n={len(res.pairs)}, mode={res.final_mode})",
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
) -> list[dict]:
    """Run CWPair on a peak file and write legacy-compatible outputs.

    Writes ``S_`` (summary), ``D_`` (detailed pairs), ``O_`` (orphans),
    ``statistics.txt``, and (when ``generate_plots=True``) ``P_``, ``F_``,
    and ``C_`` histogram plots. Supports ``method`` in
    ``{"mode", "closest", "largest", "all"}``.
    """
    method_norm = method.lower()
    if method_norm not in VALID_CLI_METHODS:
        raise ValueError(
            f"Unsupported method {method!r}; expected one of {VALID_CLI_METHODS}"
        )

    fmt_norm = fmt.lower()
    if fmt_norm not in VALID_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; expected one of {VALID_FORMATS}")

    plot_ext = plot_format.lower().lstrip(".")
    if generate_plots and plot_ext not in VALID_PLOT_FORMATS:
        raise ValueError(
            f"Unsupported plot_format {plot_format!r}; expected one of {VALID_PLOT_FORMATS}"
        )

    in_path = Path(input_path)
    peaks = parse_peak_file(in_path)
    stem = _clean_stem(in_path)
    attrs = f"{_filter_tag(threshold)}u{up_distance}d{down_distance}b{binsize}"
    methods = list(VALID_PAIR_METHODS) if method_norm == "all" else [method_norm]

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
            sort_chrom=sort_chrom,
            sort_score=sort_score,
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

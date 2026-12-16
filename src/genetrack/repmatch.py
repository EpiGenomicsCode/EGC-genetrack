"""Modernized multi-replicate peak matching engine (RepMatch).

Matches ChIP-exo / ChIP-seq peaks across 2 or more biological replicates,
performs median-ratio read count normalization, and writes standardized
summary, detail, orphan, key, and optional diagnostic plot outputs.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gzip
import logging
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
from typing import BinaryIO, TextIO

import numpy as np
from numpy.typing import NDArray

from .models import MatchedGroup, RepMatchResult, ReplicatePeak
from .resources import (
    count_peak_records_fast,
    estimate_repmatch_resources,
    format_resource_report,
)

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

logger = logging.getLogger(__name__)

__all__ = [
    "match_replicates",
    "process_repmatch_files",
    "parse_replicate_file",
    "discover_replicate_files",
]

_VALID_METHODS = {"closest", "largest"}
_VALID_FORMATS = {"gff", "gff3", "txt"}
_PEAK_EXTENSIONS = (".gff", ".gff3", ".txt", ".bed")
_EXCLUDED_FILENAMES = {
    "key.txt",
    "detail.txt",
    "orphan.txt",
    "statistics.txt",
}
_EXCLUDED_PREFIXES = ("summary.", "histogram.", "combined.")
_CW_DISTANCE_RE = re.compile(r"(?:^|;)\s*cw_distance\s*=\s*([+-]?\d+(?:\.\d+)?)", re.IGNORECASE)
_NATURAL_CHUNK_RE = re.compile(r"(\d+)")
_STRAND_ENCODE: dict[str, int] = {".": 0, "+": 1, "-": 2}
_STRAND_DECODE: tuple[str, str, str] = (".", "+", "-")
_SPOOL_RECORD_STRUCT = struct.Struct("<ibiqd")
_SPOOL_RECORD_DTYPE = np.dtype(
    [
        ("rep_idx", "<i4"),
        ("strand", "<i1"),
        ("dist", "<i4"),
        ("mid", "<i8"),
        ("val", "<f8"),
    ],
    align=False,
)
_SPOOL_BUF_FLUSH_BYTES = 65_536
_SPOOL_MAX_OPEN_FILES = 64


def _natural_chrom_key(chrom: str) -> tuple[int, int | tuple[tuple[int, int | str], ...], str]:
    """Natural chromosome sort key: chr1 < chr2 < chr10 < chrX < chrY < chrM < other."""
    raw = chrom[3:] if chrom.lower().startswith("chr") else chrom
    if raw.isdigit():
        return (0, int(raw), chrom)
    upper = raw.upper()
    if upper == "X":
        return (1, 0, chrom)
    if upper == "Y":
        return (1, 1, chrom)
    if upper in {"M", "MT"}:
        return (1, 2, chrom)
    parts: list[tuple[int, int | str]] = []
    for chunk in _NATURAL_CHUNK_RE.split(raw):
        if not chunk:
            continue
        if chunk.isdigit():
            parts.append((0, int(chunk)))
        else:
            parts.append((1, chunk.lower()))
    return (2, tuple(parts), chrom)


def _strand_sort_key(strand: str) -> int:
    if strand == "+":
        return 0
    if strand == "-":
        return 1
    return 2


def _median_int(values: Sequence[int]) -> int:
    n = len(values)
    if n == 0:
        return 0
    s = sorted(values)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) // 2


def _median_float(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    s = sorted(values)
    if n % 2 == 1:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _is_gzip_file(path: Path) -> bool:
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _open_text(path: Path) -> TextIO:
    if _is_gzip_file(path):
        return gzip.open(path, mode="rt", encoding="utf-8", errors="replace")
    return path.open(mode="r", encoding="utf-8", errors="replace")


def _parse_int_tolerant(token: str) -> int:
    """Parse an integer token, tolerating legacy float-formatted ints like '35.0'."""
    token = token.strip()
    try:
        return int(token)
    except ValueError:
        return int(round(float(token)))


def _parse_cw_distance(attr_field: str) -> int:
    """Extract integer cw_distance from GFF attributes, defaulting to 0 if absent."""
    if attr_field.startswith("cw_distance=") and ";" not in attr_field:
        raw = attr_field[12:].strip()
        try:
            return int(raw)
        except ValueError:
            pass
    if "cw_distance" not in attr_field.lower():
        return 0
    match = _CW_DISTANCE_RE.search(attr_field)
    if not match:
        return 0
    return _parse_int_tolerant(match.group(1))


def parse_replicate_file(path: str | Path, replicate_id: int) -> list[ReplicatePeak]:
    """Parse a replicate peak file into a list of ``ReplicatePeak`` objects.

    Supports:
    - ``cwpair`` GFF3 (9-column, tolerating int or legacy float ``cw_distance``)
    - Direct ``genetrack`` GFF3 (9-column, computes ``(start + end) // 2``,
      defaults missing ``cw_distance`` to ``0``, preserves strand)
    - ``cwpair`` TXT (5-column ``chrom, start, end, value, distance``)
    - ``genetrack`` TXT (5-column ``chrom, strand, start, end, value``)
    - 6-column BED (0-based half-open intervals)
    - Plain text or ``.gz`` compressed variants of all formats above.
    """
    file_path = Path(path)
    peaks: list[ReplicatePeak] = []

    with _open_text(file_path) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            lower = line.lower()
            if lower.startswith(("track ", "browser ")):
                continue

            cols = line.split("\t") if "\t" in line else line.split()
            ncols = len(cols)
            if ncols < 4:
                continue

            # 9+ column GFF / GFF3 (cwpair GFF or direct genetrack GFF)
            if ncols >= 9:
                try:
                    start = _parse_int_tolerant(cols[3])
                    end = _parse_int_tolerant(cols[4])
                except ValueError:
                    # Header line
                    continue
                score_tok = cols[5].strip()
                try:
                    value = 0.0 if score_tok in {".", ""} else float(score_tok)
                except ValueError:
                    continue
                strand_tok = cols[6].strip()
                strand = strand_tok if strand_tok in {"+", "-", "."} else "."
                midpoint = (start + end) // 2
                distance = _parse_cw_distance(cols[8])
                peaks.append(
                    ReplicatePeak(
                        chrom=cols[0].strip(),
                        midpoint=midpoint,
                        value=value,
                        distance=distance,
                        replicate_id=replicate_id,
                        strand=strand,
                    )
                )
                continue

            # 6..8 column BED (0-based half-open: chrom, start0, end0, name, score, strand, ...)
            if ncols >= 6:
                try:
                    start0 = _parse_int_tolerant(cols[1])
                    end0 = _parse_int_tolerant(cols[2])
                except ValueError:
                    continue
                score_tok = cols[4].strip()
                try:
                    value = 0.0 if score_tok in {".", ""} else float(score_tok)
                except ValueError:
                    continue
                strand_tok = cols[5].strip()
                strand = strand_tok if strand_tok in {"+", "-", "."} else "."
                # Convert 0-based half-open [start0, end0) to 1-based closed [start0 + 1, end0]
                if end0 <= start0:
                    midpoint = start0 + 1
                else:
                    midpoint = (start0 + 1 + end0) // 2
                distance = _parse_cw_distance(cols[3])
                peaks.append(
                    ReplicatePeak(
                        chrom=cols[0].strip(),
                        midpoint=midpoint,
                        value=value,
                        distance=distance,
                        replicate_id=replicate_id,
                        strand=strand,
                    )
                )
                continue

            # 5-column TXT: either cwpair (chrom, start, end, value, distance)
            # or genetrack (chrom, strand, start, end, value)
            if ncols == 5:
                if cols[1].strip() in {"+", "-", "."}:
                    try:
                        start = _parse_int_tolerant(cols[2])
                        end = _parse_int_tolerant(cols[3])
                        value = float(cols[4])
                    except ValueError:
                        continue
                    peaks.append(
                        ReplicatePeak(
                            chrom=cols[0].strip(),
                            midpoint=(start + end) // 2,
                            value=value,
                            distance=0,
                            replicate_id=replicate_id,
                            strand=cols[1].strip(),
                        )
                    )
                else:
                    try:
                        start = _parse_int_tolerant(cols[1])
                        end = _parse_int_tolerant(cols[2])
                        value = float(cols[3])
                        distance = _parse_int_tolerant(cols[4])
                    except ValueError:
                        continue
                    peaks.append(
                        ReplicatePeak(
                            chrom=cols[0].strip(),
                            midpoint=(start + end) // 2,
                            value=value,
                            distance=distance,
                            replicate_id=replicate_id,
                            strand=".",
                        )
                    )
                continue

            # 4-column TXT fallback: chrom, start, end, value
            try:
                start = _parse_int_tolerant(cols[1])
                end = _parse_int_tolerant(cols[2])
                value = float(cols[3])
            except ValueError:
                continue
            peaks.append(
                ReplicatePeak(
                    chrom=cols[0].strip(),
                    midpoint=(start + end) // 2,
                    value=value,
                    distance=0,
                    replicate_id=replicate_id,
                    strand=".",
                )
            )

    return peaks


class _ReplicatePartitionStore:
    """Midpoint-sorted replicate peaks with Union-Find next-alive index tracking.

    Guarantees O(1) amortized skipping of consumed peaks, exact single-peak
    consumption even with duplicate midpoints, and zero risk of re-seeding or
    double-matching.
    """

    __slots__ = ("peaks", "mids", "alive", "parent")

    def __init__(self, peaks: list[ReplicatePeak]) -> None:
        peaks.sort(key=lambda p: (p.midpoint, -p.value, p.distance))
        self.peaks = peaks
        self.mids = [p.midpoint for p in peaks]
        n = len(peaks)
        self.alive = [True] * n
        self.parent = list(range(n + 1))

    def find_next(self, idx: int) -> int:
        parent = self.parent
        root = idx
        while parent[root] != root:
            root = parent[root]
        while parent[idx] != root:
            nxt = parent[idx]
            parent[idx] = root
            idx = nxt
        return root

    def consume(self, idx: int) -> None:
        if self.alive[idx]:
            self.alive[idx] = False
            self.parent[idx] = self.find_next(idx + 1)

    def find_best(self, lo: int, hi: int, ref_mid: int, method: str) -> int | None:
        n = len(self.peaks)
        if n == 0:
            return None
        idx = self.find_next(bisect_left(self.mids, lo))
        best_idx: int | None = None
        best_key: tuple[float, float, int, int] | None = None
        mids = self.mids
        peaks = self.peaks

        while idx < n and mids[idx] <= hi:
            p = peaks[idx]
            dist = abs(p.midpoint - ref_mid)
            if method == "closest":
                key = (float(dist), -p.value, p.midpoint, idx)
            else:
                key = (-p.value, float(dist), p.midpoint, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
            idx = self.find_next(idx + 1)

        return best_idx

    def alive_indices(self) -> list[int]:
        n = len(self.peaks)
        out: list[int] = []
        idx = self.find_next(0)
        while idx < n:
            out.append(idx)
            idx = self.find_next(idx + 1)
        return out


def _distance_schedule(distance: int, distance_step: int) -> list[int]:
    if distance_step <= 0:
        return [distance]
    steps = list(range(0, distance + 1, distance_step))
    if not steps or steps[-1] != distance:
        steps.append(distance)
    return steps


def match_replicates(
    replicates: Mapping[int, Sequence[ReplicatePeak]],
    *,
    method: str = "closest",
    distance: int = 50,
    distance_step: int = 0,
    num_required: int = 2,
    low_limit: int = -1000,
    up_limit: int = 1000,
    strand_aware: bool = False,
    replicate_files: Mapping[int, str] | None = None,
) -> RepMatchResult:
    """Match peaks across 2 or more replicates and normalize matched values.

    Parameters
    ----------
    replicates:
        Mapping of ``replicate_id -> Sequence[ReplicatePeak]``.
    method:
        Matching criterion: ``"closest"`` (minimize distance to group midpoint)
        or ``"largest"`` (maximize peak value within the distance window).
    distance:
        Maximum matching distance (bp) from the group's midpoint span.
    distance_step:
        If ``> 0``, match progressively at ``0, distance_step, ..., distance``
        (always inclusive of ``distance``). If ``<= 0``, run once at ``distance``.
    num_required:
        Minimum number of replicates required to form a matched group (``>= 2``).
    low_limit, up_limit:
        Inclusive filter bounds on ``ReplicatePeak.distance`` (C-W distance).
    strand_aware:
        If ``True``, partition strictly by ``(chrom, strand)``; otherwise by
        ``chrom`` only.
    replicate_files:
        Optional mapping of ``replicate_id -> filename`` stored in the result.
    """
    if method not in _VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {sorted(_VALID_METHODS)}")
    if distance < 0:
        raise ValueError(f"distance must be >= 0, got {distance}")
    if distance_step < 0:
        raise ValueError(f"distance_step must be >= 0, got {distance_step}")
    if num_required < 2:
        raise ValueError(f"num_required must be >= 2, got {num_required}")
    if low_limit > up_limit:
        raise ValueError(f"low_limit ({low_limit}) must be <= up_limit ({up_limit})")

    rep_ids = sorted(replicates.keys())
    rep_file_map: dict[int, str] = (
        {r: str(replicate_files[r]) for r in rep_ids if r in replicate_files}
        if replicate_files is not None
        else {r: f"replicate_{r}" for r in rep_ids}
    )
    for r in rep_ids:
        rep_file_map.setdefault(r, f"replicate_{r}")

    # Partition peaks strictly by (chrom, strand) or (chrom,) so chromosomes
    # (and optionally strands) can never cross-contaminate.
    partitions: dict[tuple[str, str], dict[int, list[ReplicatePeak]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rep_id in rep_ids:
        for peak in replicates[rep_id]:
            if peak.distance < low_limit or peak.distance > up_limit:
                continue
            part_key = (peak.chrom, peak.strand if strand_aware else ".")
            partitions[part_key][rep_id].append(peak)

    steps = _distance_schedule(distance, distance_step)
    all_groups: list[MatchedGroup] = []
    all_orphans: list[ReplicatePeak] = []

    sorted_part_keys = sorted(
        partitions.keys(),
        key=lambda k: (_natural_chrom_key(k[0]), _strand_sort_key(k[1])),
    )

    for part_key in sorted_part_keys:
        chrom = part_key[0]
        rep_peak_map = partitions[part_key]
        part_rep_ids = sorted(rep_peak_map.keys())
        stores: dict[int, _ReplicatePartitionStore] = {
            r: _ReplicatePartitionStore(rep_peak_map[r]) for r in part_rep_ids
        }
        part_groups: list[MatchedGroup] = []

        if len(part_rep_ids) >= num_required:
            for d in steps:
                # 1. Enlarge existing groups on this partition across missing replicates.
                for group in part_groups:
                    missing = [r for r in part_rep_ids if r not in group.peaks]
                    while missing:
                        added_any = False
                        still_missing: list[int] = []
                        mids_vals = [p.midpoint for p in group.peaks.values()]
                        min_mid = min(mids_vals)
                        max_mid = max(mids_vals)
                        for r in missing:
                            ref_mid = group.midpoint
                            best_idx = stores[r].find_best(min_mid - d, max_mid + d, ref_mid, method)
                            if best_idx is not None:
                                pk = stores[r].peaks[best_idx]
                                group.peaks[r] = pk
                                stores[r].consume(best_idx)
                                if pk.midpoint < min_mid:
                                    min_mid = pk.midpoint
                                if pk.midpoint > max_mid:
                                    max_mid = pk.midpoint
                                added_any = True
                            else:
                                still_missing.append(r)
                        if not added_any:
                            break
                        missing = still_missing

                # 2. Seed new groups from each main replicate in sorted rep_id order.
                n_part_reps = len(part_rep_ids)
                for main_pos, main_rep in enumerate(part_rep_ids):
                    if n_part_reps - main_pos < num_required:
                        break
                    main_store = stores[main_rep]
                    alive_idxs = main_store.alive_indices()
                    if not alive_idxs:
                        continue
                    alive_idxs.sort(
                        key=lambda i: (
                            -main_store.peaks[i].value,
                            main_store.peaks[i].midpoint,
                            i,
                        )
                    )
                    other_reps_template = part_rep_ids[main_pos + 1 :]

                    for seed_idx in alive_idxs:
                        if not main_store.alive[seed_idx]:
                            continue
                        seed_peak = main_store.peaks[seed_idx]
                        chosen: dict[int, tuple[int, ReplicatePeak]] = {
                            main_rep: (seed_idx, seed_peak)
                        }
                        min_mid = seed_peak.midpoint
                        max_mid = seed_peak.midpoint
                        remaining = list(other_reps_template)

                        while remaining:
                            added_any = False
                            next_remaining: list[int] = []
                            for other_rep in remaining:
                                ref_mid = _median_int(
                                    [pk.midpoint for _, pk in chosen.values()]
                                )
                                best_idx = stores[other_rep].find_best(
                                    min_mid - d, max_mid + d, ref_mid, method
                                )
                                if best_idx is not None:
                                    pk = stores[other_rep].peaks[best_idx]
                                    chosen[other_rep] = (best_idx, pk)
                                    if pk.midpoint < min_mid:
                                        min_mid = pk.midpoint
                                    if pk.midpoint > max_mid:
                                        max_mid = pk.midpoint
                                    added_any = True
                                else:
                                    next_remaining.append(other_rep)
                            if not added_any:
                                break
                            remaining = next_remaining

                        if len(chosen) >= num_required:
                            for r, (idx, _) in chosen.items():
                                stores[r].consume(idx)
                            part_groups.append(
                                MatchedGroup(
                                    chrom=chrom,
                                    peaks={r: pk for r, (_, pk) in chosen.items()},
                                )
                            )

        all_groups.extend(part_groups)
        for r in part_rep_ids:
            store = stores[r]
            for idx in store.alive_indices():
                all_orphans.append(store.peaks[idx])

    # Sort groups and orphans deterministically in natural chromosome order.
    all_groups.sort(
        key=lambda g: (
            _natural_chrom_key(g.chrom),
            g.midpoint,
            -g.num_replicates,
            -g.value_sum,
        )
    )
    all_orphans.sort(
        key=lambda p: (
            _natural_chrom_key(p.chrom),
            p.midpoint,
            p.replicate_id,
            -p.value,
        )
    )

    # Compute per-replicate medians over matched peaks and median-ratio normalization.
    rep_matched_values: dict[int, list[float]] = {r: [] for r in rep_ids}
    for group in all_groups:
        for r, pk in group.peaks.items():
            rep_matched_values.setdefault(r, []).append(pk.value)

    replicate_medians: dict[int, float] = {
        r: _median_float(rep_matched_values.get(r, [])) for r in rep_ids
    }
    positive_medians = [m for m in replicate_medians.values() if m > 0.0]
    global_median = _median_float(positive_medians)

    warned_zero_rep: set[int] = set()
    warned_zero_global = False
    for group in all_groups:
        norm_map: dict[int, float] = {}
        for r, pk in group.peaks.items():
            rep_med = replicate_medians.get(r, 0.0)
            if rep_med > 0.0 and global_median > 0.0:
                norm_map[r] = pk.value * (global_median / rep_med)
            elif global_median == 0.0:
                if not warned_zero_global:
                    logger.warning(
                        "Global replicate median is 0.0; setting normalized values to 0.0."
                    )
                    warned_zero_global = True
                norm_map[r] = 0.0
            else:
                if r not in warned_zero_rep:
                    logger.warning(
                        "Replicate %d has median 0.0; using raw value without median scaling.",
                        r,
                    )
                    warned_zero_rep.add(r)
                norm_map[r] = float(pk.value)
        group.normalized_values = norm_map

    global_median_distance = _median_float([float(g.median_distance) for g in all_groups])

    # Replicate count histogram: 1 = orphans, 2..R = matched groups of size k.
    max_rep_bin = max(len(rep_ids), max((g.num_replicates for g in all_groups), default=1))
    replicate_count_hist: dict[int, int] = {k: 0 for k in range(1, max(2, max_rep_bin + 1))}
    replicate_count_hist[1] = len(all_orphans)
    for group in all_groups:
        k = group.num_replicates
        replicate_count_hist[k] = replicate_count_hist.get(k, 0) + 1

    return RepMatchResult(
        method=method,
        groups=all_groups,
        orphans=all_orphans,
        replicate_medians=replicate_medians,
        replicate_files=rep_file_map,
        global_median=global_median,
        global_median_distance=global_median_distance,
        replicate_count_hist=replicate_count_hist,
    )


def _is_candidate_peak_file(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name
    if name.startswith("."):
        return False
    lower = name.lower()
    if lower in _EXCLUDED_FILENAMES:
        return False
    if lower.startswith(_EXCLUDED_PREFIXES):
        return False
    if "output" in lower:
        return False
    base = lower[:-3] if lower.endswith(".gz") else lower
    return any(base.endswith(ext) for ext in _PEAK_EXTENSIONS)


def discover_replicate_files(input_paths: Sequence[str | Path] | str | Path) -> list[Path]:
    """Resolve explicit file paths or directories into a list of replicate files.

    When a directory is supplied, uses ``S_*`` files if at least 2 exist;
    otherwise uses all peak files (``.gff``, ``.gff3``, ``.txt``, ``.bed``,
    including ``.gz``) while excluding output and summary artifacts.
    """
    if isinstance(input_paths, (str, Path)):
        raw_paths = [Path(input_paths)]
    else:
        raw_paths = [Path(p) for p in input_paths]

    resolved: list[Path] = []
    for p in raw_paths:
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_dir():
            candidates = sorted(
                (child for child in p.iterdir() if _is_candidate_peak_file(child)),
                key=lambda f: f.name,
            )
            s_prefixed = [f for f in candidates if f.name.startswith("S_")]
            if len(s_prefixed) >= 2:
                resolved.extend(s_prefixed)
            else:
                resolved.extend(candidates)
        else:
            resolved.append(p)

    if len(resolved) < 2:
        raise ValueError(
            f"At least 2 replicate files are required for repmatch; found {len(resolved)}."
        )
    return resolved


def _group_strand(group: MatchedGroup) -> str:
    strands = {p.strand for p in group.peaks.values()}
    if len(strands) == 1:
        only = next(iter(strands))
        if only in {"+", "-"}:
            return only
    return "."


def _write_key_file(result: RepMatchResult, output_path: Path) -> None:
    rep_ids = sorted(result.replicate_files.keys())
    matched_counts: dict[int, int] = {r: 0 for r in rep_ids}
    orphan_counts: dict[int, int] = {r: 0 for r in rep_ids}
    for group in result.groups:
        for r in group.peaks:
            matched_counts[r] = matched_counts.get(r, 0) + 1
    for orphan in result.orphans:
        orphan_counts[orphan.replicate_id] = orphan_counts.get(orphan.replicate_id, 0) + 1

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(
            "replicate_id\tfilename\tmedian_value\tmatched_peaks\torphan_peaks\tscale_factor\n"
        )
        for r in rep_ids:
            med = result.replicate_medians.get(r, 0.0)
            if med > 0.0 and result.global_median > 0.0:
                scale = result.global_median / med
            elif result.global_median == 0.0:
                scale = 0.0
            else:
                scale = 1.0
            fh.write(
                f"{r}\t{result.replicate_files[r]}\t{med:.4f}\t"
                f"{matched_counts.get(r, 0)}\t{orphan_counts.get(r, 0)}\t{scale:.6f}\n"
            )
        fh.write(f"# global_median\t{result.global_median:.4f}\n")
        fh.write(f"# global_median_distance\t{result.global_median_distance:.4f}\n")
        fh.write(f"# total_groups\t{len(result.groups)}\n")
        fh.write(f"# total_orphans\t{len(result.orphans)}\n")


def _write_summary_file(result: RepMatchResult, output_path: Path, fmt: str) -> None:
    fmt_lower = fmt.lower()
    with output_path.open("w", encoding="utf-8") as fh:
        if fmt_lower in {"gff", "gff3"}:
            for group in result.groups:
                start = int(group.midpoint)
                end = start + 1
                strand = _group_strand(group)
                attrs = (
                    f"cw_distance={int(group.median_distance)};"
                    f"replicates={group.num_replicates};"
                    f"value_sum={group.value_sum:.4f};"
                    f"peakpeak_distance={int(group.peakpeak_distance)}"
                )
                fh.write(
                    f"{group.chrom}\trepmatch\t.\t{start}\t{end}\t"
                    f"{group.normalized_value:.4f}\t{strand}\t.\t{attrs}\n"
                )
        else:
            fh.write(
                "chrom\tmidpoint\tstart\tend\tnormalized_value\tvalue_sum\t"
                "median_distance\tnum_replicates\tpeakpeak_distance\tstrand\n"
            )
            for group in result.groups:
                start = int(group.midpoint)
                end = start + 1
                strand = _group_strand(group)
                fh.write(
                    f"{group.chrom}\t{start}\t{start}\t{end}\t"
                    f"{group.normalized_value:.4f}\t{group.value_sum:.4f}\t"
                    f"{int(group.median_distance)}\t{group.num_replicates}\t"
                    f"{int(group.peakpeak_distance)}\t{strand}\n"
                )


def _write_detail_file(result: RepMatchResult, output_path: Path) -> None:
    """Write rectangular detail.txt with fixed columns across sorted 1..R replicates."""
    rep_ids = sorted(result.replicate_files.keys())
    header_cols = [
        "chrom",
        "midpoint",
        "normalized_value",
        "value_sum",
        "median_distance",
        "num_replicates",
        "peakpeak_distance",
    ]
    for r in rep_ids:
        header_cols.extend(
            [
                f"rep{r}_chrom",
                f"rep{r}_midpoint",
                f"rep{r}_distance",
                f"rep{r}_value",
                f"rep{r}_norm_value",
                f"rep{r}_id",
            ]
        )

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(header_cols) + "\n")
        for group in result.groups:
            row = [
                group.chrom,
                str(int(group.midpoint)),
                f"{group.normalized_value:.4f}",
                f"{group.value_sum:.4f}",
                str(int(group.median_distance)),
                str(group.num_replicates),
                str(int(group.peakpeak_distance)),
            ]
            for r in rep_ids:
                pk = group.peaks.get(r)
                if pk is None:
                    row.extend([".", ".", ".", ".", ".", str(r)])
                else:
                    norm_v = group.normalized_values.get(r, 0.0)
                    row.extend(
                        [
                            pk.chrom,
                            str(int(pk.midpoint)),
                            str(int(pk.distance)),
                            f"{pk.value:.4f}",
                            f"{norm_v:.4f}",
                            str(r),
                        ]
                    )
            fh.write("\t".join(row) + "\n")


def _write_orphan_file(result: RepMatchResult, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("chrom\tmidpoint\tdistance\tvalue\tstrand\treplicate_id\n")
        for pk in result.orphans:
            fh.write(
                f"{pk.chrom}\t{int(pk.midpoint)}\t{int(pk.distance)}\t"
                f"{pk.value:.4f}\t{pk.strand}\t{pk.replicate_id}\n"
            )


def _generate_repmatch_plots(
    result: RepMatchResult,
    out_dir: Path,
    plot_format: str = "pdf",
    peakpeak_distances: NDArray[np.int64] | Sequence[int] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ext = plot_format.lstrip(".").lower() or "pdf"
    rep_counts_x = sorted(result.replicate_count_hist.keys())
    if 1 not in rep_counts_x:
        rep_counts_x = [1, *rep_counts_x]
    rep_counts_y = [result.replicate_count_hist.get(k, 0) for k in rep_counts_x]
    tick_labels = ["1 (Orphans)" if k == 1 else str(k) for k in rep_counts_x]

    # 1. Replicate count histogram
    fig = plt.figure(figsize=(6, 4))
    try:
        ax = fig.add_subplot(1, 1, 1)
        ax.bar(rep_counts_x, rep_counts_y, color="#3b7ddd", edgecolor="#1f4e8c")
        ax.set_xticks(rep_counts_x)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Number of Replicates")
        ax.set_ylabel("Peak / Group Count")
        ax.set_title(f"RepMatch Replicate Overlap ({result.method})")
        fig.tight_layout()
        fig.savefig(out_dir / f"histogram.{ext}", format=ext)
    finally:
        plt.close(fig)

    # 2. Combined diagnostic plot (overlap counts + peak-to-peak distance distribution)
    fig = plt.figure(figsize=(10, 4))
    try:
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.bar(rep_counts_x, rep_counts_y, color="#3b7ddd", edgecolor="#1f4e8c")
        ax1.set_xticks(rep_counts_x)
        ax1.set_xticklabels(tick_labels)
        ax1.set_xlabel("Number of Replicates")
        ax1.set_ylabel("Peak / Group Count")
        ax1.set_title(f"Replicate Overlap ({result.method})")

        ax2 = fig.add_subplot(1, 2, 2)
        if peakpeak_distances is None:
            pp_dists: NDArray[np.int64] = np.asarray(
                [g.peakpeak_distance for g in result.groups], dtype=np.int64
            )
        else:
            pp_dists = np.asarray(peakpeak_distances, dtype=np.int64)
        if pp_dists.size > 0:
            bins = min(30, max(1, int(np.unique(pp_dists).size)))
            ax2.hist(pp_dists, bins=bins, color="#2ca02c", edgecolor="#196119")
            ax2.set_xlabel("Peak-to-Peak Distance (bp)")
            ax2.set_ylabel("Matched Group Count")
            ax2.set_title("Matched Peak-to-Peak Distance")
        else:
            ax2.text(
                0.5,
                0.5,
                "No matched groups",
                ha="center",
                va="center",
                transform=ax2.transAxes,
            )
            ax2.set_title("Matched Peak-to-Peak Distance")
        fig.tight_layout()
        fig.savefig(out_dir / f"combined.{ext}", format=ext)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Compact columnar NumPy + Numba engine for low-memory mammalian-scale runs
# ---------------------------------------------------------------------------

_CompactRepArrays = tuple[
    NDArray[np.int64],   # mids
    NDArray[np.float64], # vals
    NDArray[np.int32],   # dists
    NDArray[np.int8],    # strands
]


@dataclass(slots=True)
class _ChromMatchBlock:
    """Compact sorted groups and orphans for a single chromosome."""

    chrom: str
    grp_mid: NDArray[np.int64]       # shape (G, R), -1 if absent
    grp_val: NDArray[np.float64]     # shape (G, R), NaN if absent
    grp_dist: NDArray[np.int32]      # shape (G, R), 0 if absent
    grp_center: NDArray[np.int64]    # shape (G,)
    grp_nreps: NDArray[np.int32]     # shape (G,)
    grp_vsum: NDArray[np.float64]    # shape (G,)
    grp_med_dist: NDArray[np.int32]  # shape (G,)
    grp_pp_dist: NDArray[np.int64]   # shape (G,)
    grp_strand: NDArray[np.int8]     # shape (G,)
    orp_mid: NDArray[np.int64]       # shape (O,)
    orp_val: NDArray[np.float64]     # shape (O,)
    orp_dist: NDArray[np.int32]      # shape (O,)
    orp_strand: NDArray[np.int8]     # shape (O,)
    orp_rep: NDArray[np.int32]       # shape (O,), 1-based rep_id


def _load_compact_replicates(
    files: Sequence[Path],
    *,
    low_limit: int,
    up_limit: int,
    strand_aware: bool,
) -> dict[tuple[str, str], dict[int, _CompactRepArrays]]:
    """Parse replicate peak files directly into compact per-partition NumPy arrays.

    Stores only 21 bytes per input peak (int64 mid + float64 val + int32 dist +
    int8 strand) instead of boxed ``ReplicatePeak`` Python objects, filtering by
    ``[low_limit, up_limit]`` on load.
    """
    partitions: dict[tuple[str, str], dict[int, _CompactRepArrays]] = defaultdict(dict)
    chrom_intern: dict[str, str] = {}
    strand_encode = _STRAND_ENCODE

    for rep_idx, file_path in enumerate(files):
        file_bufs: dict[tuple[str, str], tuple[array, array, array, array]] = {}
        with _open_text(file_path) as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line[0] == "#":
                    continue
                if line[0] in ("t", "T", "b", "B"):
                    lower = line[:8].lower()
                    if lower.startswith(("track ", "browser ")):
                        continue

                cols = line.split("\t") if "\t" in line else line.split()
                ncols = len(cols)
                if ncols < 4:
                    continue

                if ncols >= 9:
                    try:
                        s_tok = cols[3]
                        e_tok = cols[4]
                        start = int(s_tok)
                        end = int(e_tok)
                    except ValueError:
                        try:
                            start = _parse_int_tolerant(cols[3])
                            end = _parse_int_tolerant(cols[4])
                        except ValueError:
                            continue
                    score_tok = cols[5].strip()
                    if score_tok in {".", ""}:
                        value = 0.0
                    else:
                        try:
                            value = float(score_tok)
                        except ValueError:
                            continue
                    strand_tok = cols[6].strip()
                    strand_str = strand_tok if strand_tok in {"+", "-", "."} else "."
                    midpoint = (start + end) // 2
                    distance = _parse_cw_distance(cols[8])
                elif ncols >= 6:
                    try:
                        start0 = _parse_int_tolerant(cols[1])
                        end0 = _parse_int_tolerant(cols[2])
                    except ValueError:
                        continue
                    score_tok = cols[4].strip()
                    if score_tok in {".", ""}:
                        value = 0.0
                    else:
                        try:
                            value = float(score_tok)
                        except ValueError:
                            continue
                    strand_tok = cols[5].strip()
                    strand_str = strand_tok if strand_tok in {"+", "-", "."} else "."
                    midpoint = (start0 + 1) if end0 <= start0 else ((start0 + 1 + end0) // 2)
                    distance = _parse_cw_distance(cols[3])
                elif ncols == 5:
                    col1 = cols[1].strip()
                    if col1 in {"+", "-", "."}:
                        try:
                            start = _parse_int_tolerant(cols[2])
                            end = _parse_int_tolerant(cols[3])
                            value = float(cols[4])
                        except ValueError:
                            continue
                        midpoint = (start + end) // 2
                        distance = 0
                        strand_str = col1
                    else:
                        try:
                            start = _parse_int_tolerant(cols[1])
                            end = _parse_int_tolerant(cols[2])
                            value = float(cols[3])
                            distance = _parse_int_tolerant(cols[4])
                        except ValueError:
                            continue
                        midpoint = (start + end) // 2
                        strand_str = "."
                else:
                    try:
                        start = _parse_int_tolerant(cols[1])
                        end = _parse_int_tolerant(cols[2])
                        value = float(cols[3])
                    except ValueError:
                        continue
                    midpoint = (start + end) // 2
                    distance = 0
                    strand_str = "."

                if distance < low_limit or distance > up_limit:
                    continue

                raw_chrom = cols[0].strip()
                chrom = chrom_intern.get(raw_chrom)
                if chrom is None:
                    chrom = sys.intern(raw_chrom)
                    chrom_intern[raw_chrom] = chrom

                part_key = (chrom, strand_str if strand_aware else ".")
                bufs = file_bufs.get(part_key)
                if bufs is None:
                    bufs = (array("q"), array("d"), array("i"), array("b"))
                    file_bufs[part_key] = bufs
                bufs[0].append(midpoint)
                bufs[1].append(value)
                bufs[2].append(distance)
                bufs[3].append(strand_encode[strand_str])

        # Convert file buffers to compact contiguous NumPy arrays and release array slack.
        for part_key in list(file_bufs.keys()):
            m_arr, v_arr, d_arr, s_arr = file_bufs.pop(part_key)
            partitions[part_key][rep_idx] = (
                np.array(m_arr, dtype=np.int64, copy=True),
                np.array(v_arr, dtype=np.float64, copy=True),
                np.array(d_arr, dtype=np.int32, copy=True),
                np.array(s_arr, dtype=np.int8, copy=True),
            )

    return partitions


def _pack_partition_arrays(
    rep_map: dict[int, _CompactRepArrays],
    num_reps: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int8],
]:
    """Sort each replicate by ``(mid, -val, dist)`` and pack into CSR arrays."""
    rep_offsets = np.zeros(num_reps + 1, dtype=np.int64)
    total = 0
    for r in range(num_reps):
        tup = rep_map.get(r)
        if tup is not None:
            total += int(tup[0].size)
        rep_offsets[r + 1] = total

    all_mids = np.empty(total, dtype=np.int64)
    all_vals = np.empty(total, dtype=np.float64)
    all_dists = np.empty(total, dtype=np.int32)
    all_strands = np.empty(total, dtype=np.int8)

    for r in range(num_reps):
        tup = rep_map.get(r)
        if tup is None:
            continue
        mids, vals, dists, strands = tup
        n = int(mids.size)
        if n == 0:
            continue
        start = int(rep_offsets[r])
        end = start + n
        if n > 1:
            order = np.lexsort((dists, -vals, mids))
            all_mids[start:end] = mids[order]
            all_vals[start:end] = vals[order]
            all_dists[start:end] = dists[order]
            all_strands[start:end] = strands[order]
        else:
            all_mids[start] = mids[0]
            all_vals[start] = vals[0]
            all_dists[start] = dists[0]
            all_strands[start] = strands[0]

    return rep_offsets, all_mids, all_vals, all_dists, all_strands


if _HAS_NUMBA:

    @njit(cache=True)
    def _nb_find_next(parent: NDArray[np.int64], p_base: int, idx: int) -> int:
        root = idx
        while parent[p_base + root] != root:
            root = parent[p_base + root]
        cur = idx
        while parent[p_base + cur] != root:
            nxt = parent[p_base + cur]
            parent[p_base + cur] = root
            cur = nxt
        return root

    @njit(cache=True)
    def _nb_consume(
        r: int,
        rep_offsets: NDArray[np.int64],
        alive: NDArray[np.uint8],
        parent: NDArray[np.int64],
        idx: int,
    ) -> None:
        base = rep_offsets[r]
        if alive[base + idx] != 0:
            alive[base + idx] = 0
            p_base = base + r
            parent[p_base + idx] = _nb_find_next(parent, p_base, idx + 1)

    @njit(cache=True)
    def _nb_bisect_left(arr: NDArray[np.int64], base: int, n: int, x: int) -> int:
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) >> 1
            if arr[base + mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @njit(cache=True)
    def _nb_median_int(vals: NDArray[np.int64], n: int, scratch: NDArray[np.int64]) -> int:
        if n <= 0:
            return 0
        for i in range(n):
            v = vals[i]
            j = i - 1
            while j >= 0 and scratch[j] > v:
                scratch[j + 1] = scratch[j]
                j -= 1
            scratch[j + 1] = v
        if (n & 1) == 1:
            return scratch[n >> 1]
        return (scratch[(n >> 1) - 1] + scratch[n >> 1]) // 2

    @njit(cache=True)
    def _nb_median_float(vals: NDArray[np.float64], n: int, scratch: NDArray[np.float64]) -> float:
        if n <= 0:
            return 0.0
        for i in range(n):
            v = vals[i]
            j = i - 1
            while j >= 0 and scratch[j] > v:
                scratch[j + 1] = scratch[j]
                j -= 1
            scratch[j + 1] = v
        if (n & 1) == 1:
            return scratch[n >> 1]
        return (scratch[(n >> 1) - 1] + scratch[n >> 1]) * 0.5

    @njit(cache=True)
    def _nb_seed_less(
        a: int,
        b: int,
        base: int,
        all_vals: NDArray[np.float64],
        all_mids: NDArray[np.int64],
    ) -> bool:
        va = all_vals[base + a]
        vb = all_vals[base + b]
        if va != vb:
            return va > vb
        ma = all_mids[base + a]
        mb = all_mids[base + b]
        if ma != mb:
            return ma < mb
        return a < b

    @njit(cache=True)
    def _nb_heapsort_seeds(
        idxs: NDArray[np.int64],
        count: int,
        base: int,
        all_vals: NDArray[np.float64],
        all_mids: NDArray[np.int64],
    ) -> None:
        if count <= 1:
            return
        # Build max-heap under _nb_seed_less so ascending order ends up in idxs[0..count-1].
        start = (count - 2) >> 1
        while start >= 0:
            root = start
            while True:
                child = (root << 1) + 1
                if child >= count:
                    break
                if child + 1 < count and _nb_seed_less(
                    idxs[child], idxs[child + 1], base, all_vals, all_mids
                ):
                    child += 1
                if _nb_seed_less(idxs[root], idxs[child], base, all_vals, all_mids):
                    tmp = idxs[root]
                    idxs[root] = idxs[child]
                    idxs[child] = tmp
                    root = child
                else:
                    break
            start -= 1

        end = count - 1
        while end > 0:
            tmp = idxs[end]
            idxs[end] = idxs[0]
            idxs[0] = tmp
            root = 0
            while True:
                child = (root << 1) + 1
                if child >= end:
                    break
                if child + 1 < end and _nb_seed_less(
                    idxs[child], idxs[child + 1], base, all_vals, all_mids
                ):
                    child += 1
                if _nb_seed_less(idxs[root], idxs[child], base, all_vals, all_mids):
                    tmp2 = idxs[root]
                    idxs[root] = idxs[child]
                    idxs[child] = tmp2
                    root = child
                else:
                    break
            end -= 1

    @njit(cache=True)
    def _nb_find_best(
        r: int,
        rep_offsets: NDArray[np.int64],
        all_mids: NDArray[np.int64],
        all_vals: NDArray[np.float64],
        parent: NDArray[np.int64],
        lo: int,
        hi: int,
        ref_mid: int,
        method_id: int,
    ) -> int:
        base = rep_offsets[r]
        n_r = rep_offsets[r + 1] - base
        if n_r == 0:
            return -1
        p_base = base + r
        start_idx = _nb_bisect_left(all_mids, base, n_r, lo)
        idx = _nb_find_next(parent, p_base, start_idx)
        best_idx = -1
        best_k0 = 0.0
        best_k1 = 0.0
        best_mid = 0

        while idx < n_r:
            pm = all_mids[base + idx]
            if pm > hi:
                break
            pv = all_vals[base + idx]
            dist = pm - ref_mid
            if dist < 0:
                dist = -dist
            if method_id == 0:  # closest: (float(dist), -pv, pm, idx)
                k0 = float(dist)
                k1 = -pv
            else:  # largest: (-pv, float(dist), pm, idx)
                k0 = -pv
                k1 = float(dist)

            if best_idx < 0:
                best_idx = idx
                best_k0 = k0
                best_k1 = k1
                best_mid = pm
            elif (
                k0 < best_k0
                or (k0 == best_k0 and k1 < best_k1)
                or (k0 == best_k0 and k1 == best_k1 and pm < best_mid)
                or (k0 == best_k0 and k1 == best_k1 and pm == best_mid and idx < best_idx)
            ):
                best_idx = idx
                best_k0 = k0
                best_k1 = k1
                best_mid = pm
            idx = _nb_find_next(parent, p_base, idx + 1)

        return best_idx

    @njit(cache=True)
    def _match_partition_numba(
        rep_offsets: NDArray[np.int64],
        all_mids: NDArray[np.int64],
        all_vals: NDArray[np.float64],
        all_dists: NDArray[np.int32],
        all_strands: NDArray[np.int8],
        steps: NDArray[np.int64],
        num_required: int,
        method_id: int,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int32],
        NDArray[np.int64],
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.int32],
        NDArray[np.int64],
        NDArray[np.int8],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int32],
        NDArray[np.int8],
        NDArray[np.int32],
    ]:
        num_reps = rep_offsets.size - 1
        n_part = all_mids.size

        active_reps = np.empty(num_reps, dtype=np.int64)
        n_active = 0
        max_n = 0
        for r in range(num_reps):
            n_r = rep_offsets[r + 1] - rep_offsets[r]
            if n_r > 0:
                active_reps[n_active] = r
                n_active += 1
                if n_r > max_n:
                    max_n = n_r

        alive = np.ones(n_part, dtype=np.uint8)
        parent = np.empty(n_part + num_reps, dtype=np.int64)
        for r in range(num_reps):
            base = rep_offsets[r]
            n_r = rep_offsets[r + 1] - base
            p_base = base + r
            for i in range(n_r + 1):
                parent[p_base + i] = i

        max_possible = n_part // num_required if num_required > 0 else 0
        init_cap = max_n if max_n > 64 else 64
        if max_possible > 0 and init_cap > max_possible:
            init_cap = max_possible
        if init_cap < 1:
            init_cap = 1
        grp_idx = np.full((init_cap, num_reps), -1, dtype=np.int32)
        cap = init_cap
        n_groups = 0

        if n_active >= num_required:
            seed_buf = np.empty(max_n, dtype=np.int64)
            chosen_idx = np.empty(num_reps, dtype=np.int64)
            chosen_mids = np.empty(num_reps, dtype=np.int64)
            sort_mids = np.empty(num_reps, dtype=np.int64)
            rem_buf = np.empty(num_reps, dtype=np.int64)
            next_rem_buf = np.empty(num_reps, dtype=np.int64)

            for step_i in range(steps.size):
                d = steps[step_i]

                # 1. Enlarge existing groups across missing active replicates.
                for g in range(n_groups):
                    rem_count = 0
                    chosen_count = 0
                    min_mid = 0
                    max_mid = 0
                    for ai in range(n_active):
                        r = active_reps[ai]
                        fidx = grp_idx[g, r]
                        if fidx < 0:
                            rem_buf[rem_count] = r
                            rem_count += 1
                        else:
                            pm = all_mids[fidx]
                            if chosen_count == 0:
                                min_mid = pm
                                max_mid = pm
                            else:
                                if pm < min_mid:
                                    min_mid = pm
                                if pm > max_mid:
                                    max_mid = pm
                            chosen_mids[chosen_count] = pm
                            chosen_count += 1

                    while rem_count > 0:
                        added_any = False
                        next_rem_count = 0
                        for mi in range(rem_count):
                            r = rem_buf[mi]
                            ref_mid = _nb_median_int(chosen_mids, chosen_count, sort_mids)
                            best_idx = _nb_find_best(
                                r,
                                rep_offsets,
                                all_mids,
                                all_vals,
                                parent,
                                min_mid - d,
                                max_mid + d,
                                ref_mid,
                                method_id,
                            )
                            if best_idx >= 0:
                                fidx = rep_offsets[r] + best_idx
                                grp_idx[g, r] = fidx
                                _nb_consume(r, rep_offsets, alive, parent, best_idx)
                                pm = all_mids[fidx]
                                chosen_mids[chosen_count] = pm
                                chosen_count += 1
                                if pm < min_mid:
                                    min_mid = pm
                                if pm > max_mid:
                                    max_mid = pm
                                added_any = True
                            else:
                                next_rem_buf[next_rem_count] = r
                                next_rem_count += 1
                        if not added_any:
                            break
                        for k in range(next_rem_count):
                            rem_buf[k] = next_rem_buf[k]
                        rem_count = next_rem_count

                # 2. Seed new groups from each main replicate in sorted order.
                for main_pos in range(n_active):
                    if n_active - main_pos < num_required:
                        break
                    main_rep = active_reps[main_pos]
                    main_base = rep_offsets[main_rep]
                    main_n = rep_offsets[main_rep + 1] - main_base
                    main_p_base = main_base + main_rep

                    n_alive = 0
                    idx = _nb_find_next(parent, main_p_base, 0)
                    while idx < main_n:
                        seed_buf[n_alive] = idx
                        n_alive += 1
                        idx = _nb_find_next(parent, main_p_base, idx + 1)

                    if n_alive == 0:
                        continue

                    _nb_heapsort_seeds(seed_buf, n_alive, main_base, all_vals, all_mids)

                    for si in range(n_alive):
                        seed_idx = seed_buf[si]
                        if alive[main_base + seed_idx] == 0:
                            continue

                        for ri in range(main_pos, n_active):
                            chosen_idx[active_reps[ri]] = -1
                        chosen_idx[main_rep] = seed_idx
                        seed_mid = all_mids[main_base + seed_idx]
                        chosen_mids[0] = seed_mid
                        chosen_count = 1
                        min_mid = seed_mid
                        max_mid = seed_mid

                        rem_count = 0
                        for ri in range(main_pos + 1, n_active):
                            rem_buf[rem_count] = active_reps[ri]
                            rem_count += 1

                        while rem_count > 0:
                            added_any = False
                            next_rem_count = 0
                            for mi in range(rem_count):
                                other_rep = rem_buf[mi]
                                ref_mid = _nb_median_int(chosen_mids, chosen_count, sort_mids)
                                best_idx = _nb_find_best(
                                    other_rep,
                                    rep_offsets,
                                    all_mids,
                                    all_vals,
                                    parent,
                                    min_mid - d,
                                    max_mid + d,
                                    ref_mid,
                                    method_id,
                                )
                                if best_idx >= 0:
                                    chosen_idx[other_rep] = best_idx
                                    pm = all_mids[rep_offsets[other_rep] + best_idx]
                                    chosen_mids[chosen_count] = pm
                                    chosen_count += 1
                                    if pm < min_mid:
                                        min_mid = pm
                                    if pm > max_mid:
                                        max_mid = pm
                                    added_any = True
                                else:
                                    next_rem_buf[next_rem_count] = other_rep
                                    next_rem_count += 1
                            if not added_any:
                                break
                            for k in range(next_rem_count):
                                rem_buf[k] = next_rem_buf[k]
                            rem_count = next_rem_count

                        if chosen_count >= num_required:
                            if n_groups == cap:
                                new_cap = cap * 2
                                if max_possible > cap and new_cap > max_possible:
                                    new_cap = max_possible
                                new_grp = np.full((new_cap, num_reps), -1, dtype=np.int32)
                                for gi in range(n_groups):
                                    for rj in range(num_reps):
                                        new_grp[gi, rj] = grp_idx[gi, rj]
                                grp_idx = new_grp
                                cap = new_cap

                            for rj in range(num_reps):
                                grp_idx[n_groups, rj] = -1
                            for ri in range(main_pos, n_active):
                                r = active_reps[ri]
                                c_idx = chosen_idx[r]
                                if c_idx >= 0:
                                    _nb_consume(r, rep_offsets, alive, parent, c_idx)
                                    grp_idx[n_groups, r] = rep_offsets[r] + c_idx
                            n_groups += 1

        # Materialize exact compact group arrays + per-group summary stats.
        grp_mid = np.full((n_groups, num_reps), -1, dtype=np.int64)
        grp_val = np.full((n_groups, num_reps), np.nan, dtype=np.float64)
        grp_dist = np.zeros((n_groups, num_reps), dtype=np.int32)
        grp_center = np.empty(n_groups, dtype=np.int64)
        grp_nreps = np.empty(n_groups, dtype=np.int32)
        grp_vsum = np.empty(n_groups, dtype=np.float64)
        grp_med_dist = np.empty(n_groups, dtype=np.int32)
        grp_pp_dist = np.empty(n_groups, dtype=np.int64)
        grp_strand = np.empty(n_groups, dtype=np.int8)

        tmp_mids = np.empty(num_reps, dtype=np.int64)
        tmp_dists = np.empty(num_reps, dtype=np.int64)
        tmp_sort = np.empty(num_reps, dtype=np.int64)

        for g in range(n_groups):
            cnt = 0
            vsum = 0.0
            min_m = 0
            max_m = 0
            first_st = -1
            same_st = True
            for r in range(num_reps):
                fidx = grp_idx[g, r]
                if fidx >= 0:
                    pm = all_mids[fidx]
                    pv = all_vals[fidx]
                    pd = all_dists[fidx]
                    ps = all_strands[fidx]
                    grp_mid[g, r] = pm
                    grp_val[g, r] = pv
                    grp_dist[g, r] = pd
                    tmp_mids[cnt] = pm
                    tmp_dists[cnt] = int(pd)
                    if cnt == 0:
                        min_m = pm
                        max_m = pm
                        first_st = int(ps)
                    else:
                        if pm < min_m:
                            min_m = pm
                        if pm > max_m:
                            max_m = pm
                        if int(ps) != first_st:
                            same_st = False
                    vsum += pv
                    cnt += 1
            grp_center[g] = _nb_median_int(tmp_mids, cnt, tmp_sort)
            grp_nreps[g] = cnt
            grp_vsum[g] = vsum
            grp_med_dist[g] = _nb_median_int(tmp_dists, cnt, tmp_sort)
            grp_pp_dist[g] = (max_m - min_m) if cnt >= 2 else 0
            if same_st and (first_st == 1 or first_st == 2):
                grp_strand[g] = first_st
            else:
                grp_strand[g] = 0

        # Collect remaining unconsumed peaks as compact orphan arrays.
        n_orphans = 0
        for i in range(n_part):
            if alive[i] != 0:
                n_orphans += 1

        orp_mid = np.empty(n_orphans, dtype=np.int64)
        orp_val = np.empty(n_orphans, dtype=np.float64)
        orp_dist = np.empty(n_orphans, dtype=np.int32)
        orp_strand = np.empty(n_orphans, dtype=np.int8)
        orp_rep = np.empty(n_orphans, dtype=np.int32)

        o_pos = 0
        for r in range(num_reps):
            base = rep_offsets[r]
            n_r = rep_offsets[r + 1] - base
            p_base = base + r
            idx = _nb_find_next(parent, p_base, 0)
            while idx < n_r:
                fidx = base + idx
                orp_mid[o_pos] = all_mids[fidx]
                orp_val[o_pos] = all_vals[fidx]
                orp_dist[o_pos] = all_dists[fidx]
                orp_strand[o_pos] = all_strands[fidx]
                orp_rep[o_pos] = r + 1
                o_pos += 1
                idx = _nb_find_next(parent, p_base, idx + 1)

        return (
            grp_mid,
            grp_val,
            grp_dist,
            grp_center,
            grp_nreps,
            grp_vsum,
            grp_med_dist,
            grp_pp_dist,
            grp_strand,
            orp_mid,
            orp_val,
            orp_dist,
            orp_strand,
            orp_rep,
        )

    @njit(cache=True)
    def _nb_compute_group_norm_values(
        grp_val: NDArray[np.float64],
        scales: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        n_groups = grp_val.shape[0]
        num_reps = grp_val.shape[1]
        out = np.empty(n_groups, dtype=np.float64)
        buf = np.empty(num_reps, dtype=np.float64)
        scratch = np.empty(num_reps, dtype=np.float64)
        for g in range(n_groups):
            cnt = 0
            for r in range(num_reps):
                v = grp_val[g, r]
                if not math.isnan(v):
                    sc = scales[r]
                    buf[cnt] = 0.0 if sc == 0.0 else (v * sc)
                    cnt += 1
            out[g] = _nb_median_float(buf, cnt, scratch)
        return out


def _match_partition_python(
    rep_offsets: NDArray[np.int64],
    all_mids: NDArray[np.int64],
    all_vals: NDArray[np.float64],
    all_dists: NDArray[np.int32],
    all_strands: NDArray[np.int8],
    steps: NDArray[np.int64],
    num_required: int,
    method_id: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int64],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int64],
    NDArray[np.int8],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int8],
    NDArray[np.int32],
]:
    """Pure-Python reference fallback matching ``_match_partition_numba`` identically."""
    num_reps = int(rep_offsets.size) - 1
    mids_list = all_mids.tolist()
    vals_list = all_vals.tolist()
    dists_list = all_dists.tolist()
    strands_list = all_strands.tolist()
    offsets_list = rep_offsets.tolist()

    active_reps: list[int] = []
    rep_mids_slices: dict[int, list[int]] = {}
    alive_map: dict[int, list[bool]] = {}
    parent_map: dict[int, list[int]] = {}

    for r in range(num_reps):
        b = offsets_list[r]
        e = offsets_list[r + 1]
        n_r = e - b
        if n_r > 0:
            active_reps.append(r)
            rep_mids_slices[r] = mids_list[b:e]
            alive_map[r] = [True] * n_r
            parent_map[r] = list(range(n_r + 1))

    def _find_next(r: int, idx: int) -> int:
        par = parent_map[r]
        root = idx
        while par[root] != root:
            root = par[root]
        while par[idx] != root:
            nxt = par[idx]
            par[idx] = root
            idx = nxt
        return root

    def _consume(r: int, idx: int) -> None:
        al = alive_map[r]
        if al[idx]:
            al[idx] = False
            parent_map[r][idx] = _find_next(r, idx + 1)

    def _find_best(r: int, lo: int, hi: int, ref_mid: int) -> int:
        b = offsets_list[r]
        rmids = rep_mids_slices[r]
        n_r = len(rmids)
        idx = _find_next(r, bisect_left(rmids, lo))
        best_idx = -1
        best_key: tuple[float, float, int, int] | None = None
        while idx < n_r and rmids[idx] <= hi:
            pm = rmids[idx]
            pv = vals_list[b + idx]
            dist = abs(pm - ref_mid)
            key = (float(dist), -pv, pm, idx) if method_id == 0 else (-pv, float(dist), pm, idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
            idx = _find_next(r, idx + 1)
        return best_idx

    groups_fidx: list[list[int]] = []

    if len(active_reps) >= num_required:
        for d in steps.tolist():
            for row in groups_fidx:
                missing = [r for r in active_reps if row[r] < 0]
                present_mids = [mids_list[row[r]] for r in active_reps if row[r] >= 0]
                while missing:
                    added_any = False
                    still_missing: list[int] = []
                    min_mid = min(present_mids)
                    max_mid = max(present_mids)
                    for r in missing:
                        ref_mid = _median_int(present_mids)
                        best_idx = _find_best(r, min_mid - d, max_mid + d, ref_mid)
                        if best_idx >= 0:
                            fidx = offsets_list[r] + best_idx
                            row[r] = fidx
                            _consume(r, best_idx)
                            pm = mids_list[fidx]
                            present_mids.append(pm)
                            if pm < min_mid:
                                min_mid = pm
                            if pm > max_mid:
                                max_mid = pm
                            added_any = True
                        else:
                            still_missing.append(r)
                    if not added_any:
                        break
                    missing = still_missing

            n_active = len(active_reps)
            for main_pos, main_rep in enumerate(active_reps):
                if n_active - main_pos < num_required:
                    break
                main_base = offsets_list[main_rep]
                n_r = len(rep_mids_slices[main_rep])
                alive_idxs: list[int] = []
                idx = _find_next(main_rep, 0)
                while idx < n_r:
                    alive_idxs.append(idx)
                    idx = _find_next(main_rep, idx + 1)
                if not alive_idxs:
                    continue
                alive_idxs.sort(
                    key=lambda i: (-vals_list[main_base + i], mids_list[main_base + i], i)
                )
                other_template = active_reps[main_pos + 1 :]

                for seed_idx in alive_idxs:
                    if not alive_map[main_rep][seed_idx]:
                        continue
                    seed_mid = mids_list[main_base + seed_idx]
                    chosen: dict[int, int] = {main_rep: seed_idx}
                    chosen_mids = [seed_mid]
                    min_mid = seed_mid
                    max_mid = seed_mid
                    remaining = list(other_template)
                    while remaining:
                        added_any = False
                        next_remaining: list[int] = []
                        for other_rep in remaining:
                            ref_mid = _median_int(chosen_mids)
                            best_idx = _find_best(other_rep, min_mid - d, max_mid + d, ref_mid)
                            if best_idx >= 0:
                                chosen[other_rep] = best_idx
                                pm = mids_list[offsets_list[other_rep] + best_idx]
                                chosen_mids.append(pm)
                                if pm < min_mid:
                                    min_mid = pm
                                if pm > max_mid:
                                    max_mid = pm
                                added_any = True
                            else:
                                next_remaining.append(other_rep)
                        if not added_any:
                            break
                        remaining = next_remaining

                    if len(chosen) >= num_required:
                        row = [-1] * num_reps
                        for r, c_idx in chosen.items():
                            _consume(r, c_idx)
                            row[r] = offsets_list[r] + c_idx
                        groups_fidx.append(row)

    n_groups = len(groups_fidx)
    grp_mid = np.full((n_groups, num_reps), -1, dtype=np.int64)
    grp_val = np.full((n_groups, num_reps), np.nan, dtype=np.float64)
    grp_dist = np.zeros((n_groups, num_reps), dtype=np.int32)
    grp_center = np.empty(n_groups, dtype=np.int64)
    grp_nreps = np.empty(n_groups, dtype=np.int32)
    grp_vsum = np.empty(n_groups, dtype=np.float64)
    grp_med_dist = np.empty(n_groups, dtype=np.int32)
    grp_pp_dist = np.empty(n_groups, dtype=np.int64)
    grp_strand = np.empty(n_groups, dtype=np.int8)

    for g, row in enumerate(groups_fidx):
        p_mids: list[int] = []
        p_dists: list[int] = []
        p_strands: set[int] = set()
        vsum = 0.0
        for r, fidx in enumerate(row):
            if fidx >= 0:
                pm = mids_list[fidx]
                pv = vals_list[fidx]
                pd = dists_list[fidx]
                ps = strands_list[fidx]
                grp_mid[g, r] = pm
                grp_val[g, r] = pv
                grp_dist[g, r] = pd
                p_mids.append(pm)
                p_dists.append(pd)
                p_strands.add(ps)
                vsum += pv
        grp_center[g] = _median_int(p_mids)
        grp_nreps[g] = len(p_mids)
        grp_vsum[g] = vsum
        grp_med_dist[g] = _median_int(p_dists)
        grp_pp_dist[g] = (max(p_mids) - min(p_mids)) if len(p_mids) >= 2 else 0
        if len(p_strands) == 1:
            only_s = next(iter(p_strands))
            grp_strand[g] = only_s if only_s in (1, 2) else 0
        else:
            grp_strand[g] = 0

    orp_m: list[int] = []
    orp_v: list[float] = []
    orp_d: list[int] = []
    orp_s: list[int] = []
    orp_r: list[int] = []
    for r in active_reps:
        b = offsets_list[r]
        n_r = len(rep_mids_slices[r])
        idx = _find_next(r, 0)
        while idx < n_r:
            fidx = b + idx
            orp_m.append(mids_list[fidx])
            orp_v.append(vals_list[fidx])
            orp_d.append(dists_list[fidx])
            orp_s.append(strands_list[fidx])
            orp_r.append(r + 1)
            idx = _find_next(r, idx + 1)

    return (
        grp_mid,
        grp_val,
        grp_dist,
        grp_center,
        grp_nreps,
        grp_vsum,
        grp_med_dist,
        grp_pp_dist,
        grp_strand,
        np.asarray(orp_m, dtype=np.int64),
        np.asarray(orp_v, dtype=np.float64),
        np.asarray(orp_d, dtype=np.int32),
        np.asarray(orp_s, dtype=np.int8),
        np.asarray(orp_r, dtype=np.int32),
    )


def _compute_group_norm_values(
    grp_val: NDArray[np.float64],
    scales: NDArray[np.float64],
) -> NDArray[np.float64]:
    if grp_val.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if _HAS_NUMBA:
        return _nb_compute_group_norm_values(grp_val, scales)
    n_groups, num_reps = grp_val.shape
    out = np.empty(n_groups, dtype=np.float64)
    scales_list = scales.tolist()
    vals_rows = grp_val.tolist()
    for g in range(n_groups):
        row = vals_rows[g]
        norm_vals: list[float] = []
        for r in range(num_reps):
            v = row[r]
            if not math.isnan(v):
                sc = scales_list[r]
                norm_vals.append(0.0 if sc == 0.0 else (v * sc))
        out[g] = _median_float(norm_vals)
    return out


def _median_float_inplace(arr: NDArray[np.float64]) -> float:
    n = int(arr.size)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        arr.partition(mid)
        return float(arr[mid])
    arr.partition((mid - 1, mid))
    return float((arr[mid - 1] + arr[mid]) * 0.5)


def _median_int32_as_float_inplace(arr: NDArray[np.int32]) -> float:
    n = int(arr.size)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        arr.partition(mid)
        return float(arr[mid])
    arr.partition((mid - 1, mid))
    return (float(arr[mid - 1]) + float(arr[mid])) * 0.5


def _compute_compact_scales(
    rep_ids: list[int],
    replicate_medians: dict[int, float],
    matched_counts: list[int],
    global_median: float,
    total_groups: int,
) -> NDArray[np.float64]:
    num_reps = len(rep_ids)
    scales = np.empty(num_reps, dtype=np.float64)
    warned_zero_global = False
    for ri, r_id in enumerate(rep_ids):
        rep_med = replicate_medians[r_id]
        if rep_med > 0.0 and global_median > 0.0:
            scales[ri] = global_median / rep_med
        elif global_median == 0.0:
            if not warned_zero_global and total_groups > 0:
                logger.warning(
                    "Global replicate median is 0.0; setting normalized values to 0.0."
                )
                warned_zero_global = True
            scales[ri] = 0.0
        else:
            if matched_counts[ri] > 0:
                logger.warning(
                    "Replicate %d has median 0.0; using raw value without median scaling.",
                    r_id,
                )
            scales[ri] = 1.0
    return scales


def _match_compact_partitions(
    partitions: dict[tuple[str, str], dict[int, _CompactRepArrays]],
    *,
    num_reps: int,
    method: str,
    distance: int,
    distance_step: int,
    num_required: int,
    release_partitions: bool,
) -> list[_ChromMatchBlock]:
    """Run compact multi-replicate matching grouped by natural chromosome order."""
    steps_arr = np.asarray(_distance_schedule(distance, distance_step), dtype=np.int64)
    method_id = 0 if method == "closest" else 1
    match_fn = _match_partition_numba if _HAS_NUMBA else _match_partition_python

    by_chrom: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for part_key in partitions:
        by_chrom[part_key[0]].append(part_key)

    sorted_chroms = sorted(by_chrom.keys(), key=_natural_chrom_key)
    blocks: list[_ChromMatchBlock] = []

    for chrom in sorted_chroms:
        part_keys = sorted(by_chrom[chrom], key=lambda k: _strand_sort_key(k[1]))
        part_outputs = []
        for part_key in part_keys:
            rep_map = partitions.pop(part_key) if release_partitions else partitions[part_key]
            rep_offsets, all_mids, all_vals, all_dists, all_strands = _pack_partition_arrays(
                rep_map, num_reps
            )
            part_outputs.append(
                match_fn(
                    rep_offsets,
                    all_mids,
                    all_vals,
                    all_dists,
                    all_strands,
                    steps_arr,
                    num_required,
                    method_id,
                )
            )

        if len(part_outputs) == 1:
            (
                grp_mid,
                grp_val,
                grp_dist,
                grp_center,
                grp_nreps,
                grp_vsum,
                grp_med_dist,
                grp_pp_dist,
                grp_strand,
                orp_mid,
                orp_val,
                orp_dist,
                orp_strand,
                orp_rep,
            ) = part_outputs[0]
        else:
            grp_mid = np.concatenate([o[0] for o in part_outputs], axis=0)
            grp_val = np.concatenate([o[1] for o in part_outputs], axis=0)
            grp_dist = np.concatenate([o[2] for o in part_outputs], axis=0)
            grp_center = np.concatenate([o[3] for o in part_outputs])
            grp_nreps = np.concatenate([o[4] for o in part_outputs])
            grp_vsum = np.concatenate([o[5] for o in part_outputs])
            grp_med_dist = np.concatenate([o[6] for o in part_outputs])
            grp_pp_dist = np.concatenate([o[7] for o in part_outputs])
            grp_strand = np.concatenate([o[8] for o in part_outputs])
            orp_mid = np.concatenate([o[9] for o in part_outputs])
            orp_val = np.concatenate([o[10] for o in part_outputs])
            orp_dist = np.concatenate([o[11] for o in part_outputs])
            orp_strand = np.concatenate([o[12] for o in part_outputs])
            orp_rep = np.concatenate([o[13] for o in part_outputs])

        # Sort chromosome groups by (midpoint, -num_replicates, -value_sum), matching match_replicates.
        if grp_center.size > 1:
            g_ord = np.lexsort((-grp_vsum, -grp_nreps, grp_center))
            grp_mid = grp_mid[g_ord]
            grp_val = grp_val[g_ord]
            grp_dist = grp_dist[g_ord]
            grp_center = grp_center[g_ord]
            grp_nreps = grp_nreps[g_ord]
            grp_vsum = grp_vsum[g_ord]
            grp_med_dist = grp_med_dist[g_ord]
            grp_pp_dist = grp_pp_dist[g_ord]
            grp_strand = grp_strand[g_ord]

        # Sort chromosome orphans by (midpoint, replicate_id, -value), matching match_replicates.
        if orp_mid.size > 1:
            o_ord = np.lexsort((-orp_val, orp_rep, orp_mid))
            orp_mid = orp_mid[o_ord]
            orp_val = orp_val[o_ord]
            orp_dist = orp_dist[o_ord]
            orp_strand = orp_strand[o_ord]
            orp_rep = orp_rep[o_ord]

        blocks.append(
            _ChromMatchBlock(
                chrom=chrom,
                grp_mid=grp_mid,
                grp_val=grp_val,
                grp_dist=grp_dist,
                grp_center=grp_center,
                grp_nreps=grp_nreps,
                grp_vsum=grp_vsum,
                grp_med_dist=grp_med_dist,
                grp_pp_dist=grp_pp_dist,
                grp_strand=grp_strand,
                orp_mid=orp_mid,
                orp_val=orp_val,
                orp_dist=orp_dist,
                orp_strand=orp_strand,
                orp_rep=orp_rep,
            )
        )

    return blocks


def _write_key_compact(
    output_path: Path,
    *,
    rep_ids: list[int],
    replicate_files: dict[int, str],
    replicate_medians: dict[int, float],
    matched_counts: list[int],
    orphan_counts: list[int],
    scales: NDArray[np.float64],
    global_median: float,
    global_median_distance: float,
    total_groups: int,
    total_orphans: int,
) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(
            "replicate_id\tfilename\tmedian_value\tmatched_peaks\torphan_peaks\tscale_factor\n"
        )
        for ri, r in enumerate(rep_ids):
            med = replicate_medians.get(r, 0.0)
            fh.write(
                f"{r}\t{replicate_files[r]}\t{med:.4f}\t"
                f"{matched_counts[ri]}\t{orphan_counts[ri]}\t{float(scales[ri]):.6f}\n"
            )
        fh.write(f"# global_median\t{global_median:.4f}\n")
        fh.write(f"# global_median_distance\t{global_median_distance:.4f}\n")
        fh.write(f"# total_groups\t{total_groups}\n")
        fh.write(f"# total_orphans\t{total_orphans}\n")


def _write_summary_block_to_fh(
    fh: TextIO,
    chrom: str,
    grp_val: NDArray[np.float64],
    grp_center: NDArray[np.int64],
    grp_nreps: NDArray[np.int32],
    grp_vsum: NDArray[np.float64],
    grp_med_dist: NDArray[np.int32],
    grp_pp_dist: NDArray[np.int64],
    grp_strand: NDArray[np.int8],
    scales: NDArray[np.float64],
    *,
    is_gff: bool,
) -> None:
    n = int(grp_center.size)
    if n == 0:
        return
    strand_decode = _STRAND_DECODE
    chunk_size = 4096
    for start_i in range(0, n, chunk_size):
        end_i = min(n, start_i + chunk_size)
        norm_vals = _compute_group_norm_values(grp_val[start_i:end_i], scales).tolist()
        centers = grp_center[start_i:end_i].tolist()
        nreps_l = grp_nreps[start_i:end_i].tolist()
        vsums = grp_vsum[start_i:end_i].tolist()
        med_dists = grp_med_dist[start_i:end_i].tolist()
        pp_dists = grp_pp_dist[start_i:end_i].tolist()
        strands = grp_strand[start_i:end_i].tolist()

        if is_gff:
            lines = [
                f"{chrom}\trepmatch\t.\t{c}\t{c + 1}\t{nv:.4f}\t{strand_decode[st]}\t.\t"
                f"cw_distance={md};replicates={nr};value_sum={vs:.4f};peakpeak_distance={pp}\n"
                for c, nv, st, md, nr, vs, pp in zip(
                    centers, norm_vals, strands, med_dists, nreps_l, vsums, pp_dists
                )
            ]
        else:
            lines = [
                f"{chrom}\t{c}\t{c}\t{c + 1}\t{nv:.4f}\t{vs:.4f}\t{md}\t{nr}\t{pp}\t{strand_decode[st]}\n"
                for c, nv, vs, md, nr, pp, st in zip(
                    centers, norm_vals, vsums, med_dists, nreps_l, pp_dists, strands
                )
            ]
        fh.writelines(lines)


def _write_summary_compact(
    blocks: list[_ChromMatchBlock],
    scales: NDArray[np.float64],
    output_path: Path,
    fmt: str,
) -> None:
    fmt_lower = fmt.lower()
    is_gff = fmt_lower in {"gff", "gff3"}

    with output_path.open("w", encoding="utf-8") as fh:
        if not is_gff:
            fh.write(
                "chrom\tmidpoint\tstart\tend\tnormalized_value\tvalue_sum\t"
                "median_distance\tnum_replicates\tpeakpeak_distance\tstrand\n"
            )
        for blk in blocks:
            _write_summary_block_to_fh(
                fh,
                blk.chrom,
                blk.grp_val,
                blk.grp_center,
                blk.grp_nreps,
                blk.grp_vsum,
                blk.grp_med_dist,
                blk.grp_pp_dist,
                blk.grp_strand,
                scales,
                is_gff=is_gff,
            )


def _detail_header_line(rep_ids: list[int]) -> str:
    header_cols = [
        "chrom",
        "midpoint",
        "normalized_value",
        "value_sum",
        "median_distance",
        "num_replicates",
        "peakpeak_distance",
    ]
    for r in rep_ids:
        header_cols.extend(
            [
                f"rep{r}_chrom",
                f"rep{r}_midpoint",
                f"rep{r}_distance",
                f"rep{r}_value",
                f"rep{r}_norm_value",
                f"rep{r}_id",
            ]
        )
    return "\t".join(header_cols) + "\n"


def _write_detail_block_to_fh(
    fh: TextIO,
    chrom: str,
    grp_mid: NDArray[np.int64],
    grp_val: NDArray[np.float64],
    grp_dist: NDArray[np.int32],
    grp_center: NDArray[np.int64],
    grp_nreps: NDArray[np.int32],
    grp_vsum: NDArray[np.float64],
    grp_med_dist: NDArray[np.int32],
    grp_pp_dist: NDArray[np.int64],
    rep_ids: list[int],
    scales: NDArray[np.float64],
) -> None:
    n = int(grp_center.size)
    if n == 0:
        return
    num_reps = len(rep_ids)
    scales_list = scales.tolist()
    missing_frags = [f"\t.\t.\t.\t.\t.\t{r}" for r in rep_ids]
    isnan = math.isnan
    chunk_size = 4096

    for start_i in range(0, n, chunk_size):
        end_i = min(n, start_i + chunk_size)
        norm_vals = _compute_group_norm_values(grp_val[start_i:end_i], scales).tolist()
        centers = grp_center[start_i:end_i].tolist()
        nreps_l = grp_nreps[start_i:end_i].tolist()
        vsums = grp_vsum[start_i:end_i].tolist()
        med_dists = grp_med_dist[start_i:end_i].tolist()
        pp_dists = grp_pp_dist[start_i:end_i].tolist()
        mids_rows = grp_mid[start_i:end_i].tolist()
        vals_rows = grp_val[start_i:end_i].tolist()
        dists_rows = grp_dist[start_i:end_i].tolist()

        lines: list[str] = []
        for gi in range(end_i - start_i):
            parts = [
                f"{chrom}\t{centers[gi]}\t{norm_vals[gi]:.4f}\t{vsums[gi]:.4f}\t"
                f"{med_dists[gi]}\t{nreps_l[gi]}\t{pp_dists[gi]}"
            ]
            m_row = mids_rows[gi]
            v_row = vals_rows[gi]
            d_row = dists_rows[gi]
            for ri in range(num_reps):
                v = v_row[ri]
                if isnan(v):
                    parts.append(missing_frags[ri])
                else:
                    sc = scales_list[ri]
                    nv = 0.0 if sc == 0.0 else (v * sc)
                    parts.append(
                        f"\t{chrom}\t{m_row[ri]}\t{d_row[ri]}\t{v:.4f}\t{nv:.4f}\t{rep_ids[ri]}"
                    )
            parts.append("\n")
            lines.append("".join(parts))
        fh.writelines(lines)


def _write_detail_compact(
    blocks: list[_ChromMatchBlock],
    rep_ids: list[int],
    scales: NDArray[np.float64],
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(_detail_header_line(rep_ids))
        for blk in blocks:
            _write_detail_block_to_fh(
                fh,
                blk.chrom,
                blk.grp_mid,
                blk.grp_val,
                blk.grp_dist,
                blk.grp_center,
                blk.grp_nreps,
                blk.grp_vsum,
                blk.grp_med_dist,
                blk.grp_pp_dist,
                rep_ids,
                scales,
            )


def _write_orphan_block_to_fh(
    fh: TextIO,
    chrom: str,
    orp_mid: NDArray[np.int64],
    orp_dist: NDArray[np.int32],
    orp_val: NDArray[np.float64],
    orp_strand: NDArray[np.int8],
    orp_rep: NDArray[np.int32],
) -> None:
    n = int(orp_mid.size)
    if n == 0:
        return
    strand_decode = _STRAND_DECODE
    chunk_size = 4096
    for start_i in range(0, n, chunk_size):
        end_i = min(n, start_i + chunk_size)
        mids = orp_mid[start_i:end_i].tolist()
        dists = orp_dist[start_i:end_i].tolist()
        vals = orp_val[start_i:end_i].tolist()
        strands = orp_strand[start_i:end_i].tolist()
        reps = orp_rep[start_i:end_i].tolist()
        fh.writelines(
            f"{chrom}\t{m}\t{d}\t{v:.4f}\t{strand_decode[st]}\t{r}\n"
            for m, d, v, st, r in zip(mids, dists, vals, strands, reps)
        )


def _write_orphan_compact(
    blocks: list[_ChromMatchBlock],
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("chrom\tmidpoint\tdistance\tvalue\tstrand\treplicate_id\n")
        for blk in blocks:
            _write_orphan_block_to_fh(
                fh,
                blk.chrom,
                blk.orp_mid,
                blk.orp_dist,
                blk.orp_val,
                blk.orp_strand,
                blk.orp_rep,
            )


# ---------------------------------------------------------------------------
# Two-pass out-of-core chromosome disk spooling (exact genome-wide medians)
# ---------------------------------------------------------------------------


class _LRUBinaryWriterPool:
    """Bounded LRU cache of binary append file handles for per-chromosome spooling.

    Caps simultaneous open file descriptors (default 64) so assemblies with
    thousands of unplaced contigs never exhaust OS open-FD limits.
    """

    def __init__(self, spool_dir: Path, max_open: int = _SPOOL_MAX_OPEN_FILES) -> None:
        self._spool_dir = spool_dir
        self._max_open = max(1, max_open)
        self._open: OrderedDict[int, BinaryIO] = OrderedDict()
        self._paths: dict[int, Path] = {}

    def path_for(self, chrom_idx: int) -> Path:
        path = self._paths.get(chrom_idx)
        if path is None:
            path = self._spool_dir / f"chrom_in_{chrom_idx}.bin"
            self._paths[chrom_idx] = path
        return path

    def write(self, chrom_idx: int, data: bytes | bytearray) -> None:
        if not data:
            return
        fh = self._open.get(chrom_idx)
        if fh is not None:
            self._open.move_to_end(chrom_idx)
        else:
            if len(self._open) >= self._max_open:
                _, old_fh = self._open.popitem(last=False)
                old_fh.close()
            fh = self.path_for(chrom_idx).open("ab")
            self._open[chrom_idx] = fh
        fh.write(data)

    def close_all(self) -> None:
        while self._open:
            _, fh = self._open.popitem(last=False)
            fh.close()


def _spool_replicates_by_chrom(
    files: Sequence[Path],
    spool_dir: Path,
    *,
    low_limit: int,
    up_limit: int,
) -> dict[str, Path]:
    """Step A: stream each replicate file once into per-chromosome binary spools.

    Writes packed 25-byte records ``(rep_idx: int32, strand_code: int8,
    dist: int32, mid: int64, val: float64)`` buffered in ~64 KB per-chromosome
    bytearrays with an LRU handle cache capped at 64 open files.
    """
    writer_pool = _LRUBinaryWriterPool(spool_dir, max_open=_SPOOL_MAX_OPEN_FILES)
    chrom_to_idx: dict[str, int] = {}
    chrom_paths: dict[str, Path] = {}
    strand_encode = _STRAND_ENCODE
    pack_rec = _SPOOL_RECORD_STRUCT.pack
    flush_bytes = _SPOOL_BUF_FLUSH_BYTES

    try:
        for rep_idx, file_path in enumerate(files):
            bufs: dict[int, bytearray] = {}
            with _open_text(file_path) as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line[0] == "#":
                        continue
                    if line[0] in ("t", "T", "b", "B"):
                        lower = line[:8].lower()
                        if lower.startswith(("track ", "browser ")):
                            continue

                    cols = line.split("\t") if "\t" in line else line.split()
                    ncols = len(cols)
                    if ncols < 4:
                        continue

                    if ncols >= 9:
                        try:
                            start = int(cols[3])
                            end = int(cols[4])
                        except ValueError:
                            try:
                                start = _parse_int_tolerant(cols[3])
                                end = _parse_int_tolerant(cols[4])
                            except ValueError:
                                continue
                        score_tok = cols[5].strip()
                        if score_tok in {".", ""}:
                            value = 0.0
                        else:
                            try:
                                value = float(score_tok)
                            except ValueError:
                                continue
                        strand_tok = cols[6].strip()
                        strand_str = strand_tok if strand_tok in {"+", "-", "."} else "."
                        midpoint = (start + end) // 2
                        distance = _parse_cw_distance(cols[8])
                    elif ncols >= 6:
                        try:
                            start0 = _parse_int_tolerant(cols[1])
                            end0 = _parse_int_tolerant(cols[2])
                        except ValueError:
                            continue
                        score_tok = cols[4].strip()
                        if score_tok in {".", ""}:
                            value = 0.0
                        else:
                            try:
                                value = float(score_tok)
                            except ValueError:
                                continue
                        strand_tok = cols[5].strip()
                        strand_str = strand_tok if strand_tok in {"+", "-", "."} else "."
                        midpoint = (start0 + 1) if end0 <= start0 else ((start0 + 1 + end0) // 2)
                        distance = _parse_cw_distance(cols[3])
                    elif ncols == 5:
                        col1 = cols[1].strip()
                        if col1 in {"+", "-", "."}:
                            try:
                                start = _parse_int_tolerant(cols[2])
                                end = _parse_int_tolerant(cols[3])
                                value = float(cols[4])
                            except ValueError:
                                continue
                            midpoint = (start + end) // 2
                            distance = 0
                            strand_str = col1
                        else:
                            try:
                                start = _parse_int_tolerant(cols[1])
                                end = _parse_int_tolerant(cols[2])
                                value = float(cols[3])
                                distance = _parse_int_tolerant(cols[4])
                            except ValueError:
                                continue
                            midpoint = (start + end) // 2
                            strand_str = "."
                    else:
                        try:
                            start = _parse_int_tolerant(cols[1])
                            end = _parse_int_tolerant(cols[2])
                            value = float(cols[3])
                        except ValueError:
                            continue
                        midpoint = (start + end) // 2
                        distance = 0
                        strand_str = "."

                    if distance < low_limit or distance > up_limit:
                        continue

                    raw_chrom = cols[0].strip()
                    c_idx = chrom_to_idx.get(raw_chrom)
                    if c_idx is None:
                        chrom = sys.intern(raw_chrom)
                        c_idx = len(chrom_to_idx)
                        chrom_to_idx[chrom] = c_idx
                        chrom_paths[chrom] = writer_pool.path_for(c_idx)

                    buf = bufs.get(c_idx)
                    if buf is None:
                        buf = bytearray()
                        bufs[c_idx] = buf
                    buf.extend(pack_rec(rep_idx, strand_encode[strand_str], distance, midpoint, value))
                    if len(buf) >= flush_bytes:
                        writer_pool.write(c_idx, buf)
                        buf.clear()

            for c_idx, buf in bufs.items():
                if buf:
                    writer_pool.write(c_idx, buf)
            bufs.clear()
    finally:
        writer_pool.close_all()

    return chrom_paths


def _pack_spooled_partition_arrays(
    part_recs: NDArray[np.void],
    num_reps: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int8],
]:
    """Pack spooled structured records for one partition into CSR arrays sorted by ``(mid, -val, dist)``."""
    rep_idx_arr = part_recs["rep_idx"]
    counts = np.bincount(rep_idx_arr, minlength=num_reps)
    rep_offsets = np.zeros(num_reps + 1, dtype=np.int64)
    np.cumsum(counts[:num_reps], out=rep_offsets[1:])
    total = int(rep_offsets[num_reps])

    all_mids = np.empty(total, dtype=np.int64)
    all_vals = np.empty(total, dtype=np.float64)
    all_dists = np.empty(total, dtype=np.int32)
    all_strands = np.empty(total, dtype=np.int8)

    if total == 0:
        return rep_offsets, all_mids, all_vals, all_dists, all_strands

    # Step A streams replicates in ascending rep_idx order, so rep_idx_arr is
    # monotonic; verify cheaply and fall back to boolean masking if ever unsorted.
    is_monotonic = bool(total <= 1 or np.all(rep_idx_arr[:-1] <= rep_idx_arr[1:]))

    for r in range(num_reps):
        n = int(counts[r])
        if n == 0:
            continue
        start = int(rep_offsets[r])
        end = start + n
        sub = part_recs[start:end] if is_monotonic else part_recs[rep_idx_arr == r]
        r_mids = sub["mid"]
        r_vals = sub["val"]
        r_dists = sub["dist"]
        r_strands = sub["strand"]
        if n > 1:
            order = np.lexsort((r_dists, -r_vals, r_mids))
            all_mids[start:end] = r_mids[order]
            all_vals[start:end] = r_vals[order]
            all_dists[start:end] = r_dists[order]
            all_strands[start:end] = r_strands[order]
        else:
            all_mids[start] = r_mids[0]
            all_vals[start] = r_vals[0]
            all_dists[start] = r_dists[0]
            all_strands[start] = r_strands[0]

    return rep_offsets, all_mids, all_vals, all_dists, all_strands


def _match_single_chrom_spooled(
    in_path: Path,
    *,
    num_reps: int,
    strand_aware: bool,
    steps_arr: NDArray[np.int64],
    num_required: int,
    method_id: int,
    unlink_input: bool,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int64],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int64],
    NDArray[np.int8],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int8],
    NDArray[np.int32],
]:
    """Load, match, and sort a single chromosome from its binary spool file."""
    records = np.fromfile(in_path, dtype=_SPOOL_RECORD_DTYPE)
    if unlink_input:
        in_path.unlink(missing_ok=True)

    match_fn = _match_partition_numba if _HAS_NUMBA else _match_partition_python

    if not strand_aware:
        rep_offsets, all_mids, all_vals, all_dists, all_strands = _pack_spooled_partition_arrays(
            records, num_reps
        )
        del records
        part_outputs = [
            match_fn(
                rep_offsets,
                all_mids,
                all_vals,
                all_dists,
                all_strands,
                steps_arr,
                num_required,
                method_id,
            )
        ]
        del rep_offsets, all_mids, all_vals, all_dists, all_strands
    else:
        # Match exact _strand_sort_key order: "+" (1), "-" (2), "." (0).
        strands_col = records["strand"]
        packed_parts = []
        for sc in (1, 2, 0):
            mask = strands_col == sc
            if np.any(mask):
                packed_parts.append(_pack_spooled_partition_arrays(records[mask], num_reps))
        del strands_col, records

        part_outputs = []
        while packed_parts:
            rep_offsets, all_mids, all_vals, all_dists, all_strands = packed_parts.pop(0)
            part_outputs.append(
                match_fn(
                    rep_offsets,
                    all_mids,
                    all_vals,
                    all_dists,
                    all_strands,
                    steps_arr,
                    num_required,
                    method_id,
                )
            )
            del rep_offsets, all_mids, all_vals, all_dists, all_strands

    if len(part_outputs) == 1:
        (
            grp_mid,
            grp_val,
            grp_dist,
            grp_center,
            grp_nreps,
            grp_vsum,
            grp_med_dist,
            grp_pp_dist,
            grp_strand,
            orp_mid,
            orp_val,
            orp_dist,
            orp_strand,
            orp_rep,
        ) = part_outputs[0]
    else:
        grp_mid = np.concatenate([o[0] for o in part_outputs], axis=0)
        grp_val = np.concatenate([o[1] for o in part_outputs], axis=0)
        grp_dist = np.concatenate([o[2] for o in part_outputs], axis=0)
        grp_center = np.concatenate([o[3] for o in part_outputs])
        grp_nreps = np.concatenate([o[4] for o in part_outputs])
        grp_vsum = np.concatenate([o[5] for o in part_outputs])
        grp_med_dist = np.concatenate([o[6] for o in part_outputs])
        grp_pp_dist = np.concatenate([o[7] for o in part_outputs])
        grp_strand = np.concatenate([o[8] for o in part_outputs])
        orp_mid = np.concatenate([o[9] for o in part_outputs])
        orp_val = np.concatenate([o[10] for o in part_outputs])
        orp_dist = np.concatenate([o[11] for o in part_outputs])
        orp_strand = np.concatenate([o[12] for o in part_outputs])
        orp_rep = np.concatenate([o[13] for o in part_outputs])
    del part_outputs

    if grp_center.size > 1:
        g_ord = np.lexsort((-grp_vsum, -grp_nreps, grp_center))
        grp_mid = grp_mid[g_ord]
        grp_val = grp_val[g_ord]
        grp_dist = grp_dist[g_ord]
        grp_center = grp_center[g_ord]
        grp_nreps = grp_nreps[g_ord]
        grp_vsum = grp_vsum[g_ord]
        grp_med_dist = grp_med_dist[g_ord]
        grp_pp_dist = grp_pp_dist[g_ord]
        grp_strand = grp_strand[g_ord]

    if orp_mid.size > 1:
        o_ord = np.lexsort((-orp_val, orp_rep, orp_mid))
        orp_mid = orp_mid[o_ord]
        orp_val = orp_val[o_ord]
        orp_dist = orp_dist[o_ord]
        orp_strand = orp_strand[o_ord]
        orp_rep = orp_rep[o_ord]

    return (
        grp_mid,
        grp_val,
        grp_dist,
        grp_center,
        grp_nreps,
        grp_vsum,
        grp_med_dist,
        grp_pp_dist,
        grp_strand,
        orp_mid,
        orp_val,
        orp_dist,
        orp_strand,
        orp_rep,
    )


def _process_repmatch_spooled(
    files: list[Path],
    replicate_files: dict[int, str],
    *,
    methods: list[str],
    output_dir: str | Path | None,
    base_parent: Path,
    distance: int,
    distance_step: int,
    num_required: int,
    low_limit: int,
    up_limit: int,
    fmt_lower: str,
    summary_ext: str,
    plot_format: str,
    strand_aware: bool,
    generate_plots: bool,
    temp_dir: str | Path | None = None,
) -> list[RepMatchResult]:
    """Two-pass out-of-core chromosome disk-spooled matching with exact genome-wide medians."""
    num_reps = len(files)
    rep_ids = list(range(1, num_reps + 1))
    is_gff = fmt_lower in {"gff", "gff3"}
    steps_arr = np.asarray(_distance_schedule(distance, distance_step), dtype=np.int64)

    spool_parent: Path | None = None
    if temp_dir is not None:
        spool_parent = Path(temp_dir)
        spool_parent.mkdir(parents=True, exist_ok=True)

    results: list[RepMatchResult] = []
    n_methods = len(methods)

    with tempfile.TemporaryDirectory(prefix="repmatch_spool_", dir=spool_parent) as tmp_str:
        spool_root = Path(tmp_str)

        # Step A: stream each replicate file once into per-chromosome binary spools.
        chrom_in_paths = _spool_replicates_by_chrom(
            files,
            spool_root,
            low_limit=low_limit,
            up_limit=up_limit,
        )
        sorted_chroms = sorted(chrom_in_paths.keys(), key=_natural_chrom_key)

        for m_idx, m in enumerate(methods):
            is_last_method = m_idx == n_methods - 1
            method_id = 0 if m == "closest" else 1

            if output_dir is None:
                run_dir = (
                    base_parent
                    / f"repmatch_output_{m}_d{distance}_s{distance_step}_n{num_required}"
                )
            elif len(methods) > 1:
                run_dir = base_parent / m
            else:
                run_dir = base_parent
            run_dir.mkdir(parents=True, exist_ok=True)

            method_spool = spool_root / f"pass_{m_idx}_{m}"
            method_spool.mkdir(parents=True, exist_ok=True)

            rep_val_paths = [method_spool / f"rep_vals_{ri}.bin" for ri in range(num_reps)]
            med_dist_path = method_spool / "med_dists.bin"
            pp_dist_path = method_spool / "pp_dists.bin"

            matched_counts = [0] * num_reps
            orphan_counts = [0] * num_reps
            total_groups = 0
            total_orphans = 0
            max_rep_bin = max(num_reps, 1)
            hist_counts: dict[int, int] = defaultdict(int)
            chrom_grp_files: list[tuple[str, Path]] = []

            # Step B (Pass 1): per-chromosome matching, immediate orphan streaming,
            # genome-wide median value collection, and uncompressed NPZ group spooling.
            orphan_fh: TextIO | None = None
            rep_val_fhs: list[BinaryIO] = []
            med_dist_fh: BinaryIO | None = None
            pp_dist_fh: BinaryIO | None = None
            try:
                orphan_fh = (run_dir / "orphan.txt").open("w", encoding="utf-8")
                orphan_fh.write("chrom\tmidpoint\tdistance\tvalue\tstrand\treplicate_id\n")
                for p in rep_val_paths:
                    rep_val_fhs.append(p.open("wb"))
                med_dist_fh = med_dist_path.open("wb")
                if generate_plots:
                    pp_dist_fh = pp_dist_path.open("wb")

                for c_pos, chrom in enumerate(sorted_chroms):
                    in_path = chrom_in_paths[chrom]
                    if not in_path.exists() or in_path.stat().st_size == 0:
                        if is_last_method:
                            in_path.unlink(missing_ok=True)
                        continue

                    (
                        grp_mid,
                        grp_val,
                        grp_dist,
                        grp_center,
                        grp_nreps,
                        grp_vsum,
                        grp_med_dist,
                        grp_pp_dist,
                        grp_strand,
                        orp_mid,
                        orp_val,
                        orp_dist,
                        orp_strand,
                        orp_rep,
                    ) = _match_single_chrom_spooled(
                        in_path,
                        num_reps=num_reps,
                        strand_aware=strand_aware,
                        steps_arr=steps_arr,
                        num_required=num_required,
                        method_id=method_id,
                        unlink_input=is_last_method,
                    )

                    n_orp = int(orp_mid.size)
                    if n_orp > 0:
                        _write_orphan_block_to_fh(
                            orphan_fh,
                            chrom,
                            orp_mid,
                            orp_dist,
                            orp_val,
                            orp_strand,
                            orp_rep,
                        )
                        total_orphans += n_orp
                        oc = np.bincount(orp_rep, minlength=num_reps + 1)
                        for ri in range(num_reps):
                            orphan_counts[ri] += int(oc[ri + 1])
                    del orp_mid, orp_val, orp_dist, orp_strand, orp_rep

                    n_grp = int(grp_center.size)
                    if n_grp > 0:
                        total_groups += n_grp
                        for ri in range(num_reps):
                            col = grp_val[:, ri]
                            valid = col[~np.isnan(col)]
                            nv = int(valid.size)
                            if nv > 0:
                                matched_counts[ri] += nv
                                valid.astype(np.float64, copy=False).tofile(rep_val_fhs[ri])

                        grp_med_dist.astype(np.int32, copy=False).tofile(med_dist_fh)
                        if pp_dist_fh is not None:
                            grp_pp_dist.astype(np.int64, copy=False).tofile(pp_dist_fh)

                        bmax = int(grp_nreps.max())
                        if bmax > max_rep_bin:
                            max_rep_bin = bmax
                        bc = np.bincount(grp_nreps)
                        for k in range(2, int(bc.size)):
                            c_val = int(bc[k])
                            if c_val > 0:
                                hist_counts[k] += c_val

                        chrom_grp_path = method_spool / f"chrom_grp_{c_pos}.npz"
                        np.savez(
                            chrom_grp_path,
                            grp_mid=grp_mid,
                            grp_val=grp_val,
                            grp_dist=grp_dist,
                            grp_center=grp_center,
                            grp_nreps=grp_nreps,
                            grp_vsum=grp_vsum,
                            grp_med_dist=grp_med_dist,
                            grp_pp_dist=grp_pp_dist,
                            grp_strand=grp_strand,
                        )
                        chrom_grp_files.append((chrom, chrom_grp_path))

                    del (
                        grp_mid,
                        grp_val,
                        grp_dist,
                        grp_center,
                        grp_nreps,
                        grp_vsum,
                        grp_med_dist,
                        grp_pp_dist,
                        grp_strand,
                    )
            finally:
                if orphan_fh is not None:
                    orphan_fh.close()
                for fh in rep_val_fhs:
                    fh.close()
                if med_dist_fh is not None:
                    med_dist_fh.close()
                if pp_dist_fh is not None:
                    pp_dist_fh.close()

            # Step C: exact genome-wide per-replicate medians (loaded one replicate at a time).
            replicate_medians: dict[int, float] = {}
            for ri, r_id in enumerate(rep_ids):
                r_path = rep_val_paths[ri]
                if matched_counts[ri] == 0:
                    replicate_medians[r_id] = 0.0
                else:
                    buf = np.fromfile(r_path, dtype=np.float64)
                    replicate_medians[r_id] = _median_float_inplace(buf)
                    del buf
                r_path.unlink(missing_ok=True)

            positive_medians = [med for med in replicate_medians.values() if med > 0.0]
            global_median = _median_float(positive_medians)
            scales = _compute_compact_scales(
                rep_ids,
                replicate_medians,
                matched_counts,
                global_median,
                total_groups,
            )

            if total_groups > 0:
                med_dists_arr = np.fromfile(med_dist_path, dtype=np.int32)
                global_median_distance = _median_int32_as_float_inplace(med_dists_arr)
                del med_dists_arr
            else:
                global_median_distance = 0.0
            med_dist_path.unlink(missing_ok=True)

            replicate_count_hist: dict[int, int] = {
                k: 0 for k in range(1, max(2, max_rep_bin + 1))
            }
            replicate_count_hist[1] = total_orphans
            for k, c_val in hist_counts.items():
                replicate_count_hist[k] = replicate_count_hist.get(k, 0) + c_val

            result = RepMatchResult(
                method=m,
                groups=[],
                orphans=[],
                replicate_medians=replicate_medians,
                replicate_files=replicate_files,
                global_median=global_median,
                global_median_distance=global_median_distance,
                replicate_count_hist=replicate_count_hist,
            )
            results.append(result)

            _write_key_compact(
                run_dir / "key.txt",
                rep_ids=rep_ids,
                replicate_files=replicate_files,
                replicate_medians=replicate_medians,
                matched_counts=matched_counts,
                orphan_counts=orphan_counts,
                scales=scales,
                global_median=global_median,
                global_median_distance=global_median_distance,
                total_groups=total_groups,
                total_orphans=total_orphans,
            )

            # Step D (Pass 2): stream summary.<gff|txt> and detail.txt one chromosome
            # at a time using exact genome-wide scales, unlinking each NPZ immediately.
            summary_path = run_dir / f"summary.{summary_ext}"
            detail_path = run_dir / "detail.txt"
            with (
                summary_path.open("w", encoding="utf-8") as summary_fh,
                detail_path.open("w", encoding="utf-8") as detail_fh,
            ):
                if not is_gff:
                    summary_fh.write(
                        "chrom\tmidpoint\tstart\tend\tnormalized_value\tvalue_sum\t"
                        "median_distance\tnum_replicates\tpeakpeak_distance\tstrand\n"
                    )
                detail_fh.write(_detail_header_line(rep_ids))

                for chrom, chrom_grp_path in chrom_grp_files:
                    with np.load(chrom_grp_path) as npz:
                        grp_mid = npz["grp_mid"]
                        grp_val = npz["grp_val"]
                        grp_dist = npz["grp_dist"]
                        grp_center = npz["grp_center"]
                        grp_nreps = npz["grp_nreps"]
                        grp_vsum = npz["grp_vsum"]
                        grp_med_dist = npz["grp_med_dist"]
                        grp_pp_dist = npz["grp_pp_dist"]
                        grp_strand = npz["grp_strand"]

                    _write_summary_block_to_fh(
                        summary_fh,
                        chrom,
                        grp_val,
                        grp_center,
                        grp_nreps,
                        grp_vsum,
                        grp_med_dist,
                        grp_pp_dist,
                        grp_strand,
                        scales,
                        is_gff=is_gff,
                    )
                    _write_detail_block_to_fh(
                        detail_fh,
                        chrom,
                        grp_mid,
                        grp_val,
                        grp_dist,
                        grp_center,
                        grp_nreps,
                        grp_vsum,
                        grp_med_dist,
                        grp_pp_dist,
                        rep_ids,
                        scales,
                    )
                    del (
                        grp_mid,
                        grp_val,
                        grp_dist,
                        grp_center,
                        grp_nreps,
                        grp_vsum,
                        grp_med_dist,
                        grp_pp_dist,
                        grp_strand,
                    )
                    chrom_grp_path.unlink(missing_ok=True)

            if generate_plots:
                if total_groups > 0 and pp_dist_path.exists():
                    pp_all = np.fromfile(pp_dist_path, dtype=np.int64)
                else:
                    pp_all = np.empty(0, dtype=np.int64)
                _generate_repmatch_plots(
                    result,
                    run_dir,
                    plot_format=plot_format,
                    peakpeak_distances=pp_all,
                )
                del pp_all
                pp_dist_path.unlink(missing_ok=True)

    return results


def _process_repmatch_compact(
    files: list[Path],
    replicate_files: dict[int, str],
    *,
    methods: list[str],
    output_dir: str | Path | None,
    base_parent: Path,
    distance: int,
    distance_step: int,
    num_required: int,
    low_limit: int,
    up_limit: int,
    fmt_lower: str,
    summary_ext: str,
    plot_format: str,
    strand_aware: bool,
    generate_plots: bool,
    spool_threshold: int = 10_000_000,
    temp_dir: str | Path | None = None,
    estimated_peaks: int | None = None,
) -> list[RepMatchResult]:
    """Execute end-to-end compact columnar + Numba matching and streaming output."""
    if spool_threshold < 0:
        raise ValueError(f"spool_threshold must be >= 0, got {spool_threshold}")

    if spool_threshold == 0:
        use_spool = True
    else:
        total_est_peaks = (
            estimated_peaks
            if estimated_peaks is not None
            else sum(count_peak_records_fast(p) for p in files)
        )
        use_spool = total_est_peaks >= spool_threshold

    if use_spool:
        return _process_repmatch_spooled(
            files,
            replicate_files,
            methods=methods,
            output_dir=output_dir,
            base_parent=base_parent,
            distance=distance,
            distance_step=distance_step,
            num_required=num_required,
            low_limit=low_limit,
            up_limit=up_limit,
            fmt_lower=fmt_lower,
            summary_ext=summary_ext,
            plot_format=plot_format,
            strand_aware=strand_aware,
            generate_plots=generate_plots,
            temp_dir=temp_dir,
        )

    num_reps = len(files)
    rep_ids = list(range(1, num_reps + 1))

    partitions = _load_compact_replicates(
        files,
        low_limit=low_limit,
        up_limit=up_limit,
        strand_aware=strand_aware,
    )

    results: list[RepMatchResult] = []
    n_methods = len(methods)

    for m_idx, m in enumerate(methods):
        blocks = _match_compact_partitions(
            partitions,
            num_reps=num_reps,
            method=m,
            distance=distance,
            distance_step=distance_step,
            num_required=num_required,
            release_partitions=(m_idx == n_methods - 1),
        )

        # Compute exact per-replicate matched/orphan counts and medians via NumPy.
        total_groups = sum(int(b.grp_center.size) for b in blocks)
        total_orphans = sum(int(b.orp_mid.size) for b in blocks)

        matched_counts = [0] * num_reps
        orphan_counts = [0] * num_reps
        for blk in blocks:
            if blk.grp_val.shape[0] > 0:
                present_counts = np.count_nonzero(~np.isnan(blk.grp_val), axis=0)
                for ri in range(num_reps):
                    matched_counts[ri] += int(present_counts[ri])
            if blk.orp_rep.size > 0:
                oc = np.bincount(blk.orp_rep, minlength=num_reps + 1)
                for ri in range(num_reps):
                    orphan_counts[ri] += int(oc[ri + 1])

        replicate_medians: dict[int, float] = {}
        for ri, r_id in enumerate(rep_ids):
            cnt = matched_counts[ri]
            if cnt == 0:
                replicate_medians[r_id] = 0.0
                continue
            buf = np.empty(cnt, dtype=np.float64)
            pos = 0
            for blk in blocks:
                if blk.grp_val.shape[0] == 0:
                    continue
                col = blk.grp_val[:, ri]
                valid = col[~np.isnan(col)]
                nv = int(valid.size)
                if nv > 0:
                    buf[pos : pos + nv] = valid
                    pos += nv
            replicate_medians[r_id] = _median_float_inplace(buf)
            del buf

        positive_medians = [med for med in replicate_medians.values() if med > 0.0]
        global_median = _median_float(positive_medians)

        scales = _compute_compact_scales(
            rep_ids,
            replicate_medians,
            matched_counts,
            global_median,
            total_groups,
        )

        if total_groups > 0:
            dist_buf = np.empty(total_groups, dtype=np.float64)
            pos = 0
            for blk in blocks:
                gn = int(blk.grp_med_dist.size)
                if gn > 0:
                    dist_buf[pos : pos + gn] = blk.grp_med_dist
                    pos += gn
            global_median_distance = _median_float_inplace(dist_buf)
            del dist_buf
        else:
            global_median_distance = 0.0

        max_rep_bin = max(num_reps, 1)
        for blk in blocks:
            if blk.grp_nreps.size > 0:
                bmax = int(blk.grp_nreps.max())
                if bmax > max_rep_bin:
                    max_rep_bin = bmax
        replicate_count_hist: dict[int, int] = {k: 0 for k in range(1, max(2, max_rep_bin + 1))}
        replicate_count_hist[1] = total_orphans
        for blk in blocks:
            if blk.grp_nreps.size > 0:
                bc = np.bincount(blk.grp_nreps)
                for k in range(2, int(bc.size)):
                    c = int(bc[k])
                    if c > 0:
                        replicate_count_hist[k] = replicate_count_hist.get(k, 0) + c

        result = RepMatchResult(
            method=m,
            groups=[],
            orphans=[],
            replicate_medians=replicate_medians,
            replicate_files=replicate_files,
            global_median=global_median,
            global_median_distance=global_median_distance,
            replicate_count_hist=replicate_count_hist,
        )
        results.append(result)

        if output_dir is None:
            run_dir = base_parent / f"repmatch_output_{m}_d{distance}_s{distance_step}_n{num_required}"
        elif len(methods) > 1:
            run_dir = base_parent / m
        else:
            run_dir = base_parent

        run_dir.mkdir(parents=True, exist_ok=True)
        _write_key_compact(
            run_dir / "key.txt",
            rep_ids=rep_ids,
            replicate_files=replicate_files,
            replicate_medians=replicate_medians,
            matched_counts=matched_counts,
            orphan_counts=orphan_counts,
            scales=scales,
            global_median=global_median,
            global_median_distance=global_median_distance,
            total_groups=total_groups,
            total_orphans=total_orphans,
        )
        _write_summary_compact(blocks, scales, run_dir / f"summary.{summary_ext}", fmt=fmt_lower)
        _write_detail_compact(blocks, rep_ids, scales, run_dir / "detail.txt")
        _write_orphan_compact(blocks, run_dir / "orphan.txt")

        if generate_plots:
            if total_groups > 0:
                pp_all = np.concatenate([b.grp_pp_dist for b in blocks if b.grp_pp_dist.size > 0])
            else:
                pp_all = np.empty(0, dtype=np.int64)
            _generate_repmatch_plots(
                result,
                run_dir,
                plot_format=plot_format,
                peakpeak_distances=pp_all,
            )
            del pp_all

        blocks.clear()

    return results


def process_repmatch_files(
    input_paths: Sequence[str | Path],
    output_dir: str | Path | None = None,
    *,
    method: str = "closest",
    distance: int = 50,
    distance_step: int = 0,
    num_required: int = 2,
    low_limit: int = -1000,
    up_limit: int = 1000,
    fmt: str = "gff",
    plot_format: str = "pdf",
    strand_aware: bool = False,
    generate_plots: bool = True,
    low_memory: bool = False,
    spool_threshold: int = 10_000_000,
    temp_dir: str | Path | None = None,
) -> list[RepMatchResult]:
    """Run multi-replicate matching on replicate peak files or directories.

    Writes ``key.txt``, ``summary.<gff|txt>``, ``detail.txt``, ``orphan.txt``,
    and optional ``histogram.<plot_format>`` / ``combined.<plot_format>`` plots.

    When ``low_memory=True``, runs the compact columnar NumPy + Numba matching
    and streaming serialization pipeline without materializing ``MatchedGroup``
    or ``ReplicatePeak`` Python objects. When estimated total input peaks meet
    or exceed ``spool_threshold`` (or ``spool_threshold == 0``), automatically
    uses two-pass out-of-core chromosome disk spooling inside ``temp_dir`` to
    keep peak RAM ~1 GB while preserving **100% exact genome-wide median
    normalization**.
    """
    fmt_lower = fmt.lower()
    if fmt_lower not in _VALID_FORMATS:
        raise ValueError(f"Unsupported output format {fmt!r}; expected one of {sorted(_VALID_FORMATS)}")

    if method == "all":
        methods = ["closest", "largest"]
    elif method in _VALID_METHODS:
        methods = [method]
    else:
        raise ValueError(
            f"Unsupported method {method!r}; expected 'closest', 'largest', or 'all'"
        )
    if distance < 0:
        raise ValueError(f"distance must be >= 0, got {distance}")
    if distance_step < 0:
        raise ValueError(f"distance_step must be >= 0, got {distance_step}")
    if num_required < 2:
        raise ValueError(f"num_required must be >= 2, got {num_required}")
    if low_limit > up_limit:
        raise ValueError(f"low_limit ({low_limit}) must be <= up_limit ({up_limit})")
    if spool_threshold < 0:
        raise ValueError(f"spool_threshold must be >= 0, got {spool_threshold}")

    files = discover_replicate_files(input_paths)
    replicate_files: dict[int, str] = {
        rep_id: str(file_path) for rep_id, file_path in enumerate(files, start=1)
    }

    # Pre-flight resource estimation and memory safety logging.
    est = estimate_repmatch_resources(
        files,
        low_memory=low_memory,
        method=method,
        spool_threshold=spool_threshold,
    )
    if est.exceeds_safe_ram:
        logger.warning("\n%s", format_resource_report(est))
    elif est.estimated_peaks >= 500_000:
        logger.info("\n%s", format_resource_report(est))

    # Determine base output location when output_dir is not provided.
    if output_dir is None:
        if isinstance(input_paths, (str, Path)) and Path(input_paths).is_dir():
            base_parent = Path(input_paths)
        elif len(input_paths) == 1 and Path(input_paths[0]).is_dir():
            base_parent = Path(input_paths[0])
        else:
            base_parent = files[0].parent
    else:
        base_parent = Path(output_dir)

    summary_ext = "gff" if fmt_lower in {"gff", "gff3"} else "txt"

    if low_memory:
        return _process_repmatch_compact(
            files,
            replicate_files,
            methods=methods,
            output_dir=output_dir,
            base_parent=base_parent,
            distance=distance,
            distance_step=distance_step,
            num_required=num_required,
            low_limit=low_limit,
            up_limit=up_limit,
            fmt_lower=fmt_lower,
            summary_ext=summary_ext,
            plot_format=plot_format,
            strand_aware=strand_aware,
            generate_plots=generate_plots,
            spool_threshold=spool_threshold,
            temp_dir=temp_dir,
            estimated_peaks=est.estimated_peaks,
        )

    replicates: dict[int, list[ReplicatePeak]] = {}
    for rep_id, file_path in enumerate(files, start=1):
        replicates[rep_id] = parse_replicate_file(file_path, replicate_id=rep_id)

    results: list[RepMatchResult] = []

    for m in methods:
        result = match_replicates(
            replicates,
            method=m,
            distance=distance,
            distance_step=distance_step,
            num_required=num_required,
            low_limit=low_limit,
            up_limit=up_limit,
            strand_aware=strand_aware,
            replicate_files=replicate_files,
        )
        results.append(result)

        if output_dir is None:
            run_dir = base_parent / f"repmatch_output_{m}_d{distance}_s{distance_step}_n{num_required}"
        elif len(methods) > 1:
            run_dir = base_parent / m
        else:
            run_dir = base_parent

        run_dir.mkdir(parents=True, exist_ok=True)
        _write_key_file(result, run_dir / "key.txt")
        _write_summary_file(result, run_dir / f"summary.{summary_ext}", fmt=fmt_lower)
        _write_detail_file(result, run_dir / "detail.txt")
        _write_orphan_file(result, run_dir / "orphan.txt")
        if generate_plots:
            _generate_repmatch_plots(result, run_dir, plot_format=plot_format)

    return results

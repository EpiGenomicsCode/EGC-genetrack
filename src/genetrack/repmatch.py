"""Modernized multi-replicate peak matching engine (RepMatch).

Matches ChIP-exo / ChIP-seq peaks across 2 or more biological replicates,
performs median-ratio read count normalization, and writes standardized
summary, detail, orphan, key, and optional diagnostic plot outputs.
"""

from __future__ import annotations

import gzip
import logging
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TextIO

from .models import MatchedGroup, RepMatchResult, ReplicatePeak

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
        pp_dists = [g.peakpeak_distance for g in result.groups]
        if pp_dists:
            bins = min(30, max(1, len(set(pp_dists))))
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
) -> list[RepMatchResult]:
    """Run multi-replicate matching on replicate peak files or directories.

    Writes ``key.txt``, ``summary.<gff|txt>``, ``detail.txt``, ``orphan.txt``,
    and optional ``histogram.<plot_format>`` / ``combined.<plot_format>`` plots.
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

    files = discover_replicate_files(input_paths)
    replicates: dict[int, list[ReplicatePeak]] = {}
    replicate_files: dict[int, str] = {}
    for rep_id, file_path in enumerate(files, start=1):
        replicates[rep_id] = parse_replicate_file(file_path, replicate_id=rep_id)
        replicate_files[rep_id] = str(file_path)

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

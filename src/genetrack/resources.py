"""System memory detection, resource estimation, and user-facing RAM reporting.

Provides lightweight, empirically calibrated pre-flight memory estimators for
GeneTrack, CWPair, and RepMatch so users running mammalian-scale datasets
(including 1M-15M nucleosome calls across 6-10 biological replicates) receive
clear RAM requirements, safety warnings, and actionable workflow tips before
heavy allocations begin.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import gzip
import os
from pathlib import Path
import resource
import sys

__all__ = [
    "ResourceEstimate",
    "detect_system_ram_bytes",
    "get_current_max_rss_mb",
    "count_peak_records_fast",
    "estimate_genetrack_resources",
    "estimate_cwpair_resources",
    "estimate_repmatch_resources",
    "format_resource_report",
]

_BYTES_PER_MB = 1024.0 * 1024.0
_CHUNK_BYTES = 1024 * 1024  # 1 MiB binary chunk scanner
_SAFE_RAM_FRACTION = 0.70

_PEAK_EXTENSIONS = (".gff", ".gff3", ".txt", ".bed")
_EXCLUDED_FILENAMES = {
    "key.txt",
    "detail.txt",
    "orphan.txt",
    "statistics.txt",
}
_EXCLUDED_PREFIXES = ("summary.", "histogram.", "combined.")


@dataclass
class ResourceEstimate:
    """Estimated peak memory and actionable guidance for a pipeline run."""

    tool: str
    input_summary: str
    estimated_peaks: int
    num_replicates: int
    mode_label: str
    estimated_peak_mb: float
    recommended_ram_mb: float
    system_ram_mb: float | None
    exceeds_safe_ram: bool
    warnings: list[str] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)
    estimated_temp_disk_mb: float = 0.0


def detect_system_ram_bytes() -> int | None:
    """Return total physical system RAM in bytes, or ``None`` if unavailable.

    Uses POSIX ``os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")``
    with a safe ``/proc/meminfo`` fallback on Linux, never raising.
    """
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if isinstance(page_size, int) and isinstance(phys_pages, int):
            total = page_size * phys_pages
            if total > 0:
                return total
    except (AttributeError, OSError, ValueError, TypeError):
        pass

    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            with meminfo.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            kib = int(parts[1])
                            if kib > 0:
                                return kib * 1024
    except (OSError, ValueError):
        pass

    return None


def get_current_max_rss_mb() -> float:
    """Return process peak resident set size (max RSS) in MiB."""
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def _is_gzip_file(path: Path) -> bool:
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _is_numeric_bytes(tok: bytes) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _is_non_data_peak_line(raw: bytes) -> bool:
    """Return True if ``raw`` is blank, a comment, a track/browser directive, or a header."""
    stripped = raw.strip()
    if not stripped or stripped.startswith(b"#"):
        return True
    low = stripped[:8].lower()
    if low.startswith((b"track ", b"browser ")):
        return True
    cols = stripped.split(b"\t") if b"\t" in stripped else stripped.split()
    ncols = len(cols)
    if ncols < 4:
        return True
    if ncols >= 9:
        # GFF/GFF3: start and end are columns 3 and 4
        return not (_is_numeric_bytes(cols[3]) and _is_numeric_bytes(cols[4]))
    if ncols == 5 and cols[1] in (b"+", b"-", b"."):
        # GeneTrack 5-col TXT: chrom, strand, start, end, value
        return not (_is_numeric_bytes(cols[2]) and _is_numeric_bytes(cols[3]))
    # BED / cwpair TXT / 4-col TXT: start and end are columns 1 and 2
    return not (_is_numeric_bytes(cols[1]) and _is_numeric_bytes(cols[2]))


def count_peak_records_fast(path: str | Path) -> int:
    """Quickly count peak records in a plain-text or ``.gz`` peak file.

    On plain-text files, scans 1 MiB binary chunks counting ``\\n`` bytes and
    subtracting comment, blank, and leading header lines. On ``.gz`` files,
    streams decompressed lines without loading the file into memory.
    """
    file_path = Path(path)

    if _is_gzip_file(file_path):
        count = 0
        checked_header = False
        with gzip.open(file_path, "rb") as fh:
            for raw in fh:
                stripped = raw.strip()
                if not stripped or stripped.startswith(b"#"):
                    continue
                if not checked_header:
                    if _is_non_data_peak_line(stripped):
                        continue
                    checked_header = True
                count += 1
        return count

    with file_path.open("rb") as fh:
        # Advance past leading comments, blank lines, and text headers.
        first_data_line: bytes | None = None
        while True:
            line = fh.readline()
            if not line:
                return 0
            if not _is_non_data_peak_line(line):
                first_data_line = line
                break

        assert first_data_line is not None
        total_nl = 1 if first_data_line.endswith(b"\n") else 0
        comment_nl = 0
        blank_nl = 0
        prev_tail = first_data_line[-2:]
        ends_with_nl = first_data_line.endswith(b"\n")

        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break

            # Boundary checks between previous chunk and current chunk.
            if prev_tail.endswith(b"\n"):
                if chunk.startswith(b"#"):
                    comment_nl += 1
                elif chunk.startswith(b"\n") or chunk.startswith(b"\r\n"):
                    blank_nl += 1
            elif prev_tail.endswith(b"\n\r") and chunk.startswith(b"\n"):
                blank_nl += 1

            total_nl += chunk.count(b"\n")
            comment_nl += chunk.count(b"\n#")
            blank_nl += chunk.count(b"\n\n") + chunk.count(b"\n\r\n")

            if len(chunk) >= 2:
                prev_tail = chunk[-2:]
            else:
                prev_tail = (prev_tail + chunk)[-2:]
            ends_with_nl = chunk.endswith(b"\n")

        # Treat a final non-newline-terminated line as if terminated by '\n'
        # so total_lines - comment_nl - blank_nl stays exact in all edge cases.
        total_lines = total_nl + (0 if ends_with_nl else 1)
        return max(0, total_lines - comment_nl - blank_nl)


def _normalize_input_paths(
    input_paths: Sequence[str | Path] | str | Path,
    *,
    peak_files_only: bool = False,
    prefer_s_prefix: bool = False,
) -> list[Path]:
    if isinstance(input_paths, (str, Path)):
        raw_paths = [Path(input_paths)]
    else:
        raw_paths = [Path(p) for p in input_paths]

    resolved: list[Path] = []
    for p in raw_paths:
        if p.is_dir():
            candidates: list[Path] = []
            for child in sorted(p.iterdir(), key=lambda f: f.name):
                if not child.is_file() or child.name.startswith("."):
                    continue
                lower = child.name.lower()
                if lower.endswith((".bai", ".csi", ".crai")):
                    continue
                if peak_files_only:
                    if lower in _EXCLUDED_FILENAMES or lower.startswith(_EXCLUDED_PREFIXES):
                        continue
                    if "output" in lower:
                        continue
                    base = lower[:-3] if lower.endswith(".gz") else lower
                    if not any(base.endswith(ext) for ext in _PEAK_EXTENSIONS):
                        continue
                candidates.append(child)
            if prefer_s_prefix:
                s_files = [f for f in candidates if f.name.startswith("S_")]
                resolved.extend(s_files if len(s_files) >= 2 else candidates)
            else:
                resolved.extend(candidates)
        else:
            resolved.append(p)
    return resolved


def _resolve_system_ram_mb(system_ram_bytes: int | None) -> float | None:
    ram_bytes = detect_system_ram_bytes() if system_ram_bytes is None else system_ram_bytes
    if ram_bytes is None or ram_bytes <= 0:
        return None
    return float(ram_bytes) / _BYTES_PER_MB


def _format_mb(mb: float) -> str:
    if mb >= 1024.0:
        return f"{mb:,.0f} MB ({mb / 1024.0:.2f} GB)"
    return f"{mb:,.0f} MB"


def _format_size_bytes(n_bytes: int) -> str:
    mb = n_bytes / _BYTES_PER_MB
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GB"
    if mb >= 1.0:
        return f"{mb:.1f} MB"
    return f"{n_bytes / 1024.0:.1f} KB"


def estimate_genetrack_resources(
    input_paths: Sequence[str | Path] | str | Path,
    *,
    streaming: bool = True,
    system_ram_bytes: int | None = None,
) -> ResourceEstimate:
    """Estimate peak RAM and recommendations for a GeneTrack peak-calling run."""
    files = _normalize_input_paths(input_paths, peak_files_only=False)
    total_bytes = 0
    max_file_est_positions = 0
    total_est_peaks = 0

    for p in files:
        try:
            size = p.stat().st_size if p.exists() else 0
        except OSError:
            size = 0
        total_bytes += size
        lower = p.name.lower()
        if lower.endswith((".bam", ".cram")):
            # BAM/CRAM: ~35 bytes/read compressed; ~1 unique coord per ~4 reads; ~1 peak per ~6 coords
            est_reads = max(0, size // 35)
            est_pos = max(0, est_reads // 4)
            est_peaks = max(0, est_pos // 6)
        elif lower.endswith(".gz"):
            # Compressed scIDX/BED/GFF/SAM (~10 bytes/line compressed)
            est_pos = max(0, size // 12)
            est_peaks = max(0, est_pos // 6)
        else:
            # Plain-text scIDX/IDX/BED/GFF/SAM (~32 bytes/line)
            est_pos = max(0, size // 32)
            est_peaks = max(0, est_pos // 6)

        if est_pos > max_file_est_positions:
            max_file_est_positions = est_pos
        total_est_peaks += est_peaks

    # Largest single chromosome typically holds ~8-12% of a mammalian genome
    # (or up to 100% for single-chromosome / small inputs).
    if max_file_est_positions <= 250_000:
        largest_chrom_pos = max_file_est_positions
    else:
        largest_chrom_pos = max(250_000, int(max_file_est_positions * 0.12))

    baseline_mb = 180.0
    if streaming:
        # Per-chromosome compacted int64 arrays (~32 B/unique pos) + bounded
        # 16M-bp smoothing window (~128 MB cap for dense mammalian chr1).
        chrom_array_mb = (largest_chrom_pos * 32.0) / _BYTES_PER_MB
        window_mb = min(128.0, (largest_chrom_pos * 16.0) / _BYTES_PER_MB)
        estimated_peak_mb = baseline_mb + chrom_array_mb + window_mb
        mode_label = "streaming (bounded-window)"
    else:
        # Materializes all CalledPeak objects across the genome (~260 B/peak)
        # plus per-chromosome coordinate/count arrays.
        chrom_array_mb = (largest_chrom_pos * 32.0) / _BYTES_PER_MB
        peaks_mb = (total_est_peaks * 260.0) / _BYTES_PER_MB
        estimated_peak_mb = baseline_mb + chrom_array_mb + peaks_mb
        mode_label = "in-memory (Python CalledPeak objects)"

    recommended_ram_mb = estimated_peak_mb * 1.4
    sys_ram_mb = _resolve_system_ram_mb(system_ram_bytes)
    exceeds_safe = (
        sys_ram_mb is not None and estimated_peak_mb > _SAFE_RAM_FRACTION * sys_ram_mb
    ) or (not streaming and total_est_peaks >= 2_000_000)

    warnings: list[str] = []
    tips: list[str] = []

    if not streaming and total_est_peaks >= 1_000_000:
        warnings.append(
            f"In-memory peak calling on ~{total_est_peaks:,} estimated peaks requires "
            f"~{_format_mb(estimated_peak_mb)}; streaming mode keeps RAM bounded per chromosome."
        )
        tips.append("Use streaming output (stream_peaks_file / CLI default) to avoid materializing all peaks in RAM.")

    if sys_ram_mb is not None and estimated_peak_mb > _SAFE_RAM_FRACTION * sys_ram_mb:
        warnings.append(
            f"Estimated peak RAM ({_format_mb(estimated_peak_mb)}) exceeds 70% of detected "
            f"system RAM ({_format_mb(sys_ram_mb)})."
        )
        tips.append(
            "Restrict to one chromosome per job with '-c <chrom>' or raise '-F/--filter' to discard low-signal background peaks."
        )

    if total_est_peaks >= 2_000_000:
        tips.append("Increase '-F/--filter' upstream to reduce downstream CWPair and RepMatch peak counts.")

    input_summary = f"{len(files)} file(s), {_format_size_bytes(total_bytes)} total"
    return ResourceEstimate(
        tool="genetrack",
        input_summary=input_summary,
        estimated_peaks=total_est_peaks,
        num_replicates=len(files),
        mode_label=mode_label,
        estimated_peak_mb=round(estimated_peak_mb, 1),
        recommended_ram_mb=round(recommended_ram_mb, 1),
        system_ram_mb=round(sys_ram_mb, 1) if sys_ram_mb is not None else None,
        exceeds_safe_ram=exceeds_safe,
        warnings=warnings,
        tips=tips,
    )


def estimate_cwpair_resources(
    input_paths: Sequence[str | Path] | str | Path,
    *,
    method: str = "mode",
    sort_score: str = "none",
    low_memory: bool = True,
    system_ram_bytes: int | None = None,
) -> ResourceEstimate:
    """Estimate peak RAM and recommendations for a CWPair peak-pairing run."""
    files = _normalize_input_paths(input_paths, peak_files_only=True)
    counts = [count_peak_records_fast(p) for p in files]
    total_peaks = sum(counts)
    max_file_peaks = max(counts, default=0)

    # CWPair processes one input file at a time; ~0.5 pairs per strand peak.
    est_pairs = max_file_peaks // 2
    baseline_mb = 160.0
    sort_active = str(sort_score).lower() != "none"

    if low_memory:
        # Compact columnar arrays (~24 B/peak + ~32 B/pair + ~24 B/pair if score-sorted)
        per_pair_bytes = 56.0 if sort_active else 32.0
        working_bytes = max_file_peaks * 24.0 + est_pairs * per_pair_bytes
        estimated_peak_mb = baseline_mb + (working_bytes / _BYTES_PER_MB)
        mode_label = "low-memory (compact columnar)"
    else:
        # Boxed CalledPeak (~320 B) + PeakPair (~240 B) Python objects
        working_bytes = max_file_peaks * 320.0 + est_pairs * 240.0
        estimated_peak_mb = baseline_mb + (working_bytes / _BYTES_PER_MB)
        mode_label = "standard (Python objects)"

    recommended_ram_mb = estimated_peak_mb * 1.4
    sys_ram_mb = _resolve_system_ram_mb(system_ram_bytes)
    exceeds_safe = (
        sys_ram_mb is not None and estimated_peak_mb > _SAFE_RAM_FRACTION * sys_ram_mb
    ) or (not low_memory and max_file_peaks >= 2_000_000)

    warnings: list[str] = []
    tips: list[str] = []

    if not low_memory and max_file_peaks >= 1_000_000:
        compact_mb = baseline_mb + (max_file_peaks * 24.0 + est_pairs * 32.0) / _BYTES_PER_MB
        warnings.append(
            f"Standard Python-object mode on {max_file_peaks:,} strand peaks requires "
            f"~{_format_mb(estimated_peak_mb)} (vs ~{_format_mb(compact_mb)} with --low-memory)."
        )
        tips.append("Enable '--low-memory' for compact columnar CWPair processing.")

    if sys_ram_mb is not None and estimated_peak_mb > _SAFE_RAM_FRACTION * sys_ram_mb:
        warnings.append(
            f"Estimated peak RAM ({_format_mb(estimated_peak_mb)}) exceeds 70% of detected "
            f"system RAM ({_format_mb(sys_ram_mb)})."
        )
        tips.append(
            "Filter weak strand peaks upstream with 'genetrack -F' or in CWPair with '-f/-F'."
        )

    if sort_active and max_file_peaks >= 2_000_000:
        tips.append("Use '--sort-score none' to stream chromosomes directly without global score sorting.")

    if method == "all" and max_file_peaks >= 2_000_000:
        tips.append("Run a single pairing method (e.g., '-m mode') instead of '-m all' to cut runtime.")

    input_summary = (
        f"{len(files)} file(s), {total_peaks:,} total strand peaks "
        f"(max {max_file_peaks:,}/file)"
    )
    return ResourceEstimate(
        tool="cwpair",
        input_summary=input_summary,
        estimated_peaks=total_peaks,
        num_replicates=len(files),
        mode_label=mode_label,
        estimated_peak_mb=round(estimated_peak_mb, 1),
        recommended_ram_mb=round(recommended_ram_mb, 1),
        system_ram_mb=round(sys_ram_mb, 1) if sys_ram_mb is not None else None,
        exceeds_safe_ram=exceeds_safe,
        warnings=warnings,
        tips=tips,
    )


def estimate_repmatch_resources(
    input_paths: Sequence[str | Path] | str | Path,
    *,
    low_memory: bool | None = None,
    method: str = "closest",
    spool_threshold: int = 10_000_000,
    system_ram_bytes: int | None = None,
) -> ResourceEstimate:
    """Estimate peak RAM, temp disk spool, and recommendations for a RepMatch cohort.

    Explicitly models three execution tiers:
    - Two-pass disk-spooled ``--low-memory`` mode (``total_peaks >= spool_threshold``):
      largest-chromosome working set (~12% of total peaks) + single-replicate
      genome-wide median buffer (``est_groups * 8 B``) + ~180 MB baseline, while
      preserving **100% exact genome-wide median normalization**.
    - In-memory compact ``--low-memory`` mode (~24 B/input peak + ~(24 * R + 32) B/matched
      group + ~180 MB baseline).
    - Full Python-object mode (~320 B/input peak + ~(160 * R + 400) B/group +
      ~180 MB baseline).

    When ``low_memory is None``, treats mode as ``"auto"``, activating compact
    mode at ``>= 1,000,000`` total input peaks and disk spooling at
    ``>= spool_threshold`` total input peaks.
    """
    if spool_threshold < 0:
        raise ValueError(f"spool_threshold must be >= 0, got {spool_threshold}")

    files = _normalize_input_paths(
        input_paths,
        peak_files_only=True,
        prefer_s_prefix=True,
    )
    counts = [count_peak_records_fast(p) for p in files]
    num_reps = len(files)
    total_peaks = sum(counts)

    # Conservative upper estimate of matched groups: ~total_peaks / R when R >= 2.
    est_groups = (total_peaks // num_reps) if num_reps >= 2 else 0

    if low_memory is None:
        effective_low_memory = total_peaks >= 1_000_000
    elif low_memory:
        effective_low_memory = True
    else:
        effective_low_memory = False

    use_spool = effective_low_memory and (
        spool_threshold == 0 or total_peaks >= spool_threshold
    )

    if low_memory is None:
        if use_spool:
            mode_label = "auto -> low-memory + disk-spooled (genome-wide medians)"
        elif effective_low_memory:
            mode_label = "auto -> low-memory (compact NumPy/Numba)"
        else:
            mode_label = "auto -> standard (Python objects)"
    elif low_memory:
        if use_spool:
            mode_label = "low-memory + disk-spooled (genome-wide medians)"
        else:
            mode_label = "low-memory (compact NumPy/Numba)"
    else:
        mode_label = "standard (Python objects)"

    baseline_mb = 180.0
    compact_bytes = total_peaks * 24.0 + est_groups * (24.0 * num_reps + 32.0)
    compact_peak_mb = baseline_mb + (compact_bytes / _BYTES_PER_MB)

    # Largest single chromosome working set (~12% of a mammalian genome, floor 250k)
    # plus a single-replicate genome-wide float64 median buffer (est_groups * 8 B).
    if total_peaks <= 250_000:
        largest_chrom_peaks = total_peaks
    else:
        largest_chrom_peaks = max(250_000, int(total_peaks * 0.12))
    largest_chrom_groups = (largest_chrom_peaks // num_reps) if num_reps >= 2 else 0
    spooled_working_bytes = (
        largest_chrom_peaks * 24.0
        + largest_chrom_groups * (24.0 * num_reps + 32.0)
        + est_groups * 8.0
    )
    spooled_peak_mb = baseline_mb + (spooled_working_bytes / _BYTES_PER_MB)

    full_bytes = total_peaks * 320.0 + est_groups * (160.0 * num_reps + 400.0)
    full_peak_mb = baseline_mb + (full_bytes / _BYTES_PER_MB)

    if use_spool:
        estimated_peak_mb = spooled_peak_mb
        # Temp disk spool: input binary records (25 B/peak) + per-chrom matched
        # group NPZ ((20*R + 33) B/group) + genome-wide median value buffers
        # (8 B/peak + 12 B/group). Single-method runs unlink per-chrom input
        # spools progressively as matched groups are written.
        input_spool_bytes = total_peaks * 25.0
        group_spool_bytes = est_groups * (20.0 * num_reps + 33.0)
        median_spool_bytes = total_peaks * 8.0 + est_groups * 12.0
        if method == "all":
            temp_disk_bytes = input_spool_bytes + group_spool_bytes + median_spool_bytes
        else:
            temp_disk_bytes = (
                max(input_spool_bytes, group_spool_bytes)
                + 0.12 * min(input_spool_bytes, group_spool_bytes)
                + median_spool_bytes
            )
        estimated_temp_disk_mb = temp_disk_bytes / _BYTES_PER_MB
    elif effective_low_memory:
        estimated_peak_mb = compact_peak_mb
        estimated_temp_disk_mb = 0.0
    else:
        estimated_peak_mb = full_peak_mb
        estimated_temp_disk_mb = 0.0

    recommended_ram_mb = estimated_peak_mb * 1.5
    sys_ram_mb = _resolve_system_ram_mb(system_ram_bytes)

    exceeds_safe = (
        sys_ram_mb is not None and estimated_peak_mb > _SAFE_RAM_FRACTION * sys_ram_mb
    ) or (low_memory is False and total_peaks >= 2_000_000)

    warnings: list[str] = []
    tips: list[str] = []

    if not effective_low_memory and total_peaks >= 1_000_000:
        low_mem_alt_mb = (
            spooled_peak_mb
            if (spool_threshold == 0 or total_peaks >= spool_threshold)
            else compact_peak_mb
        )
        warnings.append(
            f"Full Python-object mode for {total_peaks:,} peaks across {num_reps} replicates "
            f"requires ~{_format_mb(full_peak_mb)} RAM (vs ~{_format_mb(low_mem_alt_mb)} in --low-memory mode)."
        )
        tips.append(
            "Enable '--low-memory' to switch to compact NumPy/Numba matching "
            "(with automatic two-pass chromosome disk spooling on large cohorts to keep "
            "peak RAM ~1 GB while preserving unbiased genome-wide median normalization)."
        )

    if sys_ram_mb is not None and estimated_peak_mb > _SAFE_RAM_FRACTION * sys_ram_mb:
        warnings.append(
            f"Estimated peak RAM ({_format_mb(estimated_peak_mb)}) exceeds 70% of detected "
            f"system RAM ({_format_mb(sys_ram_mb)}); job is at high risk of OOM."
        )
    elif sys_ram_mb is not None and recommended_ram_mb > _SAFE_RAM_FRACTION * sys_ram_mb:
        warnings.append(
            f"Recommended RAM ({_format_mb(recommended_ram_mb)}, including allocator headroom) "
            f"exceeds 70% of detected system RAM ({_format_mb(sys_ram_mb)}) for this "
            f"{total_peaks:,}-peak ({num_reps}-replicate) cohort."
        )

    if use_spool and total_peaks > 0:
        scratch_rec_mb = estimated_temp_disk_mb * 1.25
        tips.append(
            f"RepMatch automatically uses two-pass chromosome disk spooling to keep peak RAM ~1 GB "
            f"while preserving unbiased genome-wide median normalization; point '--temp-dir' or "
            f"$TMPDIR to fast local scratch storage with at least {_format_mb(scratch_rec_mb)} free."
        )
    elif total_peaks >= 10_000_000:
        tips.append(
            "Use '--low-memory' with '--temp-dir' / $TMPDIR on fast scratch storage so RepMatch "
            "automatically uses two-pass chromosome disk spooling (~1 GB peak RAM) while "
            "preserving unbiased genome-wide median normalization."
        )

    if total_peaks >= 1_000_000:
        tips.append(
            "Filter low-signal peaks upstream ('genetrack -F' or 'cwpair -f/-F') to shrink "
            "cohort size and runtime."
        )
    if method == "all" and total_peaks >= 1_000_000:
        if use_spool:
            tips.append(
                "Using '-m all' runs two spooled passes over the temporary chromosome files; "
                "run a single method ('-m closest' or '-m largest') to cut runtime and temp disk usage."
            )
        else:
            tips.append(
                "Using '-m all' keeps input arrays in memory across both 'closest' and 'largest' passes; "
                "run a single method ('-m closest' or '-m largest') to minimize peak RAM."
            )
    if total_peaks >= 1_000_000 and effective_low_memory:
        tips.append("Pass '--no-plots' on large runs to skip matplotlib memory and rendering overhead.")

    avg_per_rep = (total_peaks // num_reps) if num_reps > 0 else 0
    input_summary = (
        f"{num_reps} replicates, {total_peaks:,} total peaks (~{avg_per_rep:,}/rep)"
    )
    return ResourceEstimate(
        tool="repmatch",
        input_summary=input_summary,
        estimated_peaks=total_peaks,
        num_replicates=num_reps,
        mode_label=mode_label,
        estimated_peak_mb=round(estimated_peak_mb, 1),
        recommended_ram_mb=round(recommended_ram_mb, 1),
        system_ram_mb=round(sys_ram_mb, 1) if sys_ram_mb is not None else None,
        exceeds_safe_ram=exceeds_safe,
        warnings=warnings,
        tips=tips,
        estimated_temp_disk_mb=round(estimated_temp_disk_mb, 1),
    )


def format_resource_report(est: ResourceEstimate) -> str:
    """Format a ``ResourceEstimate`` as a concise multi-line report for CLI or logs."""
    lines = [
        f"Resource Estimate [{est.tool}] ({est.mode_label})",
        f"  Input: {est.input_summary}",
        f"  Estimated peaks: {est.estimated_peaks:,}",
        f"  Estimated peak RAM: {_format_mb(est.estimated_peak_mb)} "
        f"(recommended: {_format_mb(est.recommended_ram_mb)})",
    ]
    if est.estimated_temp_disk_mb > 0.0:
        lines.append(f"  Estimated temp disk spool: {_format_mb(est.estimated_temp_disk_mb)}")
    if est.system_ram_mb is not None:
        status = "EXCEEDS SAFE THRESHOLD (>70% RAM)" if est.exceeds_safe_ram else "within safe RAM threshold"
        lines.append(f"  System RAM: {_format_mb(est.system_ram_mb)} [{status}]")
    else:
        status = "WARNING: high memory workload" if est.exceeds_safe_ram else "system RAM undetected"
        lines.append(f"  System RAM: unknown [{status}]")

    for warn in est.warnings:
        lines.append(f"  WARNING: {warn}")
    for tip in est.tips:
        lines.append(f"  Tip: {tip}")

    return "\n".join(lines)

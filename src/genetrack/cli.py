"""Command-line interfaces for GeneTrack, CWPair, RepMatch, and unified workflows.

Provides both standalone backward-compatible entry points:
- ``genetrack``
- ``cwpair``
- ``repmatch``
- ``gff2repmatch``

and a unified subcommand CLI:
- ``egc-genetrack`` (``call``, ``pair``, ``repmatch``, ``bam2idx``, ``gff2repmatch``, ``pipeline``)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

from .caller import stream_peaks_file
from .convert import convert_genetrack_to_repmatch_gff
from .cwpair import process_cwpair_file, write_cwpair_statistics
from .io import iter_reads_chromosomes, write_scidx
from .models import RepMatchResult
from .repmatch import process_repmatch_files
from .resources import (
    ResourceEstimate,
    detect_system_ram_bytes,
    estimate_cwpair_resources,
    estimate_genetrack_resources,
    estimate_repmatch_resources,
    format_resource_report,
    get_current_max_rss_mb,
)

logger = logging.getLogger("genetrack")


def _configure_logging(verbose: bool = False, quiet: bool = False) -> None:
    level = logging.INFO
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.ERROR
    logging.basicConfig(
        format="%(levelname)s:%(message)s",
        level=level,
        force=True,
    )


def _log_peak_rss(verbose: bool) -> None:
    if verbose:
        logger.info("Peak process RSS: %.1f MB", get_current_max_rss_mb())


def _repmatch_counts(res: RepMatchResult) -> tuple[int, int]:
    """Return exact (matched_groups, orphans) counts even when low_memory=True."""
    n_groups = (
        len(res.groups)
        if res.groups
        else sum(v for k, v in res.replicate_count_hist.items() if k >= 2)
    )
    n_orphans = (
        len(res.orphans)
        if res.orphans
        else res.replicate_count_hist.get(1, 0)
    )
    return n_groups, n_orphans


def _expand_input_files(
    paths: Sequence[str],
    *,
    allowed_suffixes: tuple[str, ...] | None = None,
) -> list[Path]:
    """Expand positional file/directory arguments into concrete file paths."""
    resolved: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if not child.is_file() or child.name.startswith("."):
                    continue
                if child.name.endswith(".bai") or child.name.endswith(".csi") or child.name.endswith(".crai"):
                    continue
                if allowed_suffixes is not None:
                    lower = child.name.lower()
                    if not any(lower.endswith(sfx) for sfx in allowed_suffixes):
                        continue
                resolved.append(child)
        else:
            resolved.append(p)
    return resolved


# ---------------------------------------------------------------------------
# 1. genetrack CLI
# ---------------------------------------------------------------------------


def _add_genetrack_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input_paths",
        nargs="+",
        help="Input BAM/CRAM/SAM, scIDX/IDX, GFF, or BED file(s) or directory(ies).",
    )
    parser.add_argument(
        "-s",
        "--sigma",
        type=float,
        default=5.0,
        help="Gaussian smoothing sigma in bp (default: 5).",
    )
    parser.add_argument(
        "-e",
        "--exclusion",
        type=int,
        default=20,
        help="Exclusion zone width around each peak in bp (default: 20).",
    )
    parser.add_argument(
        "-u",
        "--up-width",
        type=int,
        default=0,
        help="Upstream peak width in bp (default: exclusion // 2).",
    )
    parser.add_argument(
        "-d",
        "--down-width",
        type=int,
        default=0,
        help="Downstream peak width in bp (default: exclusion // 2).",
    )
    parser.add_argument(
        "-F",
        "--filter",
        dest="min_reads",
        type=float,
        default=1.0,
        help="Absolute read filter; keeps peaks with read count strictly greater than value (default: 1).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Explicit output file path (single input) or output directory (multiple inputs).",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=["gff", "bed", "narrowpeak", "txt"],
        default="gff",
        help="Output peak format (default: gff).",
    )
    parser.add_argument(
        "--bedgraph",
        action="store_true",
        help="Also write strand-specific bedGraph tracks.",
    )
    parser.add_argument(
        "--read-mode",
        choices=["read1", "read2", "all", "midpoint", "midpoint-stranded"],
        default="read1",
        help="BAM tag extraction mode (default: read1 — 5' end of Read 1 for PE or all reads for SE).",
    )
    parser.add_argument(
        "--midpoint-stranded",
        action="store_true",
        help="In midpoint mode, preserve Read 1 strand instead of emitting unstranded (forward-channel) fragment midpoints.",
    )
    parser.add_argument(
        "--min-mapq",
        type=int,
        default=0,
        help="Minimum BAM mapping quality (default: 0).",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Include BAM reads flagged as PCR/optical duplicates (0x400).",
    )
    parser.add_argument(
        "--proper-pair",
        action="store_true",
        help="Require BAM proper pair flag (0x2).",
    )
    parser.add_argument(
        "--min-insert",
        type=int,
        default=None,
        help="Minimum paired-end insert size (|TLEN|).",
    )
    parser.add_argument(
        "--max-insert",
        type=int,
        default=None,
        help="Maximum paired-end insert size (|TLEN|).",
    )
    parser.add_argument(
        "--shift",
        type=int,
        default=0,
        help="Strand-aware tag coordinate shift in bp (+shift on '+', -shift on '-').",
    )
    parser.add_argument(
        "-c",
        "--chrom",
        default=None,
        help="Restrict processing to a single chromosome/contig.",
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=1,
        help="Number of threads for BAM decompression and per-chromosome peak calling (default: 1).",
    )
    parser.add_argument(
        "--export-idx",
        default=None,
        help="Optional path to also export extracted reads as a 1-based scIDX file (single input).",
    )
    parser.add_argument(
        "--legacy-exclusion",
        action="store_true",
        help="Rank exclusion candidates by raw read sum before smoothed height (legacy v2 tie order).",
    )
    parser.add_argument(
        "--normalize-kernel",
        action="store_true",
        help="Normalize the discrete Gaussian kernel to sum to 1.0 (useful for sub-bp sigma < 1).",
    )
    parser.add_argument(
        "--strand-symmetric-ties",
        action="store_true",
        help="Break exclusion coordinate ties toward larger coordinates on '-' strand for exact reverse-complement symmetry.",
    )
    parser.add_argument(
        "--stats",
        dest="compute_stats",
        action="store_true",
        help="Compute Poisson p-values and genome-wide Benjamini-Hochberg q-values per called peak.",
    )
    parser.add_argument(
        "--control",
        dest="control_path",
        default=None,
        help="Optional control/input BAM/IDX/GFF/BED file for local background lambda estimation (enables --stats).",
    )
    parser.add_argument(
        "--max-qvalue",
        type=float,
        default=None,
        help="Optional BH q-value threshold (e.g. 0.01) to filter called peaks (enables --stats).",
    )
    parser.add_argument(
        "--estimate-resources",
        action="store_true",
        help="Print estimated peak RAM and sizing guidance for the inputs and exit 0 without calling peaks.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress non-error messages.")


def _run_genetrack_args(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose, args.quiet)
    files = _expand_input_files(args.input_paths)
    if not files:
        logger.error("No input files found.")
        return 1

    if args.estimate_resources:
        est = estimate_genetrack_resources(files, streaming=True)
        print(format_resource_report(est))
        return 0

    if args.export_idx and len(files) > 1:
        raise ValueError("--export-idx can only be used with a single input file.")

    out_arg = Path(args.output) if args.output else None
    for fpath in files:
        target_output: Path | None = None
        if out_arg is not None:
            if len(files) == 1 and not out_arg.is_dir():
                target_output = out_arg
            else:
                out_arg.mkdir(parents=True, exist_ok=True)
                ext = "narrowPeak" if args.fmt == "narrowpeak" else args.fmt
                target_output = out_arg / f"{fpath.stem}.{ext}"

        out_path, n_peaks = stream_peaks_file(
            fpath,
            output_path=target_output,
            sigma=args.sigma,
            exclusion=args.exclusion,
            up_width=args.up_width,
            down_width=args.down_width,
            min_reads=args.min_reads,
            fmt=args.fmt,
            write_bedgraph=args.bedgraph,
            export_idx=args.export_idx,
            legacy_exclusion=args.legacy_exclusion,
            midpoint_stranded=args.midpoint_stranded,
            normalize_kernel=args.normalize_kernel,
            strand_symmetric_ties=args.strand_symmetric_ties,
            compute_stats=args.compute_stats,
            control_path=args.control_path,
            max_qvalue=args.max_qvalue,
            threads=args.threads,
            read_mode=args.read_mode,
            min_mapq=args.min_mapq,
            filter_duplicates=not args.keep_duplicates,
            proper_pair=args.proper_pair,
            min_insert=args.min_insert,
            max_insert=args.max_insert,
            shift=args.shift,
            chrom=args.chrom,
        )
        logger.info("Wrote %d peaks to %s", n_peaks, out_path)
    _log_peak_rss(args.verbose)
    return 0


def genetrack_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="genetrack",
        description="Modernized GeneTrack Gaussian peak caller supporting direct BAM, scIDX/IDX, GFF, and BED inputs.",
    )
    _add_genetrack_args(parser)
    args = parser.parse_args(argv)
    return _run_genetrack_args(args)


# ---------------------------------------------------------------------------
# 2. cwpair CLI
# ---------------------------------------------------------------------------


def _add_cwpair_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input_paths",
        nargs="+",
        help="Input GeneTrack GFF, BED, or 5-col TXT peak file(s) or directory(ies) (plain or .gz).",
    )
    parser.add_argument(
        "-m",
        "--method",
        choices=["mode", "closest", "largest", "optimal", "all"],
        default="mode",
        help="Watson-Crick matching method (default: mode).",
    )
    parser.add_argument(
        "-u",
        "--up-distance",
        type=int,
        default=50,
        help="Max distance upstream of Watson peak for Crick pair (default: 50).",
    )
    parser.add_argument(
        "-d",
        "--down-distance",
        type=int,
        default=100,
        help="Max distance downstream of Watson peak for Crick pair (default: 100).",
    )
    parser.add_argument(
        "-b",
        "--binsize",
        type=int,
        default=1,
        help="Histogram bin width for mode calculation and plots (default: 1, no binning).",
    )
    parser.add_argument(
        "-F",
        "--threshold",
        "--absolute-threshold",
        dest="absolute_threshold",
        type=float,
        default=0.0,
        help="Absolute read filter (>=1.0) or relative fraction (<1.0); default 0 (no filtering).",
    )
    parser.add_argument(
        "-f",
        "--rel-threshold",
        dest="rel_threshold",
        type=float,
        default=None,
        help="Relative filter as percentage (e.g. 5 -> 5%% of 95th percentile) or fraction (<1.0).",
    )
    parser.add_argument(
        "-p",
        "--plot-format",
        choices=["png", "pdf", "svg"],
        default="pdf",
        help="Output plot format (default: pdf).",
    )
    parser.add_argument(
        "-o",
        "--format",
        dest="fmt",
        choices=["gff", "txt"],
        default="gff",
        help="Simple summary output format (default: gff).",
    )
    parser.add_argument(
        "-c",
        "--sort-chromosome",
        choices=["asc", "desc", "none"],
        default="asc",
        help="Sort output by natural chromosome order (default: asc).",
    )
    parser.add_argument(
        "-s",
        "--sort-score",
        choices=["asc", "desc", "none"],
        default="none",
        help="Sort output by combined score (default: none).",
    )
    parser.add_argument("-z", "--gzip", action="store_true", help="Gzip-compress output tables.")
    parser.add_argument("--output-dir", default=None, help="Explicit output directory.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib plots.")
    parser.add_argument(
        "--weighted-mode",
        action="store_true",
        help="Weight candidate C-W distance mode histogram bins by min(watson_val, crick_val).",
    )
    parser.add_argument(
        "--unbiased-midpoint",
        action="store_true",
        help="Use round-half-to-even for odd-distance pair midpoints (eliminates -0.5 bp floor bias).",
    )
    parser.add_argument(
        "--strict-gff3",
        action="store_true",
        help="Emit ##gff-version 3 header and 1-bp closed intervals (start == end == midpoint) in GFF output.",
    )
    parser.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use compact columnar NumPy/Numba streaming backend (default: enabled; disable with --no-low-memory).",
    )
    parser.add_argument(
        "--estimate-resources",
        action="store_true",
        help="Print estimated peak RAM and sizing guidance for the inputs and exit 0 without pairing peaks.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress non-error messages.")


def _resolve_cwpair_threshold(abs_val: float, rel_val: float | None) -> float:
    if rel_val is not None:
        if rel_val <= 0:
            return 0.0
        # Legacy `-f 5` meant 5% of 95th percentile (0.05); values already in (0, 1) stay fractional.
        return rel_val / 100.0 if rel_val >= 1.0 else rel_val
    return abs_val


def _run_cwpair_args(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose, args.quiet)
    files = _expand_input_files(args.input_paths)
    if not files:
        logger.error("No input peak files found.")
        return 1

    if args.estimate_resources:
        est = estimate_cwpair_resources(
            files,
            method=args.method,
            sort_score=args.sort_score,
            low_memory=args.low_memory,
        )
        print(format_resource_report(est))
        return 0

    threshold = _resolve_cwpair_threshold(args.absolute_threshold, args.rel_threshold)
    all_stats: list[dict] = []
    for fpath in files:
        stats = process_cwpair_file(
            fpath,
            output_dir=args.output_dir,
            method=args.method,
            up_distance=args.up_distance,
            down_distance=args.down_distance,
            binsize=args.binsize,
            threshold=threshold,
            fmt=args.fmt,
            plot_format=args.plot_format,
            sort_chrom=args.sort_chromosome,
            sort_score=args.sort_score,
            gzip_output=args.gzip,
            generate_plots=not args.no_plots,
            low_memory=args.low_memory,
            strict_gff3=args.strict_gff3,
            weighted_mode=args.weighted_mode,
            unbiased_midpoint=args.unbiased_midpoint,
        )
        all_stats.extend(stats)
    if len(files) > 1:
        write_cwpair_statistics(all_stats)
    _log_peak_rss(args.verbose)
    return 0


def cwpair_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cwpair",
        description="Modernized CWPair Watson/Crick strand peak-pairing tool.",
    )
    _add_cwpair_args(parser)
    args = parser.parse_args(argv)
    return _run_cwpair_args(args)


# ---------------------------------------------------------------------------
# 3. repmatch CLI
# ---------------------------------------------------------------------------


def _add_repmatch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input_paths",
        nargs="+",
        help="Two or more replicate peak files (CWPair or GeneTrack GFF/TXT/BED) or directory(ies).",
    )
    parser.add_argument(
        "-m",
        "--method",
        choices=["closest", "largest", "all"],
        default="closest",
        help="Replicate matching method (default: closest).",
    )
    parser.add_argument(
        "-d",
        "--distance",
        type=int,
        default=50,
        help="Maximum distance (bp) between peaks across replicates (default: 50).",
    )
    parser.add_argument(
        "-s",
        "--step",
        dest="distance_step",
        type=int,
        default=0,
        help="Iterative distance step size (bp); 0 disables stepping (default: 0).",
    )
    parser.add_argument(
        "-r",
        "--replicates",
        dest="num_required",
        type=int,
        default=2,
        help="Minimum number of replicates required to form a matched group (default: 2).",
    )
    parser.add_argument(
        "-l",
        "--low-limit",
        type=int,
        default=-1000,
        help="Lower limit for c-w distance filter (default: -1000, no filter).",
    )
    parser.add_argument(
        "-u",
        "--up-limit",
        type=int,
        default=1000,
        help="Upper limit for c-w distance filter (default: 1000, no filter).",
    )
    parser.add_argument(
        "-p",
        "--plot-format",
        choices=["png", "pdf", "svg"],
        default="pdf",
        help="Output histogram plot format (default: pdf).",
    )
    parser.add_argument(
        "-o",
        "--format",
        dest="fmt",
        choices=["gff", "txt"],
        default="gff",
        help="Summary output format (default: gff).",
    )
    parser.add_argument("--output-dir", default=None, help="Explicit output directory.")
    parser.add_argument(
        "--strand-aware",
        action="store_true",
        help="Match peaks only within the same strand (useful for direct GeneTrack GFF inputs).",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib histograms.")
    parser.add_argument(
        "--normalization",
        choices=["legacy", "deseq", "shared"],
        default="legacy",
        help="Cross-replicate count normalization strategy (default: legacy; options: legacy, deseq, shared).",
    )
    parser.add_argument(
        "--order-independent",
        action="store_true",
        help="Use global pooled value-descending seeding so replicate matching is invariant to CLI file order.",
    )
    parser.add_argument(
        "--max-span",
        type=int,
        default=None,
        help="Maximum genomic span (max_mid - min_mid, in bp) allowed for a matched group to prevent single-linkage chaining.",
    )
    parser.add_argument(
        "--missing-as-zero",
        action="store_true",
        help="Compute group normalized_value median across all R replicates treating absent replicates as 0.0.",
    )
    parser.add_argument(
        "--estimate-fdr",
        action="store_true",
        help="Estimate empirical spatial-coincidence FDR via a shifted-coordinate null matching pass.",
    )
    parser.add_argument(
        "--fdr-shift",
        type=int,
        default=500,
        help="Coordinate shift (bp) per replicate for --estimate-fdr null pass (default: 500).",
    )
    parser.add_argument(
        "--strict-gff3",
        action="store_true",
        help="Emit ##gff-version 3 header and 1-bp closed intervals (start == end == midpoint) in GFF output.",
    )
    parser.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use compact columnar NumPy/Numba matching & streaming writers "
            "(with automatic two-pass chromosome disk spooling at >= 10,000,000 total peaks). "
            "Auto-enables at >= 1,000,000 total input peaks unless --no-low-memory is set."
        ),
    )
    parser.add_argument(
        "--temp-dir",
        default=None,
        help=(
            "Directory for temporary two-pass chromosome disk spool files on large cohorts "
            "(>= 10,000,000 total peaks; defaults to $TMPDIR / system temp directory)."
        ),
    )
    parser.add_argument(
        "--estimate-resources",
        action="store_true",
        help="Print estimated peak RAM and sizing guidance for the inputs and exit 0 without matching replicates.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress non-error messages.")


def _run_repmatch_args(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose, args.quiet)
    if args.num_required < 2:
        raise ValueError("Number of required replicates (-r) must be at least 2.")

    for raw in args.input_paths:
        if not Path(raw).exists():
            raise FileNotFoundError(f"Input path does not exist: {raw}")

    if args.estimate_resources:
        est = estimate_repmatch_resources(
            args.input_paths,
            low_memory=args.low_memory,
            method=args.method,
        )
        print(format_resource_report(est))
        return 0

    if args.low_memory is None:
        est = estimate_repmatch_resources(
            args.input_paths,
            low_memory=None,
            method=args.method,
        )
        effective_low_memory = est.estimated_peaks >= 1_000_000
        if effective_low_memory:
            logger.info(
                "Auto-enabling --low-memory for RepMatch (%d total input peaks >= 1,000,000).",
                est.estimated_peaks,
            )
    else:
        effective_low_memory = bool(args.low_memory)

    results = process_repmatch_files(
        args.input_paths,
        output_dir=args.output_dir,
        method=args.method,
        distance=args.distance,
        distance_step=args.distance_step,
        num_required=args.num_required,
        low_limit=args.low_limit,
        up_limit=args.up_limit,
        fmt=args.fmt,
        plot_format=args.plot_format,
        strand_aware=args.strand_aware,
        generate_plots=not args.no_plots,
        low_memory=effective_low_memory,
        temp_dir=args.temp_dir,
        strict_gff3=args.strict_gff3,
        normalization=args.normalization,
        order_independent=args.order_independent,
        max_span=args.max_span,
        missing_as_zero=args.missing_as_zero,
        estimate_fdr=args.estimate_fdr,
        fdr_shift_bp=args.fdr_shift,
    )
    for res in results:
        n_groups, n_orphans = _repmatch_counts(res)
        if res.empirical_fdr is not None:
            logger.info(
                "RepMatch (%s): %d matched groups, %d orphans (null_shifted=%s, empirical_fdr=%.4f)",
                res.method,
                n_groups,
                n_orphans,
                res.null_shifted_groups,
                res.empirical_fdr,
            )
        else:
            logger.info(
                "RepMatch (%s): %d matched groups, %d orphans",
                res.method,
                n_groups,
                n_orphans,
            )
    _log_peak_rss(args.verbose)
    return 0


def repmatch_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="repmatch",
        description="Modernized RepMatch multi-replicate peak and peak-pair matcher.",
    )
    _add_repmatch_args(parser)
    args = parser.parse_args(argv)
    return _run_repmatch_args(args)


# ---------------------------------------------------------------------------
# 4. gff2repmatch CLI (replaces convert_Genetrack-GFF_to_RepMatch-GFF.pl)
# ---------------------------------------------------------------------------


def _add_gff2repmatch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input_gff", help="Input GeneTrack GFF file (plain or .gz).")
    parser.add_argument(
        "fragment_size",
        type=int,
        help="Fragment size / cw_distance value (bp) to assign in output GFF.",
    )
    parser.add_argument("output_gff", help="Output RepMatch-compatible GFF file.")
    parser.add_argument(
        "--recenter",
        action="store_true",
        help="Recenter peak interval to 1-bp midpoint (start=center, end=center+1).",
    )
    parser.add_argument(
        "--shift-strands",
        action="store_true",
        help="Shift '+' peaks by +fragment_size//2 and '-' peaks by -fragment_size//2 and recenter.",
    )
    parser.add_argument(
        "--strict-gff3",
        action="store_true",
        help="Emit ##gff-version 3 header and 1-bp closed intervals (end == start) when recentering/shifting.",
    )


def _run_gff2repmatch_args(args: argparse.Namespace) -> int:
    count = convert_genetrack_to_repmatch_gff(
        args.input_gff,
        args.output_gff,
        fragment_size=args.fragment_size,
        shift_strands=args.shift_strands,
        recenter_to_midpoint=args.recenter,
        strict_gff3=args.strict_gff3,
    )
    logger.info("Converted %d peaks -> %s", count, args.output_gff)
    return 0


def gff2repmatch_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gff2repmatch",
        description="Convert GeneTrack GFF to RepMatch-compatible GFF (modern Python replacement for convert_Genetrack-GFF_to_RepMatch-GFF.pl).",
    )
    _add_gff2repmatch_args(parser)
    args = parser.parse_args(argv)
    return _run_gff2repmatch_args(args)


# ---------------------------------------------------------------------------
# 5. Unified egc-genetrack CLI (call, pair, repmatch, bam2idx, gff2repmatch, pipeline)
# ---------------------------------------------------------------------------


def _run_bam2idx_args(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose, args.quiet)
    chrom_iter = iter_reads_chromosomes(
        args.input_bam,
        read_mode=args.read_mode,
        midpoint_stranded=args.midpoint_stranded,
        min_mapq=args.min_mapq,
        filter_duplicates=not args.keep_duplicates,
        proper_pair=args.proper_pair,
        min_insert=args.min_insert,
        max_insert=args.max_insert,
        shift=args.shift,
        chrom=args.chrom,
        threads=args.threads,
    )
    out = write_scidx(chrom_iter, args.output_idx, include_header=not args.no_header)
    logger.info("Wrote scIDX to %s", out)
    _log_peak_rss(args.verbose)
    return 0


def _build_pipeline_resource_estimates(
    files: list[Path],
    args: argparse.Namespace,
) -> list[ResourceEstimate]:
    """Build Stage 1 (and projected Stage 2/3) resource estimates for pipeline --estimate-resources."""
    estimates: list[ResourceEstimate] = []
    gt_est = estimate_genetrack_resources(files, streaming=True)
    estimates.append(gt_est)

    sys_ram_bytes = detect_system_ram_bytes()
    sys_ram_mb = (
        round(float(sys_ram_bytes) / (1024.0 * 1024.0), 1)
        if sys_ram_bytes is not None and sys_ram_bytes > 0
        else None
    )
    bytes_per_mb = 1024.0 * 1024.0

    per_file_peaks = [
        estimate_genetrack_resources([f], streaming=True).estimated_peaks
        for f in files
    ]
    max_file_peaks = max(per_file_peaks, default=0)
    total_gt_peaks = sum(per_file_peaks)

    if not args.skip_cwpair:
        cw_low_mem = True if args.low_memory is None else bool(args.low_memory)
        est_pairs = max_file_peaks // 2
        if cw_low_mem:
            cw_peak_mb = 160.0 + (max_file_peaks * 24.0 + est_pairs * 32.0) / bytes_per_mb
            cw_mode = "projected low-memory (compact columnar)"
        else:
            cw_peak_mb = 160.0 + (max_file_peaks * 320.0 + est_pairs * 240.0) / bytes_per_mb
            cw_mode = "projected standard (Python objects)"
        cw_exceeds = (
            sys_ram_mb is not None and cw_peak_mb > 0.70 * sys_ram_mb
        ) or (not cw_low_mem and max_file_peaks >= 2_000_000)
        estimates.append(
            ResourceEstimate(
                tool="cwpair",
                input_summary=(
                    f"{len(files)} file(s), ~{total_gt_peaks:,} projected strand peaks "
                    f"(max ~{max_file_peaks:,}/file)"
                ),
                estimated_peaks=total_gt_peaks,
                num_replicates=len(files),
                mode_label=cw_mode,
                estimated_peak_mb=round(cw_peak_mb, 1),
                recommended_ram_mb=round(cw_peak_mb * 1.4, 1),
                system_ram_mb=sys_ram_mb,
                exceeds_safe_ram=cw_exceeds,
            )
        )

    if not args.skip_repmatch and len(files) >= 2:
        num_reps = len(files)
        rm_total_peaks = (total_gt_peaks // 2) if not args.skip_cwpair else total_gt_peaks
        est_groups = rm_total_peaks // num_reps
        if args.low_memory is None:
            rm_low_mem = rm_total_peaks >= 1_000_000
        elif args.low_memory:
            rm_low_mem = True
        else:
            rm_low_mem = False

        rm_use_spool = rm_low_mem and rm_total_peaks >= 10_000_000
        if args.low_memory is None:
            if rm_use_spool:
                rm_mode = "projected auto -> low-memory + disk-spooled (genome-wide medians)"
            elif rm_low_mem:
                rm_mode = "projected auto -> low-memory (compact NumPy/Numba)"
            else:
                rm_mode = "projected auto -> standard (Python objects)"
        elif args.low_memory:
            if rm_use_spool:
                rm_mode = "projected low-memory + disk-spooled (genome-wide medians)"
            else:
                rm_mode = "projected low-memory (compact NumPy/Numba)"
        else:
            rm_mode = "projected standard (Python objects)"

        rm_temp_disk_mb = 0.0
        rm_tips: list[str] = []
        if rm_use_spool:
            largest_chrom_peaks = max(250_000, int(rm_total_peaks * 0.12))
            largest_chrom_groups = largest_chrom_peaks // num_reps
            rm_peak_mb = 180.0 + (
                largest_chrom_peaks * 24.0
                + largest_chrom_groups * (24.0 * num_reps + 32.0)
                + est_groups * 8.0
            ) / bytes_per_mb
            input_spool_bytes = rm_total_peaks * 25.0
            group_spool_bytes = est_groups * (20.0 * num_reps + 33.0)
            median_spool_bytes = rm_total_peaks * 8.0 + est_groups * 12.0
            if args.repmatch_method == "all":
                temp_disk_bytes = input_spool_bytes + group_spool_bytes + median_spool_bytes
            else:
                temp_disk_bytes = (
                    max(input_spool_bytes, group_spool_bytes)
                    + 0.12 * min(input_spool_bytes, group_spool_bytes)
                    + median_spool_bytes
                )
            rm_temp_disk_mb = temp_disk_bytes / bytes_per_mb
            rm_tips.append(
                "RepMatch automatically uses two-pass chromosome disk spooling to keep peak RAM ~1 GB "
                "while preserving unbiased genome-wide median normalization; point '--temp-dir' / "
                "'--repmatch-temp-dir' or $TMPDIR to fast local scratch storage."
            )
        elif rm_low_mem:
            rm_peak_mb = 180.0 + (rm_total_peaks * 24.0 + est_groups * (24.0 * num_reps + 32.0)) / bytes_per_mb
        else:
            rm_peak_mb = 180.0 + (rm_total_peaks * 320.0 + est_groups * (160.0 * num_reps + 400.0)) / bytes_per_mb

        rm_exceeds = (
            sys_ram_mb is not None and rm_peak_mb > 0.70 * sys_ram_mb
        ) or (args.low_memory is False and rm_total_peaks >= 2_000_000)
        avg_per_rep = rm_total_peaks // num_reps
        estimates.append(
            ResourceEstimate(
                tool="repmatch",
                input_summary=f"{num_reps} replicates, ~{rm_total_peaks:,} projected peaks (~{avg_per_rep:,}/rep)",
                estimated_peaks=rm_total_peaks,
                num_replicates=num_reps,
                mode_label=rm_mode,
                estimated_peak_mb=round(rm_peak_mb, 1),
                recommended_ram_mb=round(rm_peak_mb * 1.5, 1),
                system_ram_mb=sys_ram_mb,
                exceeds_safe_ram=rm_exceeds,
                tips=rm_tips,
                estimated_temp_disk_mb=round(rm_temp_disk_mb, 1),
            )
        )

    return estimates


def _run_pipeline_args(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose, args.quiet)
    files = _expand_input_files(args.inputs)
    if not files:
        logger.error("No input files provided to pipeline.")
        return 1

    if args.estimate_resources:
        reports = [
            format_resource_report(est)
            for est in _build_pipeline_resource_estimates(files, args)
        ]
        print("\n\n".join(reports))
        return 0

    if not args.output_dir:
        raise ValueError("--output-dir (-o) is required unless --estimate-resources is specified.")

    out_root = Path(args.output_dir)
    gt_dir = out_root / "genetrack"
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: GeneTrack peak calling directly from BAM/IDX/GFF/BED (bounded-RAM streaming)
    gt_gffs: list[Path] = []
    for fpath in files:
        stem = fpath.name
        for sfx in (".bam", ".cram", ".sam", ".scidx", ".idx", ".gff3", ".gff", ".bed", ".gz"):
            if stem.lower().endswith(sfx):
                stem = stem[: -len(sfx)]
        gt_out = gt_dir / f"{stem}_genetrack.gff"
        out_path, n_peaks = stream_peaks_file(
            fpath,
            output_path=gt_out,
            sigma=args.sigma,
            exclusion=args.exclusion,
            up_width=args.up_width,
            down_width=args.down_width,
            min_reads=args.min_reads,
            fmt="gff",
            write_bedgraph=args.bedgraph,
            legacy_exclusion=args.legacy_exclusion,
            midpoint_stranded=args.midpoint_stranded,
            normalize_kernel=args.normalize_kernel,
            strand_symmetric_ties=args.strand_symmetric_ties,
            compute_stats=args.compute_stats,
            control_path=args.control_path,
            max_qvalue=args.max_qvalue,
            threads=args.threads,
            read_mode=args.read_mode,
            min_mapq=args.min_mapq,
            filter_duplicates=not args.keep_duplicates,
            proper_pair=args.proper_pair,
            min_insert=args.min_insert,
            max_insert=args.max_insert,
            shift=args.shift,
            chrom=args.chrom,
        )
        logger.info("Stage 1 [genetrack] %s -> %d peaks (%s)", fpath.name, n_peaks, out_path)
        gt_gffs.append(out_path)

    # Stage 2: Optional CWPair peak pairing
    repmatch_inputs: list[Path] = gt_gffs
    cwpair_low_memory = True if args.low_memory is None else bool(args.low_memory)
    if not args.skip_cwpair:
        cw_dir = out_root / "cwpair"
        cw_dir.mkdir(parents=True, exist_ok=True)
        cw_summaries: list[Path] = []
        all_stats: list[dict] = []
        for gff_path in gt_gffs:
            stats = process_cwpair_file(
                gff_path,
                output_dir=cw_dir,
                method=args.cwpair_method,
                up_distance=args.cwpair_up,
                down_distance=args.cwpair_down,
                binsize=args.cwpair_binsize,
                threshold=args.cwpair_threshold,
                fmt="gff",
                plot_format=args.plot_format,
                generate_plots=not args.no_plots,
                low_memory=cwpair_low_memory,
                strict_gff3=args.strict_gff3,
                weighted_mode=args.cwpair_weighted_mode,
                unbiased_midpoint=args.cwpair_unbiased_midpoint,
            )
            all_stats.extend(stats)
            if stats:
                cw_summaries.append(Path(stats[0]["summary_file"]))
        if len(gt_gffs) > 1:
            write_cwpair_statistics(all_stats)
        repmatch_inputs = cw_summaries
        logger.info("Stage 2 [cwpair] produced %d paired summary file(s)", len(cw_summaries))

    # Stage 3: Optional RepMatch (automatically runs when >= 2 replicates and not skipped)
    if not args.skip_repmatch and len(repmatch_inputs) >= 2:
        rm_dir = out_root / "repmatch"
        rm_dir.mkdir(parents=True, exist_ok=True)
        num_req = min(args.repmatch_replicates, len(repmatch_inputs))

        if args.low_memory is None:
            rm_est = estimate_repmatch_resources(
                repmatch_inputs,
                low_memory=None,
                method=args.repmatch_method,
            )
            rm_low_memory = rm_est.estimated_peaks >= 1_000_000
            if rm_low_memory:
                logger.info(
                    "Auto-enabling --low-memory for Stage 3 [repmatch] (%d total input peaks >= 1,000,000).",
                    rm_est.estimated_peaks,
                )
        else:
            rm_low_memory = bool(args.low_memory)

        results = process_repmatch_files(
            repmatch_inputs,
            output_dir=rm_dir,
            method=args.repmatch_method,
            distance=args.repmatch_distance,
            distance_step=args.repmatch_step,
            num_required=num_req,
            low_limit=args.repmatch_low_limit,
            up_limit=args.repmatch_up_limit,
            fmt="gff",
            plot_format=args.plot_format,
            strand_aware=args.strand_aware,
            generate_plots=not args.no_plots,
            low_memory=rm_low_memory,
            temp_dir=args.repmatch_temp_dir,
            strict_gff3=args.strict_gff3,
            normalization=args.repmatch_normalization,
            order_independent=args.repmatch_order_independent,
            max_span=args.repmatch_max_span,
            missing_as_zero=args.repmatch_missing_as_zero,
            estimate_fdr=args.repmatch_estimate_fdr,
            fdr_shift_bp=args.repmatch_fdr_shift,
        )
        for res in results:
            n_groups, n_orphans = _repmatch_counts(res)
            if res.empirical_fdr is not None:
                logger.info(
                    "Stage 3 [repmatch %s]: %d matched groups, %d orphans (null_shifted=%s, empirical_fdr=%.4f) -> %s",
                    res.method,
                    n_groups,
                    n_orphans,
                    res.null_shifted_groups,
                    res.empirical_fdr,
                    rm_dir,
                )
            else:
                logger.info(
                    "Stage 3 [repmatch %s]: %d matched groups, %d orphans -> %s",
                    res.method,
                    n_groups,
                    n_orphans,
                    rm_dir,
                )
    elif not args.skip_repmatch and len(repmatch_inputs) < 2:
        logger.info("Skipping Stage 3 [repmatch]: fewer than 2 input replicates provided.")

    _log_peak_rss(args.verbose)
    return 0


def suite_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="egc-genetrack",
        description="Unified CLI for modernized GeneTrack, CWPair, and RepMatch workflows.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # call
    p_call = sub.add_parser("call", help="Run GeneTrack Gaussian peak calling directly from BAM/IDX/GFF/BED.")
    _add_genetrack_args(p_call)
    p_call.set_defaults(func=_run_genetrack_args)

    # pair
    p_pair = sub.add_parser("pair", help="Run CWPair Watson/Crick strand peak pairing.")
    _add_cwpair_args(p_pair)
    p_pair.set_defaults(func=_run_cwpair_args)

    # repmatch
    p_rep = sub.add_parser("repmatch", help="Run RepMatch multi-replicate peak matching.")
    _add_repmatch_args(p_rep)
    p_rep.set_defaults(func=_run_repmatch_args)

    # bam2idx
    p_b2i = sub.add_parser("bam2idx", help="Convert BAM/CRAM/SAM to 1-based strand-specific scIDX.")
    p_b2i.add_argument("input_bam", help="Input BAM/CRAM/SAM file.")
    p_b2i.add_argument("output_idx", help="Output scIDX/IDX file.")
    p_b2i.add_argument(
        "--read-mode",
        choices=["read1", "read2", "all", "midpoint", "midpoint-stranded"],
        default="read1",
        help="BAM tag extraction mode (default: read1).",
    )
    p_b2i.add_argument(
        "--midpoint-stranded",
        action="store_true",
        help="In midpoint mode, preserve Read 1 strand instead of emitting unstranded fragment midpoints.",
    )
    p_b2i.add_argument("--min-mapq", type=int, default=0, help="Minimum MAPQ (default: 0).")
    p_b2i.add_argument("--keep-duplicates", action="store_true", help="Include duplicate reads (0x400).")
    p_b2i.add_argument("--proper-pair", action="store_true", help="Require proper pair flag (0x2).")
    p_b2i.add_argument("--min-insert", type=int, default=None, help="Minimum |TLEN|.")
    p_b2i.add_argument("--max-insert", type=int, default=None, help="Maximum |TLEN|.")
    p_b2i.add_argument("--shift", type=int, default=0, help="Strand-aware tag shift in bp.")
    p_b2i.add_argument("-c", "--chrom", default=None, help="Single chromosome/contig filter.")
    p_b2i.add_argument("-t", "--threads", type=int, default=1, help="Decompression threads.")
    p_b2i.add_argument("--no-header", action="store_true", help="Omit scIDX header row.")
    p_b2i.add_argument("-v", "--verbose", action="store_true")
    p_b2i.add_argument("-q", "--quiet", action="store_true")
    p_b2i.set_defaults(func=_run_bam2idx_args)

    # gff2repmatch
    p_conv = sub.add_parser("gff2repmatch", help="Convert GeneTrack GFF to RepMatch GFF.")
    _add_gff2repmatch_args(p_conv)
    p_conv.set_defaults(func=_run_gff2repmatch_args)

    # pipeline
    p_pipe = sub.add_parser(
        "pipeline",
        help="End-to-end BAM/IDX -> GeneTrack -> optional CWPair -> optional RepMatch workflow.",
    )
    p_pipe.add_argument("inputs", nargs="+", help="One or more replicate BAM/IDX/GFF/BED files.")
    p_pipe.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Root output directory (required unless --estimate-resources is specified).",
    )
    # GeneTrack options
    p_pipe.add_argument("-s", "--sigma", type=float, default=5.0)
    p_pipe.add_argument("-e", "--exclusion", type=int, default=20)
    p_pipe.add_argument("-u", "--up-width", type=int, default=0)
    p_pipe.add_argument("-d", "--down-width", type=int, default=0)
    p_pipe.add_argument("-F", "--filter", dest="min_reads", type=float, default=1.0)
    p_pipe.add_argument(
        "--read-mode",
        choices=["read1", "read2", "all", "midpoint", "midpoint-stranded"],
        default="read1",
    )
    p_pipe.add_argument("--midpoint-stranded", action="store_true")
    p_pipe.add_argument("--min-mapq", type=int, default=0)
    p_pipe.add_argument("--keep-duplicates", action="store_true")
    p_pipe.add_argument("--proper-pair", action="store_true")
    p_pipe.add_argument("--min-insert", type=int, default=None)
    p_pipe.add_argument("--max-insert", type=int, default=None)
    p_pipe.add_argument("--shift", type=int, default=0)
    p_pipe.add_argument("-c", "--chrom", default=None)
    p_pipe.add_argument("-t", "--threads", type=int, default=1)
    p_pipe.add_argument("--bedgraph", action="store_true")
    p_pipe.add_argument("--legacy-exclusion", action="store_true")
    p_pipe.add_argument("--normalize-kernel", action="store_true")
    p_pipe.add_argument("--strand-symmetric-ties", action="store_true")
    p_pipe.add_argument("--stats", dest="compute_stats", action="store_true")
    p_pipe.add_argument("--control", dest="control_path", default=None)
    p_pipe.add_argument("--max-qvalue", type=float, default=None)
    # CWPair options
    p_pipe.add_argument("--skip-cwpair", action="store_true", help="Pass GeneTrack peaks directly to RepMatch.")
    p_pipe.add_argument("--cwpair-method", choices=["mode", "closest", "largest", "optimal"], default="mode")
    p_pipe.add_argument("--cwpair-up", type=int, default=50)
    p_pipe.add_argument("--cwpair-down", type=int, default=100)
    p_pipe.add_argument("--cwpair-binsize", type=int, default=1)
    p_pipe.add_argument("--cwpair-threshold", type=float, default=0.0)
    p_pipe.add_argument("--cwpair-weighted-mode", action="store_true")
    p_pipe.add_argument("--cwpair-unbiased-midpoint", action="store_true")
    # RepMatch options
    p_pipe.add_argument("--skip-repmatch", action="store_true", help="Stop after GeneTrack/CWPair.")
    p_pipe.add_argument("--repmatch-method", choices=["closest", "largest", "all"], default="closest")
    p_pipe.add_argument("--repmatch-distance", type=int, default=50)
    p_pipe.add_argument("--repmatch-step", type=int, default=0)
    p_pipe.add_argument("--repmatch-replicates", type=int, default=2)
    p_pipe.add_argument("--repmatch-low-limit", type=int, default=-1000)
    p_pipe.add_argument("--repmatch-up-limit", type=int, default=1000)
    p_pipe.add_argument(
        "--repmatch-normalization",
        choices=["legacy", "deseq", "shared"],
        default="legacy",
    )
    p_pipe.add_argument("--repmatch-order-independent", action="store_true")
    p_pipe.add_argument("--repmatch-max-span", type=int, default=None)
    p_pipe.add_argument("--repmatch-missing-as-zero", action="store_true")
    p_pipe.add_argument("--repmatch-estimate-fdr", action="store_true")
    p_pipe.add_argument("--repmatch-fdr-shift", type=int, default=500)
    p_pipe.add_argument(
        "--repmatch-temp-dir",
        "--temp-dir",
        dest="repmatch_temp_dir",
        default=None,
        help=(
            "Directory for RepMatch temporary two-pass chromosome disk spool files on large cohorts "
            "(>= 10,000,000 total peaks; defaults to $TMPDIR / system temp directory)."
        ),
    )
    p_pipe.add_argument("--strand-aware", action="store_true")
    # Shared output options
    p_pipe.add_argument("--strict-gff3", action="store_true")
    p_pipe.add_argument("-p", "--plot-format", choices=["png", "pdf", "svg"], default="pdf")
    p_pipe.add_argument("--no-plots", action="store_true")
    p_pipe.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Control compact low-memory backends across CWPair (default: enabled) and RepMatch "
            "(auto-enables at >= 1,000,000 total peaks unless --no-low-memory is set)."
        ),
    )
    p_pipe.add_argument(
        "--estimate-resources",
        action="store_true",
        help="Print estimated peak RAM for pipeline stages and exit 0 without running computation.",
    )
    p_pipe.add_argument("-v", "--verbose", action="store_true")
    p_pipe.add_argument("-q", "--quiet", action="store_true")
    p_pipe.set_defaults(func=_run_pipeline_args)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(suite_main())

"""Modernized GeneTrack, CWPair, and RepMatch suite for high-resolution genomics."""

from .caller import (
    build_gaussian_kernel,
    call_peaks_chromosome,
    call_peaks_file,
    stream_peaks_file,
)
from .convert import convert_genetrack_to_repmatch_gff
from .cwpair import (
    compute_perc95,
    pair_peaks,
    parse_peak_file,
    process_cwpair_file,
    write_cwpair_statistics,
)
from .io import (
    PeakStreamWriter,
    ScIdxStreamWriter,
    iter_bam_chromosomes,
    iter_reads_chromosomes,
    natural_chrom_key,
    read_called_peaks,
    read_replicate_peaks,
    write_called_peaks,
    write_scidx,
)
from .models import (
    CalledPeak,
    ChromosomeReads,
    CWPairResult,
    MatchedGroup,
    PeakPair,
    RepMatchResult,
    ReplicatePeak,
)
from .repmatch import (
    discover_replicate_files,
    match_replicates,
    parse_replicate_file,
    process_repmatch_files,
)
from .resources import (
    ResourceEstimate,
    count_peak_records_fast,
    detect_system_ram_bytes,
    estimate_cwpair_resources,
    estimate_genetrack_resources,
    estimate_repmatch_resources,
    format_resource_report,
    get_current_max_rss_mb,
)

__version__ = "3.0.0"

__all__ = [
    "__version__",
    # Shared models
    "ChromosomeReads",
    "CalledPeak",
    "PeakPair",
    "CWPairResult",
    "ReplicatePeak",
    "MatchedGroup",
    "RepMatchResult",
    # I/O
    "natural_chrom_key",
    "iter_bam_chromosomes",
    "iter_reads_chromosomes",
    "PeakStreamWriter",
    "ScIdxStreamWriter",
    "write_scidx",
    "read_called_peaks",
    "write_called_peaks",
    "read_replicate_peaks",
    # GeneTrack peak calling
    "build_gaussian_kernel",
    "call_peaks_chromosome",
    "call_peaks_file",
    "stream_peaks_file",
    # CWPair peak pairing
    "compute_perc95",
    "parse_peak_file",
    "pair_peaks",
    "process_cwpair_file",
    "write_cwpair_statistics",
    # RepMatch replicate matching
    "discover_replicate_files",
    "parse_replicate_file",
    "match_replicates",
    "process_repmatch_files",
    # Resource estimation & memory profiling
    "ResourceEstimate",
    "detect_system_ram_bytes",
    "get_current_max_rss_mb",
    "count_peak_records_fast",
    "estimate_genetrack_resources",
    "estimate_cwpair_resources",
    "estimate_repmatch_resources",
    "format_resource_report",
    # Conversion
    "convert_genetrack_to_repmatch_gff",
]

"""Comprehensive tests for vectorized GeneTrack peak calling (`genetrack.caller`)."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pytest

from genetrack.caller import (
    _call_peaks_strand,
    build_gaussian_kernel,
    call_peaks_chromosome,
    call_peaks_file,
)
from genetrack.io import read_called_peaks, write_scidx
from genetrack.models import ChromosomeReads


def _samtools() -> str:
    found = shutil.which("samtools") or "/opt/homebrew/bin/samtools"
    if not Path(found).is_file():
        pytest.skip("samtools binary not available")
    return found


def _make_bam_from_sam(sam_text: str, out_bam: Path) -> Path:
    samtools = _samtools()
    sam_path = out_bam.with_suffix(".sam")
    sam_path.write_text(sam_text, encoding="utf-8")
    tmp_bam = out_bam.with_suffix(".unsorted.bam")
    subprocess.run([samtools, "view", "-bS", "-o", str(tmp_bam), str(sam_path)], check=True)
    subprocess.run([samtools, "sort", "-o", str(out_bam), str(tmp_bam)], check=True)
    tmp_bam.unlink()
    subprocess.run([samtools, "quickcheck", str(out_bam)], check=True)
    return out_bam


# ---------------------------------------------------------------------------
# Analytical Gaussian tests & parameter validation
# ---------------------------------------------------------------------------


def test_analytical_gaussian_single_and_symmetric_peaks() -> None:
    sigma = 5.0
    # Single spike of 20 reads at pos 500 -> exact analytical height = 20 / (sqrt(2*pi)*sigma)
    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([500], dtype=np.int64),
        fwd_cnt=np.array([20], dtype=np.int64),
        rev_pos=np.array([535], dtype=np.int64),
        rev_cnt=np.array([15], dtype=np.int64),
    )
    peaks = call_peaks_chromosome(cr, sigma=sigma, exclusion=20, min_reads=1.0)
    assert len(peaks) == 2

    fwd_peak, rev_peak = peaks[0], peaks[1]
    assert fwd_peak.strand == "+"
    assert fwd_peak.index == 500
    assert fwd_peak.start == 490
    assert fwd_peak.end == 510
    assert fwd_peak.value == 20.0
    assert fwd_peak.stddev == 0.0
    assert fwd_peak.height == pytest.approx(20.0 / (math.sqrt(2.0 * math.pi) * sigma), rel=1e-12)

    assert rev_peak.strand == "-"
    assert rev_peak.index == 535
    assert rev_peak.start == 525
    assert rev_peak.end == 545
    assert rev_peak.value == 15.0
    assert rev_peak.stddev == 0.0
    assert rev_peak.height == pytest.approx(15.0 / (math.sqrt(2.0 * math.pi) * sigma), rel=1e-12)

    # Symmetric bimodal cluster within sigma: 10 reads at 998 and 10 reads at 1002 -> single peak at 1000, sd = 2.0
    cr_sym = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([998, 1002], dtype=np.int64),
        fwd_cnt=np.array([10, 10], dtype=np.int64),
        rev_pos=np.empty(0, dtype=np.int64),
        rev_cnt=np.empty(0, dtype=np.int64),
    )
    sym_peaks = call_peaks_chromosome(cr_sym, sigma=5.0, exclusion=20, min_reads=1.0)
    assert len(sym_peaks) == 1
    assert sym_peaks[0].index == 1000
    assert sym_peaks[0].value == 20.0
    assert sym_peaks[0].stddev == pytest.approx(2.0, abs=1e-12)


def test_parameter_validation() -> None:
    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([100], dtype=np.int64),
        fwd_cnt=np.array([5], dtype=np.int64),
        rev_pos=np.empty(0, dtype=np.int64),
        rev_cnt=np.empty(0, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="sigma"):
        call_peaks_chromosome(cr, sigma=0.0)
    with pytest.raises(ValueError, match="sigma"):
        build_gaussian_kernel(-2.0)
    with pytest.raises(ValueError, match="exclusion"):
        call_peaks_chromosome(cr, exclusion=-5)


# ---------------------------------------------------------------------------
# Bug fix regressions: shoulder tie-breaking, lo == hi, chunk boundaries,
# asymmetric -u/-d strand flip, high-coordinate stddev, multi-dot filenames
# ---------------------------------------------------------------------------


def test_shoulder_tie_breaking_default_vs_legacy() -> None:
    """Default ranks by (-height, -value, index), fixing legacy shoulder-stealing bug."""
    # Sharp primary peak at 1000: 10 reads at 1000 (high Gaussian height!)
    # Broad shoulder peak at 1008 (within exclusion//2 = 10 of 1000):
    #   4 reads at 1008 + 7 reads at 1015 (inside 1008's [998, 1018] window -> value = 10+4+7 = 21,
    #   whereas 1000's [990, 1010] window only captures 10+4 = 14 reads!).
    # With sigma=2.0, local maxima exist near 1000 (sharp, height ~ 2.0) and 1008 (lower height ~ 0.8),
    # plus a separate peak at 1015.
    # Let's check: at 1008, window [998, 1018] sums to 21 > 14 at 1000!
    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([1000, 1008, 1015], dtype=np.int64),
        fwd_cnt=np.array([10, 4, 7], dtype=np.int64),
        rev_pos=np.empty(0, dtype=np.int64),
        rev_cnt=np.empty(0, dtype=np.int64),
    )
    default_peaks = call_peaks_chromosome(
        cr, sigma=2.0, exclusion=20, min_reads=1.0, legacy_exclusion=False
    )
    legacy_peaks = call_peaks_chromosome(
        cr, sigma=2.0, exclusion=20, min_reads=1.0, legacy_exclusion=True
    )

    # Default (Albert et al. 2008): sharp peak at 1000 wins over lower-height shoulder at 1008!
    default_indices = [p.index for p in default_peaks]
    assert 1000 in default_indices
    assert 1008 not in default_indices

    # Legacy mode: lower-height shoulder at 1008 has higher raw window sum (21 vs 14) and steals 1000!
    legacy_indices = [p.index for p in legacy_peaks]
    assert 1008 in legacy_indices
    assert 1000 not in legacy_indices


def test_lo_equals_hi_and_boundary_no_wraparound() -> None:
    """Single-coordinate contig (lo == hi) and edge coordinates never wrap around."""
    # Single coordinate at pos 1 (edge of chromosome!)
    cr_edge = ChromosomeReads(
        chrom="chr3",
        fwd_pos=np.array([1], dtype=np.int64),
        fwd_cnt=np.array([12], dtype=np.int64),
        rev_pos=np.array([500], dtype=np.int64),
        rev_cnt=np.array([1], dtype=np.int64),  # value == 1 <= min_reads=1.0 -> filtered
    )
    peaks = call_peaks_chromosome(cr_edge, sigma=5.0, exclusion=20, min_reads=1.0)
    assert len(peaks) == 1
    assert peaks[0].chrom == "chr3"
    assert peaks[0].index == 1
    assert peaks[0].start == 1
    assert peaks[0].end == 11
    assert peaks[0].value == 12.0
    assert peaks[0].stddev == 0.0

    # Two reads right at lo and hi separated by 35 bp: both peaks must be called cleanly
    cr_ends = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([100, 135], dtype=np.int64),
        fwd_cnt=np.array([10, 10], dtype=np.int64),
        rev_pos=np.empty(0, dtype=np.int64),
        rev_cnt=np.empty(0, dtype=np.int64),
    )
    p_ends = call_peaks_chromosome(cr_ends, sigma=5.0, exclusion=20, min_reads=1.0)
    assert [p.index for p in p_ends] == [100, 135]


def test_chunk_boundary_invariance() -> None:
    """Sub-chunking an ultra-wide island produces 100% identical peaks across chunk sizes."""
    # Build one continuous active island spanning 2,000 bp (reads every 10 bp so no island splits)
    positions = np.arange(1000, 3001, 10, dtype=np.int64)
    counts = np.full(positions.size, 2, dtype=np.int64)
    # Place strong peaks right on and adjacent to multiples of 100 / 250 / 500
    for peak_coord, weight in [
        (1000, 50),
        (1100, 40),
        (1250, 60),
        (1490, 35),
        (1500, 70),
        (1750, 45),
        (2000, 80),
        (2250, 55),
        (2500, 65),
        (2990, 30),
        (3000, 90),
    ]:
        counts[(peak_coord - 1000) // 10] = weight

    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=positions,
        fwd_cnt=counts,
        rev_pos=positions,
        rev_cnt=counts[::-1].copy(),
    )

    ref_peaks = call_peaks_chromosome(cr, sigma=5.0, exclusion=20, chunk_size_bp=10_000_000)
    assert len(ref_peaks) >= 18

    for csize in (100, 250, 500, 777):
        chunked = call_peaks_chromosome(cr, sigma=5.0, exclusion=20, chunk_size_bp=csize)
        assert len(chunked) == len(ref_peaks)
        for p_ref, p_chk in zip(ref_peaks, chunked):
            assert p_chk.chrom == p_ref.chrom
            assert p_chk.strand == p_ref.strand
            assert p_chk.index == p_ref.index
            assert p_chk.start == p_ref.start
            assert p_chk.end == p_ref.end
            assert p_chk.value == p_ref.value
            assert p_chk.height == pytest.approx(p_ref.height, rel=1e-12, abs=1e-12)
            assert p_chk.stddev == pytest.approx(p_ref.stddev, rel=1e-12, abs=1e-12)


def test_asymmetric_up_down_width_strand_flip() -> None:
    """Asymmetric up_width/down_width flips properly between + and - strands."""
    # up_width=5, down_width=15:
    #   + peak at 500 -> [495, 515] (captures extra read at 512, NOT at 490)
    #   - peak at 500 -> [485, 505] (captures extra read at 488, NOT at 510)
    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([490, 500, 512], dtype=np.int64),
        fwd_cnt=np.array([3, 30, 5], dtype=np.int64),
        rev_pos=np.array([488, 500, 510], dtype=np.int64),
        rev_cnt=np.array([7, 30, 3], dtype=np.int64),
    )
    peaks = call_peaks_chromosome(
        cr, sigma=3.0, exclusion=20, up_width=5, down_width=15, min_reads=10.0
    )
    by_strand = {p.strand: p for p in peaks}
    assert set(by_strand) == {"+", "-"}

    p_fwd = by_strand["+"]
    assert p_fwd.index == 500
    assert (p_fwd.start, p_fwd.end) == (495, 515)
    assert p_fwd.value == 35.0  # 30 at 500 + 5 at 512 (490 excluded)

    p_rev = by_strand["-"]
    assert p_rev.index == 500
    assert (p_rev.start, p_rev.end) == (485, 505)
    assert p_rev.value == 37.0  # 30 at 500 + 7 at 488 (510 excluded)


def test_high_coordinate_stddev_precision_and_depth_safety() -> None:
    """Shifted-coordinate stddev stays exact at chr1:248956000 with 500,000 reads."""
    base = 248_956_000
    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([base - 2, base + 2], dtype=np.int64),
        fwd_cnt=np.array([250_000, 250_000], dtype=np.int64),
        rev_pos=np.array([base], dtype=np.int64),
        rev_cnt=np.array([500_000], dtype=np.int64),
    )
    t0 = time.perf_counter()
    peaks = call_peaks_chromosome(cr, sigma=5.0, exclusion=20, min_reads=1.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5

    by_strand = {p.strand: p for p in peaks}
    assert by_strand["+"].index == base
    assert by_strand["+"].value == 500_000.0
    assert by_strand["+"].stddev == pytest.approx(2.0, abs=1e-12)

    assert by_strand["-"].index == base
    assert by_strand["-"].value == 500_000.0
    assert by_strand["-"].stddev == 0.0
    assert not math.isnan(by_strand["-"].stddev)


# ---------------------------------------------------------------------------
# BAM vs scIDX peak equivalence, multi-dot filenames, bedGraph, export_idx
# ---------------------------------------------------------------------------


def test_bam_vs_scidx_equivalence_multidot_bedgraph_and_export(tmp_path: Path) -> None:
    seq = "A" * 50
    qual = "I" * 50
    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:10000",
    ]
    # Construct two TF binding sites with Watson (+) / Crick (-) footprints separated by 35 bp
    for site in (1000, 3000):
        for i in range(15):
            sam_lines.append(
                f"w_{site}_{i}\t0\tchr1\t{site + (i % 3) - 1}\t60\t50M\t*\t0\t0\t{seq}\t{qual}"
            )
        for i in range(15):
            # Reverse read 5' end = (pos1 - 1) + 50 = pos1 + 49 -> set pos1 = (site + 35) - 49
            pos1 = (site + 35) - 49 + (i % 3) - 1
            sam_lines.append(
                f"c_{site}_{i}\t16\tchr1\t{pos1}\t60\t50M\t*\t0\t0\t{seq}\t{qual}"
            )

    # Multi-dot filename!
    bam_path = _make_bam_from_sam(
        "\n".join(sam_lines) + "\n", tmp_path / "sample.sorted.bam"
    )
    exported_idx = tmp_path / "exported.scidx"

    out_bam_gff, peaks_bam = call_peaks_file(
        bam_path,
        sigma=5.0,
        exclusion=20,
        min_reads=1.0,
        fmt="gff",
        write_bedgraph=True,
        export_idx=exported_idx,
    )

    # Multi-dot basename preserved (NOT truncated to "sample_...")
    assert out_bam_gff.name == "sample.sorted_s5e20F1.gff"
    assert out_bam_gff.is_file()
    assert exported_idx.is_file()

    # BedGraph files created alongside output
    bg_plus = tmp_path / "sample.sorted_s5e20F1_plus.bedGraph"
    bg_minus = tmp_path / "sample.sorted_s5e20F1_minus.bedGraph"
    assert bg_plus.is_file() and bg_plus.stat().st_size > 0
    assert bg_minus.is_file() and bg_minus.stat().st_size > 0

    # Call peaks from exported scIDX -> MUST be 100% identical to direct BAM peaks!
    out_idx_gff, peaks_idx = call_peaks_file(
        exported_idx,
        output_path=tmp_path / "explicit.gff",
        sigma=5.0,
        exclusion=20,
        min_reads=1.0,
        fmt="gff",
    )
    assert out_idx_gff == tmp_path / "explicit.gff"
    assert len(peaks_bam) == 4
    assert len(peaks_idx) == len(peaks_bam)
    for pb, pi in zip(peaks_bam, peaks_idx):
        assert pb.chrom == pi.chrom
        assert pb.strand == pi.strand
        assert pb.index == pi.index
        assert pb.start == pi.start
        assert pb.end == pi.end
        assert pb.value == pi.value
        assert pb.stddev == pytest.approx(pi.stddev, abs=1e-12)
        assert pb.height == pytest.approx(pi.height, abs=1e-12)

    # GFF on disk matches returned peaks
    reloaded = read_called_peaks(out_bam_gff)
    assert len(reloaded) == 4
    assert [(p.strand, p.index, p.value) for p in reloaded] == [
        ("+", 1000, 15.0),
        ("-", 1035, 15.0),
        ("+", 3000, 15.0),
        ("-", 3035, 15.0),
    ]


def test_call_peaks_file_empty_input(tmp_path: Path) -> None:
    empty_idx = tmp_path / "empty.sample.idx"
    empty_idx.write_text("chrom\tindex\tforward\treverse\tvalue\n", encoding="utf-8")
    out_p, peaks = call_peaks_file(empty_idx, sigma=5.0, exclusion=20)
    assert out_p.name == "empty.sample_s5e20F1.gff"
    assert out_p.is_file()
    assert peaks == []


# ---------------------------------------------------------------------------
# Fast speed test (active-island decomposition + O(M log M) exclusion)
# ---------------------------------------------------------------------------


def test_caller_speed_on_sparse_50mb_chromosome() -> None:
    """Verify MACS2/3-scale speed on 10,000 peaks (100,000 read sites) across 50 Mb."""
    rng = np.random.default_rng(123)
    # 10,000 binding sites spaced across 50 Mb, each with ~5 positions around center
    centers = np.arange(1000, 50_001_000, 5000, dtype=np.int64)
    offsets = np.array([-4, -2, 0, 2, 4], dtype=np.int64)
    fwd_pos = (centers[:, None] + offsets[None, :]).ravel()
    fwd_cnt = rng.integers(2, 20, size=fwd_pos.size, dtype=np.int64)
    rev_pos = fwd_pos + 35
    rev_cnt = rng.integers(2, 20, size=rev_pos.size, dtype=np.int64)

    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=fwd_pos,
        fwd_cnt=fwd_cnt,
        rev_pos=rev_pos,
        rev_cnt=rev_cnt,
    )

    t0 = time.perf_counter()
    peaks = call_peaks_chromosome(cr, sigma=5.0, exclusion=20, min_reads=5.0)
    elapsed = time.perf_counter() - t0

    assert len(peaks) >= 19_000
    assert elapsed < 3.0, f"Peak calling on 50 Mb / 100k sites took too long: {elapsed:.3f}s"


def test_numba_and_numpy_caller_exact_parity() -> None:
    """Verify Numba small-island fast path matches SciPy/NumPy reference bit-accurately."""
    rng = np.random.default_rng(77)
    # Mix of isolated spikes, plateaus, close shoulders, and multi-peak islands
    pos_parts = [
        np.array([100], dtype=np.int64),
        np.array([500, 501], dtype=np.int64),  # exact flat plateau
        np.array([1000, 1008, 1015], dtype=np.int64),  # shoulder case
        np.arange(2000, 2600, 3, dtype=np.int64),  # dense multi-peak island
    ]
    pos = np.concatenate(pos_parts)
    cnt = rng.integers(1, 25, size=pos.size, dtype=np.int64)
    cnt[1] = 10
    cnt[2] = 10  # symmetric plateau
    cnt[3] = 10
    cnt[4] = 4
    cnt[5] = 7

    kernel, hw = build_gaussian_kernel(3.0)
    for legacy_excl in (False, True):
        p_nb = _call_peaks_strand(
            "chr1", "+", pos, cnt,
            kernel=kernel, half_width=hw, exclusion=20,
            pos_w=10, neg_w=10, min_reads=1.0,
            legacy_exclusion=legacy_excl, chunk_size_bp=10_000_000,
            _use_numba=True,
        )
        p_np = _call_peaks_strand(
            "chr1", "+", pos, cnt,
            kernel=kernel, half_width=hw, exclusion=20,
            pos_w=10, neg_w=10, min_reads=1.0,
            legacy_exclusion=legacy_excl, chunk_size_bp=10_000_000,
            _use_numba=False,
        )
        p_nb.sort(key=lambda p: p.index)
        p_np.sort(key=lambda p: p.index)
        assert len(p_nb) == len(p_np)
        for a, b in zip(p_nb, p_np):
            assert a.index == b.index
            assert a.start == b.start
            assert a.end == b.end
            assert a.value == b.value
            assert a.height == pytest.approx(b.height, rel=1e-12, abs=1e-12)
            assert a.stddev == pytest.approx(b.stddev, rel=1e-12, abs=1e-12)


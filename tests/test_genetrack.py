"""Comprehensive tests for vectorized GeneTrack peak calling (`genetrack.caller`)."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from genetrack.caller import (
    _HAS_NUMBA,
    _NUMBA_ISLAND_MAX_SPAN,
    _call_peaks_strand,
    _call_peaks_strand_arrays,
    _exclude_and_score_candidates_python,
    _smooth_1d,
    build_gaussian_kernel,
    call_peaks_chromosome,
    call_peaks_file,
    stream_peaks_file,
)
from genetrack.io import read_called_peaks, write_scidx
from genetrack.models import CalledPeak, ChromosomeReads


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


# ---------------------------------------------------------------------------
# Ultra-wide island parity, streaming byte-identity, and dense chr1 max RSS
# ---------------------------------------------------------------------------


def test_ultra_wide_island_numba_vs_python_exact_parity() -> None:
    """Ultra-wide island (> 65,536 bp) Numba path matches pure-Python reference exactly."""
    rng = np.random.default_rng(31415)
    # Continuous active island spanning 140,000 bp (>> _NUMBA_ISLAND_MAX_SPAN = 65,536)
    # with dense spacing (15 bp), flat plateaus, tight shoulders, and varying depths.
    base_pos = np.arange(1000, 141_000, 15, dtype=np.int64)
    # Add extra closely spaced shoulder/plateau positions within the island
    extra_pos = np.array(
        [1001, 2005, 2006, 50_000, 50_008, 50_015, 99_995, 100_000, 100_005],
        dtype=np.int64,
    )
    pos = np.unique(np.concatenate([base_pos, extra_pos]))
    cnt = rng.integers(1, 30, size=pos.size, dtype=np.int64)

    kernel, hw = build_gaussian_kernel(5.0)

    for legacy_excl in (False, True):
        # Test both full-island and forced sub-chunking (chunk_size_bp=40_000)
        for csize in (10_000_000, 40_000):
            p_nb = _call_peaks_strand(
                "chr1",
                "+",
                pos,
                cnt,
                kernel=kernel,
                half_width=hw,
                exclusion=20,
                pos_w=10,
                neg_w=10,
                min_reads=2.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=csize,
                _use_numba=True,
            )
            p_py = _call_peaks_strand(
                "chr1",
                "+",
                pos,
                cnt,
                kernel=kernel,
                half_width=hw,
                exclusion=20,
                pos_w=10,
                neg_w=10,
                min_reads=2.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=csize,
                _use_numba=False,
            )
            assert len(p_nb) > 2000
            assert len(p_nb) == len(p_py)
            for a, b in zip(p_nb, p_py):
                assert a.index == b.index
                assert a.start == b.start
                assert a.end == b.end
                assert a.value == b.value
                assert a.height == pytest.approx(b.height, rel=1e-12, abs=1e-12)
                assert a.stddev == pytest.approx(b.stddev, rel=1e-12, abs=1e-12)

            # Verify _call_peaks_strand_arrays matches _call_peaks_strand exactly
            arrs = _call_peaks_strand_arrays(
                pos,
                cnt,
                kernel=kernel,
                half_width=hw,
                exclusion=20,
                pos_w=10,
                neg_w=10,
                min_reads=2.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=csize,
                _use_numba=True,
            )
            indices, starts, ends, values, stddevs, heights = arrs
            assert indices.size == len(p_nb)
            assert np.array_equal(indices, np.array([p.index for p in p_nb], dtype=np.int64))
            assert np.array_equal(starts, np.array([p.start for p in p_nb], dtype=np.int64))
            assert np.array_equal(ends, np.array([p.end for p in p_nb], dtype=np.int64))
            assert np.allclose(values, [p.value for p in p_nb], rtol=0, atol=0)
            assert np.allclose(stddevs, [p.stddev for p in p_nb], rtol=1e-12, atol=1e-12)
            assert np.allclose(heights, [p.height for p in p_nb], rtol=1e-12, atol=1e-12)

    if _HAS_NUMBA:
        from genetrack.caller import _exclude_and_score_candidates_numba

        cand_pos = np.array([1000, 1005, 1008, 1015, 1050, 1055], dtype=np.int64)
        cand_h = np.array([3.5, 2.0, 2.0, 4.0, 1.5, 1.5], dtype=np.float64)
        isl_pos = np.array([998, 1000, 1005, 1008, 1015, 1050, 1055, 1058], dtype=np.int64)
        isl_cnt = np.array([4, 10, 3, 5, 12, 2, 6, 3], dtype=np.int64)
        for legacy_excl in (False, True):
            r_nb = _exclude_and_score_candidates_numba(
                cand_pos, cand_h, isl_pos, isl_cnt, 10, 10, 10, 1.0, legacy_excl
            )
            r_py = _exclude_and_score_candidates_python(
                cand_pos, cand_h, isl_pos, isl_cnt, 10, 10, 10, 1.0, legacy_excl
            )
            for a, b in zip(r_nb, r_py):
                assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_stream_peaks_file_and_collect_false_byte_identical(tmp_path: Path) -> None:
    """stream_peaks_file and call_peaks_file(collect_peaks=False) match collect_peaks=True byte-for-byte."""
    rng = np.random.default_rng(999)

    # Multi-chromosome dataset combining:
    # - chr1: small islands, coordinate-1 clamping, exact (start, end) + vs - ties
    # - chr2: wide contiguous island (> 70,000 bp) on both strands
    # - chr3: reverse-only reads
    wide_f = np.arange(500, 75_500, 25, dtype=np.int64)
    wide_r = np.arange(512, 75_512, 25, dtype=np.int64)
    crs = [
        ChromosomeReads(
            chrom="chr1",
            fwd_pos=np.array([2, 100, 102, 500, 1000, 1008, 1015], dtype=np.int64),
            fwd_cnt=np.array([15, 10, 8, 25, 10, 4, 7], dtype=np.int64),
            rev_pos=np.array([2, 100, 102, 535, 1000, 1030], dtype=np.int64),
            rev_cnt=np.array([12, 9, 7, 20, 10, 18], dtype=np.int64),
        ),
        ChromosomeReads(
            chrom="chr2",
            fwd_pos=wide_f,
            fwd_cnt=rng.integers(2, 20, size=wide_f.size, dtype=np.int64),
            rev_pos=wide_r,
            rev_cnt=rng.integers(2, 20, size=wide_r.size, dtype=np.int64),
        ),
        ChromosomeReads(
            chrom="chr3",
            fwd_pos=np.empty(0, dtype=np.int64),
            fwd_cnt=np.empty(0, dtype=np.int64),
            rev_pos=np.array([200, 205, 800], dtype=np.int64),
            rev_cnt=np.array([10, 12, 9], dtype=np.int64),
        ),
    ]
    input_idx = write_scidx(crs, tmp_path / "multi_chrom.scidx")

    for fmt, ext in [
        ("gff", "gff"),
        ("bed", "bed"),
        ("narrowpeak", "narrowPeak"),
        ("txt", "txt"),
    ]:
        dir_collect = tmp_path / f"dir_collect_{ext}"
        dir_cf = tmp_path / f"dir_cf_{ext}"
        dir_stream = tmp_path / f"dir_stream_{ext}"
        out_collect = dir_collect / f"peaks.{ext}"
        out_cf = dir_cf / f"peaks.{ext}"
        out_stream = dir_stream / f"peaks.{ext}"

        idx_collect = dir_collect / "exported.scidx"
        idx_cf = dir_cf / "exported.scidx"
        idx_stream = dir_stream / "exported.scidx"

        do_bg = fmt == "gff"
        p_col, peaks_col = call_peaks_file(
            input_idx,
            output_path=out_collect,
            sigma=5.0,
            exclusion=20,
            up_width=8,
            down_width=14,
            min_reads=2.0,
            fmt=fmt,
            write_bedgraph=do_bg,
            export_idx=idx_collect,
            collect_peaks=True,
        )
        p_cf, peaks_cf = call_peaks_file(
            input_idx,
            output_path=out_cf,
            sigma=5.0,
            exclusion=20,
            up_width=8,
            down_width=14,
            min_reads=2.0,
            fmt=fmt,
            write_bedgraph=do_bg,
            export_idx=idx_cf,
            collect_peaks=False,
        )
        p_st, n_st = stream_peaks_file(
            input_idx,
            output_path=out_stream,
            sigma=5.0,
            exclusion=20,
            up_width=8,
            down_width=14,
            min_reads=2.0,
            fmt=fmt,
            write_bedgraph=do_bg,
            export_idx=idx_stream,
        )

        assert p_col == out_collect
        assert p_cf == out_cf and peaks_cf == []
        assert p_st == out_stream and n_st == len(peaks_col) and n_st > 4000

        # Byte-for-byte peak output identity
        ref_bytes = out_collect.read_bytes()
        assert out_cf.read_bytes() == ref_bytes
        assert out_stream.read_bytes() == ref_bytes

        # Byte-for-byte export_idx identity
        idx_ref_bytes = idx_collect.read_bytes()
        assert idx_cf.read_bytes() == idx_ref_bytes
        assert idx_stream.read_bytes() == idx_ref_bytes

        # Byte-for-byte bedGraph identity (including track header!)
        if do_bg:
            for suffix in ("_plus.bedGraph", "_minus.bedGraph"):
                bg_ref = (dir_collect / f"peaks{suffix}").read_bytes()
                assert (dir_cf / f"peaks{suffix}").read_bytes() == bg_ref
                assert (dir_stream / f"peaks{suffix}").read_bytes() == bg_ref

        if fmt == "narrowpeak":
            lines = out_stream.read_text(encoding="utf-8").splitlines()
            assert len(lines) == n_st
            assert lines[0].split("\t")[3] == "peak_1"
            assert lines[-1].split("\t")[3] == f"peak_{n_st}"


def test_ultra_dense_chr1_streaming_max_rss_bounded(tmp_path: Path) -> None:
    """Dense 249 Mb chr1 (~9.9M unique positions, contiguous island) stays well under 750 MB RSS."""
    out_gff = tmp_path / "dense_chr1.gff"
    dummy_input = tmp_path / "dense_chr1.scidx"
    dummy_input.write_text("chrom\tindex\tforward\treverse\tvalue\n", encoding="utf-8")

    script = f"""
import resource, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from genetrack.caller import stream_peaks_file
from genetrack.models import ChromosomeReads

def _fake_iter(*_args, **_kwargs):
    # ~9.96M unique positions spanning 249 Mb as one contiguous active island on both strands
    f_pos = np.arange(1, 249_000_000, 50, dtype=np.int64)
    f_cnt = np.full(f_pos.size, 5, dtype=np.int64)
    r_pos = np.arange(26, 249_000_000, 50, dtype=np.int64)
    r_cnt = np.full(r_pos.size, 4, dtype=np.int64)
    yield ChromosomeReads(chrom="chr1", fwd_pos=f_pos, fwd_cnt=f_cnt, rev_pos=r_pos, rev_cnt=r_cnt)

with patch("genetrack.caller.iter_reads_chromosomes", side_effect=_fake_iter):
    out_p, n_written = stream_peaks_file(
        Path({str(dummy_input)!r}),
        output_path=Path({str(out_gff)!r}),
        sigma=5.0,
        exclusion=20,
        min_reads=1.0,
        fmt="gff",
    )

ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
max_rss_mb = ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024
print(f"RESULT {{n_written}} {{max_rss_mb:.2f}}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    result_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert len(result_lines) == 1, f"Unexpected subprocess output:\n{proc.stdout}\n{proc.stderr}"
    _, n_str, rss_str = result_lines[0].split()
    n_written = int(n_str)
    max_rss_mb = float(rss_str)

    assert n_written == 9_960_000
    assert out_gff.is_file() and out_gff.stat().st_size > 0
    assert max_rss_mb < 750.0, (
        f"Ultra-dense 249 Mb chr1 streaming exceeded 750 MB RSS limit: {max_rss_mb:.1f} MB"
    )


# ---------------------------------------------------------------------------
# Coordinate-Edge & Boundary Torture Suite
# ---------------------------------------------------------------------------


def _assert_peaks_exact_parity(
    actual: list[CalledPeak], expected: list[CalledPeak]
) -> None:
    assert len(actual) == len(expected), (
        f"Peak count mismatch: actual={len(actual)} vs expected={len(expected)}"
    )
    for a, b in zip(actual, expected):
        assert a.chrom == b.chrom
        assert a.strand == b.strand
        assert a.index == b.index
        assert a.start == b.start
        assert a.end == b.end
        assert a.value == b.value
        assert a.stddev == pytest.approx(b.stddev, rel=1e-12, abs=1e-12)
        assert a.height == pytest.approx(b.height, rel=1e-12, abs=1e-12)


def _analytical_weighted_stddev(coords: list[int], counts: list[int]) -> float:
    total = float(sum(counts))
    if total <= 0.0:
        return 0.0
    mean = sum(c * w for c, w in zip(coords, counts)) / total
    var = sum(w * (c - mean) ** 2 for c, w in zip(coords, counts)) / total
    return math.sqrt(var) if var > 0.0 else 0.0


def test_subchunk_boundary_bisects_exclusion_domino_chain() -> None:
    """Sub-chunk boundary bisecting an active exclusion domino chain preserves 100% parity."""
    sigma = 2.0
    exclusion = 20  # excl_half = 10
    _kernel, hw = build_gaussian_kernel(sigma)
    assert hw == 10

    # lo = 810 -> proc_lo = lo - half_width = 800.
    # With conv_chunk_bp = 200, chunk 0 owns [800, 1000) and chunk 1 owns [1000, 1200),
    # placing proc_end = 1000 right between 995 and 1004!
    # Low bridging reads (count = 1, spacing <= 40 < gap_threshold = 54) keep everything
    # in one continuous active island while sitting >= 35 bp away from [995, 1013]
    # (zero kernel or read-counting overlap) and failing min_reads = 1.0 (value == 1.0).
    left_bridge = np.array([810, 850, 890, 930, 960], dtype=np.int64)
    right_bridge = np.array([1048, 1088, 1128, 1168, 1210], dtype=np.int64)

    # Forward domino: 995 (100, highest) -> suppresses 1004 (60, medium) -> rescues 1013 (30, lowest)
    fwd_pos = np.concatenate(
        [left_bridge, np.array([995, 1004, 1013], dtype=np.int64), right_bridge]
    )
    fwd_cnt = np.concatenate(
        [
            np.ones(left_bridge.size, dtype=np.int64),
            np.array([100, 60, 30], dtype=np.int64),
            np.ones(right_bridge.size, dtype=np.int64),
        ]
    )

    # Reverse domino across proc_end = 1000:
    # 1004 (100, in chunk 1) suppresses 995 (60, in chunk 0) and rescues 986 (30, in chunk 0)
    rev_left = np.array([810, 850, 890, 930, 951], dtype=np.int64)
    rev_right = np.array([1039, 1079, 1119, 1160, 1210], dtype=np.int64)
    rev_pos = np.concatenate(
        [rev_left, np.array([986, 995, 1004], dtype=np.int64), rev_right]
    )
    rev_cnt = np.concatenate(
        [
            np.ones(rev_left.size, dtype=np.int64),
            np.array([30, 60, 100], dtype=np.int64),
            np.ones(rev_right.size, dtype=np.int64),
        ]
    )

    # Verify proc_end lands strictly between 995 and 1004
    proc_lo = int(fwd_pos[0]) - hw
    assert proc_lo == 800
    assert proc_lo + 200 == 1000
    assert 995 < 1000 < 1004

    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=fwd_pos,
        fwd_cnt=fwd_cnt,
        rev_pos=rev_pos,
        rev_cnt=rev_cnt,
    )

    for legacy_excl in (False, True):
        ref_peaks = call_peaks_chromosome(
            cr,
            sigma=sigma,
            exclusion=exclusion,
            min_reads=1.0,
            legacy_exclusion=legacy_excl,
            chunk_size_bp=10_000_000,
            _use_numba=True,
        )
        fwd_ref_idx = [p.index for p in ref_peaks if p.strand == "+"]
        rev_ref_idx = [p.index for p in ref_peaks if p.strand == "-"]
        if not legacy_excl:
            assert fwd_ref_idx == [995, 1013]
            assert rev_ref_idx == [986, 1004]
        else:
            # In legacy value-first mode, the middle candidate sums all 3 spikes within +/-10 bp
            # (190 > 160 > 90), exercising cross-boundary suppression in both directions.
            assert fwd_ref_idx == [1004]
            assert rev_ref_idx == [995]

        for use_nb in (True, False):
            # Force tiny sub-chunks right between 995 and 1004 with immediate flush pressure
            chunked_peaks = call_peaks_chromosome(
                cr,
                sigma=sigma,
                exclusion=exclusion,
                min_reads=1.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=200,
                _use_numba=use_nb,
                _wide_conv_bp=200,
                _wide_cand_flush=1,
            )
            _assert_peaks_exact_parity(chunked_peaks, ref_peaks)

            # Also verify _wide_conv_bp hook alone (with default chunk_size_bp) forces sub-chunking
            hook_only = call_peaks_chromosome(
                cr,
                sigma=sigma,
                exclusion=exclusion,
                min_reads=1.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=10_000_000,
                _use_numba=use_nb,
                _wide_conv_bp=200,
                _wide_cand_flush=1,
            )
            _assert_peaks_exact_parity(hook_only, ref_peaks)

    # Also test a genuine ultra-wide island spanning > 65,536 bp with domino chains at both
    # proc_end = 1000 (for conv_chunk_bp = 200) and proc_end = 65_536 (for conv_chunk_bp = 65_536)
    wide_tail = np.arange(1048, 70_010, 40, dtype=np.int64)
    wide_pos = np.concatenate(
        [left_bridge, np.array([995, 1004, 1013], dtype=np.int64), wide_tail]
    )
    wide_cnt = np.concatenate(
        [
            np.ones(left_bridge.size, dtype=np.int64),
            np.array([100, 60, 30], dtype=np.int64),
            np.ones(wide_tail.size, dtype=np.int64),
        ]
    )
    assert int(wide_pos[-1] - wide_pos[0] + 1) > _NUMBA_ISLAND_MAX_SPAN

    cr_wide = ChromosomeReads(
        chrom="chr1",
        fwd_pos=wide_pos,
        fwd_cnt=wide_cnt,
        rev_pos=np.empty(0, dtype=np.int64),
        rev_cnt=np.empty(0, dtype=np.int64),
    )
    ref_wide = call_peaks_chromosome(
        cr_wide, sigma=sigma, exclusion=exclusion, min_reads=1.0, chunk_size_bp=10_000_000
    )
    assert [p.index for p in ref_wide] == [995, 1013]

    for use_nb in (True, False):
        chk_wide = call_peaks_chromosome(
            cr_wide,
            sigma=sigma,
            exclusion=exclusion,
            min_reads=1.0,
            chunk_size_bp=200,
            _use_numba=use_nb,
            _wide_conv_bp=200,
            _wide_cand_flush=1,
        )
        _assert_peaks_exact_parity(chk_wide, ref_wide)


def test_nucleosome_wide_exclusion_larger_than_kernel_parity() -> None:
    """Nucleosome-wide exclusion (excl_half=73 > half_width=25) maintains 100% parity across tiny sub-chunks."""
    sigma = 5.0
    exclusion = 147  # excl_half = 73 > half_width = 25
    _kernel, hw = build_gaussian_kernel(sigma)
    assert hw == 25
    assert exclusion // 2 == 73 > hw

    # 1. Patterned dense nucleosome array: cascades of maxima spaced 45-60 bp (< 73 bp)
    #    spanning ~4,800 bp so exclusion chains cross numerous 400 bp sub-chunk boundaries.
    pat_centers = np.arange(1000, 5800, 55, dtype=np.int64)
    # Modulated non-monotonic heights + tight satellite shoulders to stress domino chains
    pat_pos_list: list[np.ndarray] = []
    pat_cnt_list: list[np.ndarray] = []
    for idx_c, c in enumerate(pat_centers):
        h_main = 15 + ((idx_c * 17) % 35)
        pat_pos_list.append(np.array([c - 3, c, c + 3], dtype=np.int64))
        pat_cnt_list.append(np.array([max(2, h_main // 4), h_main, max(2, h_main // 3)], dtype=np.int64))
    pat_fwd_pos = np.concatenate(pat_pos_list)
    pat_fwd_cnt = np.concatenate(pat_cnt_list)
    pat_rev_pos = pat_fwd_pos + 12
    pat_rev_cnt = pat_fwd_cnt[::-1].copy()

    cr_patterned = ChromosomeReads(
        chrom="chrNucPat",
        fwd_pos=pat_fwd_pos,
        fwd_cnt=pat_fwd_cnt,
        rev_pos=pat_rev_pos,
        rev_cnt=pat_rev_cnt,
    )

    # 2. Random dense nucleosome array: one continuous active island (~5,000 bp)
    #    with step sizes 5..25 bp (strictly < gap_threshold = 2*25 + 147 + 73 + 4 = 274).
    rng = np.random.default_rng(202604)
    fwd_steps = rng.integers(5, 26, size=350, dtype=np.int64)
    rand_fwd_pos = 1000 + np.cumsum(fwd_steps)
    rand_fwd_cnt = rng.integers(1, 45, size=rand_fwd_pos.size, dtype=np.int64)
    rev_steps = rng.integers(5, 26, size=350, dtype=np.int64)
    rand_rev_pos = 1000 + np.cumsum(rev_steps)
    rand_rev_cnt = rng.integers(1, 45, size=rand_rev_pos.size, dtype=np.int64)

    cr_random = ChromosomeReads(
        chrom="chrNucRand",
        fwd_pos=rand_fwd_pos,
        fwd_cnt=rand_fwd_cnt,
        rev_pos=rand_rev_pos,
        rev_cnt=rand_rev_cnt,
    )

    for cr in (cr_patterned, cr_random):
        for legacy_excl in (False, True):
            unchunked_nb = call_peaks_chromosome(
                cr,
                sigma=sigma,
                exclusion=exclusion,
                min_reads=5.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=10_000_000,
                _use_numba=True,
            )
            unchunked_py = call_peaks_chromosome(
                cr,
                sigma=sigma,
                exclusion=exclusion,
                min_reads=5.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=10_000_000,
                _use_numba=False,
            )
            chunked_nb = call_peaks_chromosome(
                cr,
                sigma=sigma,
                exclusion=exclusion,
                min_reads=5.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=400,
                _use_numba=True,
                _wide_conv_bp=400,
                _wide_cand_flush=2,
            )
            chunked_py = call_peaks_chromosome(
                cr,
                sigma=sigma,
                exclusion=exclusion,
                min_reads=5.0,
                legacy_exclusion=legacy_excl,
                chunk_size_bp=400,
                _use_numba=False,
                _wide_conv_bp=400,
                _wide_cand_flush=2,
            )

            assert len(unchunked_nb) >= 40
            _assert_peaks_exact_parity(unchunked_py, unchunked_nb)
            _assert_peaks_exact_parity(chunked_nb, unchunked_nb)
            _assert_peaks_exact_parity(chunked_py, unchunked_nb)


def test_exact_exclusion_zone_and_active_island_boundary_arithmetic() -> None:
    """Verify exact inclusive/exclusive boundaries for even/odd exclusion and active-island splits."""
    # --- Part A & B: Exact exclusion-zone boundary (d == excl_half excluded, d == excl_half + 1 survives) ---
    for sigma, exclusion, excl_half in [
        (1.5, 20, 10),   # even exclusion
        (5.0, 147, 73),  # odd exclusion
    ]:
        assert exclusion // 2 == excl_half
        for legacy_excl in (False, True):
            for use_nb in (True, False):
                # Higher on left, lower on right:
                # d == excl_half -> lower peak at 1000 + excl_half IS excluded
                cr_excl = ChromosomeReads(
                    chrom="chr1",
                    fwd_pos=np.array([1000, 1000 + excl_half], dtype=np.int64),
                    fwd_cnt=np.array([50, 20], dtype=np.int64),
                    rev_pos=np.array([1000, 1000 + excl_half], dtype=np.int64),
                    rev_cnt=np.array([20, 50], dtype=np.int64),
                )
                p_excl = call_peaks_chromosome(
                    cr_excl,
                    sigma=sigma,
                    exclusion=exclusion,
                    min_reads=1.0,
                    legacy_exclusion=legacy_excl,
                    _use_numba=use_nb,
                )
                assert [p.index for p in p_excl if p.strand == "+"] == [1000]
                assert [p.index for p in p_excl if p.strand == "-"] == [1000 + excl_half]

                # d == excl_half + 1 -> BOTH survive
                cr_surv = ChromosomeReads(
                    chrom="chr1",
                    fwd_pos=np.array([1000, 1000 + excl_half + 1], dtype=np.int64),
                    fwd_cnt=np.array([50, 20], dtype=np.int64),
                    rev_pos=np.array([1000, 1000 + excl_half + 1], dtype=np.int64),
                    rev_cnt=np.array([20, 50], dtype=np.int64),
                )
                p_surv = call_peaks_chromosome(
                    cr_surv,
                    sigma=sigma,
                    exclusion=exclusion,
                    min_reads=1.0,
                    legacy_exclusion=legacy_excl,
                    _use_numba=use_nb,
                )
                assert [p.index for p in p_surv if p.strand == "+"] == [
                    1000,
                    1000 + excl_half + 1,
                ]
                assert [p.index for p in p_surv if p.strand == "-"] == [
                    1000,
                    1000 + excl_half + 1,
                ]

    # --- Part C: Active-island split edge (gap == gap_threshold vs gap == gap_threshold + 1) ---
    def _unsplit_reference_strand(
        pos: np.ndarray,
        cnt: np.ndarray,
        *,
        kernel: np.ndarray,
        half_width: int,
        exclusion: int,
        pos_w: int,
        neg_w: int,
        min_reads: float,
        legacy_exclusion: bool,
    ) -> list[CalledPeak]:
        pad = half_width + 1
        lo = int(pos[0])
        hi = int(pos[-1])
        buf_len = (hi - lo + 1) + 2 * pad
        raw = np.zeros(buf_len, dtype=np.float64)
        raw[pos - lo + pad] = cnt
        smoothed = _smooth_1d(raw, kernel)
        mid = smoothed[1:-1]
        is_max = (mid >= smoothed[:-2]) & (mid >= smoothed[2:]) & (mid > 0.0)
        rel_idx = np.flatnonzero(is_max)
        cand_pos = rel_idx.astype(np.int64) + (lo - pad + 1)
        cand_h = mid[rel_idx].copy()
        o_idx, o_val, o_sd, o_h = _exclude_and_score_candidates_python(
            cand_pos,
            cand_h,
            pos,
            cnt,
            exclusion // 2,
            neg_w,
            pos_w,
            float(min_reads),
            bool(legacy_exclusion),
        )
        return [
            CalledPeak(
                chrom="chr1",
                strand="+",
                index=int(pc),
                start=max(1, int(pc) - neg_w),
                end=int(pc) + pos_w,
                value=float(v),
                stddev=float(sd),
                height=float(h),
            )
            for pc, v, sd, h in zip(o_idx, o_val, o_sd, o_h)
        ]

    for sigma, exclusion, pos_w, neg_w in [
        (5.0, 20, 10, 10),
        (5.0, 147, 73, 73),
        (3.0, 20, 5, 30),
    ]:
        kernel, hw = build_gaussian_kernel(sigma)
        max_w = max(pos_w, neg_w)
        gap_threshold = 2 * hw + exclusion + max_w + 4

        for gap in (gap_threshold, gap_threshold + 1):
            # Cluster 1 ends at 1000; cluster 2 starts at 1000 + gap
            pos = np.array(
                [992, 996, 1000, 1000 + gap, 1000 + gap + 3, 1000 + gap + 7],
                dtype=np.int64,
            )
            cnt = np.array([8, 25, 12, 14, 30, 6], dtype=np.int64)

            if _HAS_NUMBA:
                from genetrack.caller import _find_active_islands_numba

                starts, _ends = _find_active_islands_numba(pos, gap_threshold)
                expected_islands = 1 if gap == gap_threshold else 2
                assert starts.size == expected_islands

            for legacy_excl in (False, True):
                ref = _unsplit_reference_strand(
                    pos,
                    cnt,
                    kernel=kernel,
                    half_width=hw,
                    exclusion=exclusion,
                    pos_w=pos_w,
                    neg_w=neg_w,
                    min_reads=1.0,
                    legacy_exclusion=legacy_excl,
                )
                assert len(ref) == 2

                for use_nb in (True, False):
                    got = _call_peaks_strand(
                        "chr1",
                        "+",
                        pos,
                        cnt,
                        kernel=kernel,
                        half_width=hw,
                        exclusion=exclusion,
                        pos_w=pos_w,
                        neg_w=neg_w,
                        min_reads=1.0,
                        legacy_exclusion=legacy_excl,
                        chunk_size_bp=10_000_000,
                        _use_numba=use_nb,
                    )
                    _assert_peaks_exact_parity(got, ref)


def test_chromosome_left_edge_clamping_and_exact_stats() -> None:
    """Chromosome left edge pos=1,2,3 with neg_w=10 and neg_w=73: no index<=0, start==1, exact value & stddev."""
    # Sub-case A: Symmetric cluster at [1, 2, 3] -> peak at index=2, stddev=sqrt(0.5)
    cr_sym = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([1, 2, 3], dtype=np.int64),
        fwd_cnt=np.array([10, 20, 10], dtype=np.int64),
        rev_pos=np.array([1, 2, 3], dtype=np.int64),
        rev_cnt=np.array([10, 20, 10], dtype=np.int64),
    )
    expected_sym_sd = _analytical_weighted_stddev([1, 2, 3], [10, 20, 10])
    assert expected_sym_sd == pytest.approx(math.sqrt(0.5), abs=1e-15)

    for exclusion, expected_w in [(20, 10), (147, 73)]:
        for use_nb in (True, False):
            peaks = call_peaks_chromosome(
                cr_sym,
                sigma=5.0,
                exclusion=exclusion,
                min_reads=1.0,
                _use_numba=use_nb,
            )
            assert len(peaks) == 2
            assert all(p.index >= 1 for p in peaks)
            for p in peaks:
                assert p.index == 2
                assert p.start == 1
                assert p.end == 2 + expected_w
                assert p.value == 40.0
                assert p.stddev == pytest.approx(expected_sym_sd, rel=1e-12, abs=1e-12)

    # Sub-case B: Left-skewed cluster at [1, 2, 3] plus distant reads at 15 and 60
    # to verify pos_w=10 vs pos_w=73 window boundaries and exact start==1 clamping
    cr_skew = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([1, 2, 3, 15, 60], dtype=np.int64),
        fwd_cnt=np.array([30, 10, 5, 2, 1], dtype=np.int64),
        rev_pos=np.array([1, 2, 3, 15, 60], dtype=np.int64),
        rev_cnt=np.array([30, 10, 5, 2, 1], dtype=np.int64),
    )
    sd_w10 = _analytical_weighted_stddev([1, 2, 3], [30, 10, 5])
    sd_w73 = _analytical_weighted_stddev([1, 2, 3, 15, 60], [30, 10, 5, 2, 1])

    for exclusion, expected_w, expected_val, expected_sd in [
        (20, 10, 45.0, sd_w10),
        (147, 73, 48.0, sd_w73),
    ]:
        for use_nb in (True, False):
            peaks = call_peaks_chromosome(
                cr_skew,
                sigma=2.0,
                exclusion=exclusion,
                min_reads=5.0,
                _use_numba=use_nb,
            )
            assert len(peaks) == 2
            assert all(p.index >= 1 for p in peaks)
            for p in peaks:
                assert p.index == 1
                assert p.start == 1
                assert p.end == 1 + expected_w
                assert p.value == expected_val
                assert p.stddev == pytest.approx(expected_sd, rel=1e-12, abs=1e-12)

    # Sub-case C: Left-edge reads [1, 2, 3] inside a wide sub-chunked island
    # exercises negative proc_lo / win_lo / buf_lo arithmetic in the wide-island loop
    tail_pos = np.arange(100, 700, 30, dtype=np.int64)
    wide_edge_pos = np.concatenate([np.array([1, 2, 3], dtype=np.int64), tail_pos])
    wide_edge_cnt = np.concatenate(
        [np.array([30, 10, 5], dtype=np.int64), np.full(tail_pos.size, 3, dtype=np.int64)]
    )
    cr_wide_edge = ChromosomeReads(
        chrom="chr1",
        fwd_pos=wide_edge_pos,
        fwd_cnt=wide_edge_cnt,
        rev_pos=wide_edge_pos,
        rev_cnt=wide_edge_cnt,
    )
    for exclusion, expected_w in [(20, 10), (147, 73)]:
        ref_edge = call_peaks_chromosome(
            cr_wide_edge,
            sigma=5.0,
            exclusion=exclusion,
            min_reads=1.0,
            chunk_size_bp=10_000_000,
            _use_numba=True,
        )
        assert all(p.index >= 1 for p in ref_edge)
        first_fwd = next(p for p in ref_edge if p.strand == "+")
        assert first_fwd.index in (1, 2)
        assert first_fwd.start == 1
        assert first_fwd.end == first_fwd.index + expected_w
        assert first_fwd.value == 45.0
        assert first_fwd.stddev == pytest.approx(sd_w10, rel=1e-12, abs=1e-12)

        for use_nb in (True, False):
            chk_edge = call_peaks_chromosome(
                cr_wide_edge,
                sigma=5.0,
                exclusion=exclusion,
                min_reads=1.0,
                chunk_size_bp=200,
                _use_numba=use_nb,
                _wide_conv_bp=200,
                _wide_cand_flush=1,
            )
            assert all(p.index >= 1 for p in chk_edge)
            _assert_peaks_exact_parity(chk_edge, ref_edge)




"""Comprehensive tests for direct-BAM/CRAM/SAM and genomic file I/O (`genetrack.io`)."""

from __future__ import annotations

import gzip
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from genetrack.io import (
    _iter_bgzf_chunks,
    _iter_uncompressed_bam_stream,
    iter_bam_chromosomes,
    iter_reads_chromosomes,
    natural_chrom_key,
    read_called_peaks,
    read_replicate_peaks,
    write_called_peaks,
    write_scidx,
)
from genetrack.models import CalledPeak, ChromosomeReads


def _samtools() -> str:
    found = shutil.which("samtools") or "/opt/homebrew/bin/samtools"
    if not Path(found).is_file():
        pytest.skip("samtools binary not available")
    return found


def _sam_to_bam(
    sam_text: str,
    out_bam: Path,
    *,
    sort: bool = True,
    index: bool = False,
) -> Path:
    samtools = _samtools()
    sam_path = out_bam.with_suffix(".sam")
    sam_path.write_text(sam_text, encoding="utf-8")
    if sort:
        tmp_bam = out_bam.with_suffix(".unsorted.bam")
        subprocess.run(
            [samtools, "view", "-bS", "-o", str(tmp_bam), str(sam_path)],
            check=True,
        )
        subprocess.run(
            [samtools, "sort", "-o", str(out_bam), str(tmp_bam)],
            check=True,
        )
        tmp_bam.unlink()
    else:
        subprocess.run(
            [samtools, "view", "-bS", "-o", str(out_bam), str(sam_path)],
            check=True,
        )
    if index:
        subprocess.run([samtools, "index", str(out_bam)], check=True)
    subprocess.run([samtools, "quickcheck", str(out_bam)], check=True)
    return out_bam


def _cr_to_dicts(crs: list[ChromosomeReads]) -> dict[str, tuple[dict[int, int], dict[int, int]]]:
    out: dict[str, tuple[dict[int, int], dict[int, int]]] = {}
    for cr in crs:
        fwd = {int(p): int(c) for p, c in zip(cr.fwd_pos, cr.fwd_cnt)}
        rev = {int(p): int(c) for p, c in zip(cr.rev_pos, cr.rev_cnt)}
        out[cr.chrom] = (fwd, rev)
    return out


# ---------------------------------------------------------------------------
# Natural chromosome ordering
# ---------------------------------------------------------------------------


def test_natural_chrom_key_ordering() -> None:
    chroms = [
        "scaffold_10",
        "chrM",
        "chr10",
        "chrY",
        "chr2",
        "chrUn_gl000220",
        "chr1",
        "chrX",
        "scaffold_2",
        "chr22",
    ]
    ordered = sorted(chroms, key=natural_chrom_key)
    assert ordered == [
        "chr1",
        "chr2",
        "chr10",
        "chr22",
        "chrX",
        "chrY",
        "chrM",
        "chrUn_gl000220",
        "scaffold_2",
        "scaffold_10",
    ]


# ---------------------------------------------------------------------------
# Single-end BAM, CIGAR ops (soft-clip, del, ins, N, =/X), flags, MAPQ, shift
# ---------------------------------------------------------------------------


def test_se_bam_cigar_flags_mapq_and_shift(tmp_path: Path) -> None:
    seq50 = "A" * 50
    qual50 = "I" * 50
    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:10000",
        "@SQ\tSN:chr2\tLN:10000",
        # Forward 50M at 1-based pos 100 -> +100
        f"r_fwd_m\t0\tchr1\t100\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        # Forward 5S45M at 1-based pos 100 -> +100 (pos is leftmost aligned base)
        f"r_fwd_sc\t0\tchr1\t100\t60\t5S45M\t*\t0\t0\t{seq50}\t{qual50}",
        # Reverse 50M at 1-based pos 200 (0-based 199, ref_len 50) -> -249
        f"r_rev_m\t16\tchr1\t200\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        # Reverse 5S45M at 1-based pos 200 (0-based 199, ref_len 45) -> -244
        f"r_rev_sc\t16\tchr1\t200\t60\t5S45M\t*\t0\t0\t{seq50}\t{qual50}",
        # Reverse 20M3D30M at 1-based pos 300 (0-based 299, ref_len 53) -> -352
        f"r_rev_del\t16\tchr1\t300\t60\t20M3D30M\t*\t0\t0\t{seq50}\t{qual50}",
        # Reverse 25M2I23M at 1-based pos 400 (0-based 399, ref_len 48) -> -447
        f"r_rev_ins\t16\tchr1\t400\t60\t25M2I23M\t*\t0\t0\t{seq50}\t{qual50}",
        # Reverse 10M100N40M at 1-based pos 500 (0-based 499, ref_len 150) -> -649
        f"r_rev_n\t16\tchr1\t500\t60\t10M100N40M\t*\t0\t0\t{seq50}\t{qual50}",
        # Reverse 15=5X30= at 1-based pos 700 (0-based 699, ref_len 50) -> -749
        f"r_rev_eqx\t16\tchr1\t700\t60\t15=5X30=\t*\t0\t0\t{seq50}\t{qual50}",
        # Filtered flags: unmapped (4), secondary (256), qcfail (512), supplementary (2048)
        f"r_unmap\t4\tchr1\t150\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        f"r_sec\t256\tchr1\t150\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        f"r_qcf\t512\tchr1\t150\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        f"r_supp\t2048\tchr1\t150\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        # Duplicate (1024) at chr1:120
        f"r_dup\t1024\tchr1\t120\t60\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        # Low MAPQ (5) at chr1:130
        f"r_lowq\t0\tchr1\t130\t5\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        # Read on chr2 at pos 3 (test shift clamping on -)
        f"r_c2_fwd\t0\tchr2\t50\t40\t50M\t*\t0\t0\t{seq50}\t{qual50}",
        f"r_c2_rev\t16\tchr2\t3\t40\t5M\t*\t0\t0\tAAAAA\tIIIII",
    ]
    bam = _sam_to_bam("\n".join(sam_lines) + "\n", tmp_path / "se.bam", sort=True, index=True)

    # Default: filter_duplicates=True, min_mapq=0
    res = _cr_to_dicts(list(iter_bam_chromosomes(bam)))
    assert set(res) == {"chr1", "chr2"}
    assert res["chr1"][0] == {100: 2, 130: 1}
    assert res["chr1"][1] == {244: 1, 249: 1, 352: 1, 447: 1, 649: 1, 749: 1}
    assert res["chr2"][0] == {50: 1}
    assert res["chr2"][1] == {7: 1}  # 0-based 2 + 5 = 7

    # filter_duplicates=False, min_mapq=20
    res_dup = _cr_to_dicts(
        list(iter_bam_chromosomes(bam, filter_duplicates=False, min_mapq=20))
    )
    assert res_dup["chr1"][0] == {100: 2, 120: 1}  # dup kept, lowq (mapq=5) filtered

    # shift=10: + shifted +10, - shifted -10 (clamped >= 1)
    res_shift = _cr_to_dicts(list(iter_bam_chromosomes(bam, shift=10, chrom="chr2")))
    assert list(res_shift.keys()) == ["chr2"]
    assert res_shift["chr2"][0] == {60: 1}
    assert res_shift["chr2"][1] == {1: 1}  # max(1, 7 - 10) == 1

    # Missing chrom yields empty
    assert list(iter_bam_chromosomes(bam, chrom="chr99")) == []


# ---------------------------------------------------------------------------
# Paired-end BAM: read1, read2, all, midpoint, proper_pair, insert limits
# ---------------------------------------------------------------------------


def test_pe_bam_all_read_modes_and_insert_filters(tmp_path: Path) -> None:
    seq = "A" * 50
    qual = "I" * 50
    # Pair A (F1R2): R1 fwd at 100 (flag 99 = 0x1|0x2|0x20|0x40), tlen=+200
    #                R2 rev at 250 (flag 147 = 0x1|0x2|0x10|0x80), 50M -> 5' at 299, tlen=-200
    #   Midpoint of [100..299]: ((100)*2 + 200 - 1)//2 = 199 on '+'
    # Pair B (R1F2): R1 rev at 550 (flag 83 = 0x1|0x2|0x10|0x40), 50M -> 5' at 599, tlen=-150
    #                R2 fwd at 450 (flag 163 = 0x1|0x2|0x20|0x80), tlen=+150
    #   Midpoint of [450..599]: (599*2 + (-150) + 1)//2 = 524 on '-'
    # Pair C (improper pair, no 0x2): R1 fwd at 800 (flag 65 = 0x1|0x40), tlen=+500
    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:10000",
        f"pairA\t99\tchr1\t100\t60\t50M\t=\t250\t200\t{seq}\t{qual}",
        f"pairA\t147\tchr1\t250\t60\t50M\t=\t100\t-200\t{seq}\t{qual}",
        f"pairB\t163\tchr1\t450\t60\t50M\t=\t550\t150\t{seq}\t{qual}",
        f"pairB\t83\tchr1\t550\t60\t50M\t=\t450\t-150\t{seq}\t{qual}",
        f"pairC\t65\tchr1\t800\t60\t50M\t=\t1250\t500\t{seq}\t{qual}",
    ]
    bam = _sam_to_bam("\n".join(sam_lines) + "\n", tmp_path / "pe.bam", sort=True)

    r1 = _cr_to_dicts(list(iter_bam_chromosomes(bam, read_mode="read1")))
    assert r1["chr1"] == ({100: 1, 800: 1}, {599: 1})

    r1_pp = _cr_to_dicts(list(iter_bam_chromosomes(bam, read_mode="read1", proper_pair=True)))
    assert r1_pp["chr1"] == ({100: 1}, {599: 1})

    r2 = _cr_to_dicts(list(iter_bam_chromosomes(bam, read_mode="read2")))
    assert r2["chr1"] == ({450: 1}, {299: 1})

    rall = _cr_to_dicts(list(iter_bam_chromosomes(bam, read_mode="all")))
    assert rall["chr1"] == ({100: 1, 450: 1, 800: 1}, {299: 1, 599: 1})

    rmid = _cr_to_dicts(list(iter_bam_chromosomes(bam, read_mode="midpoint")))
    assert rmid["chr1"] == ({199: 1}, {524: 1})  # pairC excluded (not proper pair)

    # Insert size bounds: only Pair B (|tlen|=150) falls in [120, 180]
    rins = _cr_to_dicts(
        list(iter_bam_chromosomes(bam, read_mode="read1", min_insert=120, max_insert=180))
    )
    assert rins["chr1"] == ({}, {599: 1})

    with pytest.raises(ValueError, match="read_mode"):
        list(iter_bam_chromosomes(bam, read_mode="invalid"))


# ---------------------------------------------------------------------------
# Multi-BGZF-block BAM (>64 KB uncompressed) + Numba vs Python vs samtools
# ---------------------------------------------------------------------------


def test_multi_bgzf_block_bam_and_backends_equivalence(tmp_path: Path) -> None:
    """Verify BAM records spanning multiple 64KB BGZF blocks parse bit-identically."""
    rng = np.random.default_rng(42)
    seq = "ACGT" * 25  # 100 bp sequence so each BAM record is ~160 bytes -> 3,500 records > 500 KB uncompressed (>8 BGZF blocks!)
    qual = "I" * 100

    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:500000",
        "@SQ\tSN:chr2\tLN:500000",
    ]
    expected_fwd: dict[str, dict[int, int]] = {"chr1": {}, "chr2": {}}
    expected_rev: dict[str, dict[int, int]] = {"chr1": {}, "chr2": {}}

    for chrom in ("chr1", "chr2"):
        positions = np.sort(rng.integers(100, 400_000, size=1800))
        for i, pos1 in enumerate(positions):
            p = int(pos1)
            is_rev = (i % 3) == 0
            flag = 16 if is_rev else 0
            cigar = "5S95M" if (i % 5 == 0) else "100M"
            ref_len = 95 if cigar == "5S95M" else 100
            sam_lines.append(
                f"read_{chrom}_{i:05d}\t{flag}\t{chrom}\t{p}\t60\t{cigar}\t*\t0\t0\t{seq}\t{qual}"
            )
            if is_rev:
                c = (p - 1) + ref_len
                expected_rev[chrom][c] = expected_rev[chrom].get(c, 0) + 1
            else:
                expected_fwd[chrom][p] = expected_fwd[chrom].get(p, 0) + 1

    bam = _sam_to_bam("\n".join(sam_lines) + "\n", tmp_path / "multiblock.bam", sort=True)

    # Confirm BAM actually spans multiple BGZF blocks (> 65536 uncompressed bytes)
    total_uncomp = 0
    with bam.open("rb") as fh:
        for chunk in _iter_bgzf_chunks(fh, batch_target_bytes=65536):
            total_uncomp += len(chunk)
    assert total_uncomp > 200_000

    # 1. Primary native BGZF + Numba scanner (threads=1)
    res_native = _cr_to_dicts(list(iter_bam_chromosomes(bam, threads=1)))
    assert res_native["chr1"] == (expected_fwd["chr1"], expected_rev["chr1"])
    assert res_native["chr2"] == (expected_fwd["chr2"], expected_rev["chr2"])

    # 2. Pure-Python scanner fallback on same BGZF stream with small 10KB batches (forces lots of record splits!)
    with bam.open("rb") as fh:
        res_py = _cr_to_dicts(
            list(
                _iter_uncompressed_bam_stream(
                    _iter_bgzf_chunks(fh, batch_target_bytes=10_000),
                    read_mode_id=0,
                    min_mapq=0,
                    reject_flags=0xF04,
                    require_proper_pair=False,
                    min_insert=-1,
                    max_insert=-1,
                    shift=0,
                    chrom=None,
                    use_numba=False,
                )
            )
        )
    assert res_py == res_native

    # 3. Multi-threaded samtools streaming path (threads=2)
    res_mt = _cr_to_dicts(list(iter_bam_chromosomes(bam, threads=2)))
    assert res_mt == res_native

    # 4. Direct .sam input
    res_sam = _cr_to_dicts(list(iter_reads_chromosomes(bam.with_suffix(".sam"))))
    assert res_sam == res_native


def test_unsorted_and_header_only_bam(tmp_path: Path) -> None:
    seq = "A" * 30
    qual = "I" * 30
    unsorted_sam = "\n".join(
        [
            "@HD\tVN:1.6\tSO:unsorted",
            "@SQ\tSN:chr1\tLN:5000",
            "@SQ\tSN:chr2\tLN:5000",
            f"r1\t0\tchr2\t500\t60\t30M\t*\t0\t0\t{seq}\t{qual}",
            f"r2\t0\tchr1\t200\t60\t30M\t*\t0\t0\t{seq}\t{qual}",
            f"r3\t16\tchr2\t100\t60\t30M\t*\t0\t0\t{seq}\t{qual}",
            f"r4\t0\tchr1\t100\t60\t30M\t*\t0\t0\t{seq}\t{qual}",
        ]
    ) + "\n"
    ubam = _sam_to_bam(unsorted_sam, tmp_path / "unsorted.bam", sort=False)
    crs = list(iter_bam_chromosomes(ubam))
    assert [c.chrom for c in crs] == ["chr1", "chr2"]
    res = _cr_to_dicts(crs)
    assert res["chr1"] == ({100: 1, 200: 1}, {})
    assert res["chr2"] == ({500: 1}, {129: 1})

    # Header-only BAM (0 alignments)
    empty_sam = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n"
    ebam = _sam_to_bam(empty_sam, tmp_path / "empty.bam", sort=True)
    assert list(iter_bam_chromosomes(ebam)) == []


# ---------------------------------------------------------------------------
# Text read formats (.idx/.scidx/.tab, .gff/.gff3, .bed, .gz) & empty files
# ---------------------------------------------------------------------------


def test_text_read_formats_and_empty_files(tmp_path: Path) -> None:
    # 4-col and 5-col .idx / .scidx.gz
    idx4 = tmp_path / "reads4.idx"
    idx4.write_text(
        "# comment\n"
        "chrom\tindex\tforward\treverse\n"
        "chr1\t100\t5\t0\n"
        "chr1\t120\t0\t8\n"
        "chr1\t100\t2\t1\n",
        encoding="utf-8",
    )
    res4 = _cr_to_dicts(list(iter_reads_chromosomes(idx4)))
    assert res4["chr1"] == ({100: 7}, {100: 1, 120: 8})

    scidx_gz = tmp_path / "reads5.scidx.gz"
    with gzip.open(scidx_gz, "wt", encoding="utf-8") as fh:
        fh.write("chrom\tindex\tforward\treverse\tvalue\nchr1\t50\t3\t4\t7\n")
    res5 = _cr_to_dicts(list(iter_reads_chromosomes(scidx_gz)))
    assert res5["chr1"] == ({50: 3}, {50: 4})

    # GFF with '.' score and float score (must not crash!)
    gff = tmp_path / "reads.gff3"
    gff.write_text(
        "##gff-version 3\n"
        "chr1\tsrc\tread\t100\t100\t.\t+\t.\tID=1\n"
        "chr1\tsrc\tread\t100\t100\t3.6\t+\t.\tID=2\n"
        "chr1\tsrc\tread\t200\t249\t2.0\t-\t.\tID=3\n",
        encoding="utf-8",
    )
    res_gff = _cr_to_dicts(list(iter_reads_chromosomes(gff)))
    assert res_gff["chr1"] == ({100: 5}, {249: 2})

    # 6-col BED (.bed.gz): start+1 for '+', end for '-'
    bed_gz = tmp_path / "reads.bed.gz"
    with gzip.open(bed_gz, "wt", encoding="utf-8") as fh:
        fh.write(
            "track name=test\n"
            "chr1\t99\t149\tr1\t60\t+\n"
            "chr1\t99\t149\tr2\t60\t+\n"
            "chr1\t199\t249\tr3\t60\t-\n"
        )
    res_bed = _cr_to_dicts(list(iter_reads_chromosomes(bed_gz)))
    assert res_bed["chr1"] == ({100: 2}, {249: 1})

    # Empty & header-only files yield 0 items cleanly (no StopIteration crash!)
    for name, content in [
        ("empty.idx", ""),
        ("header_only.scidx", "chrom\tindex\tforward\treverse\tvalue\n"),
        ("empty.gff", "##gff-version 3\n"),
        ("empty.bed", "# header\ntrack name=empty\n"),
    ]:
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        assert list(iter_reads_chromosomes(p)) == []


# ---------------------------------------------------------------------------
# write_scidx, write_called_peaks / read_called_peaks, read_replicate_peaks
# ---------------------------------------------------------------------------


def test_scidx_and_peak_io_roundtrips(tmp_path: Path) -> None:
    cr = ChromosomeReads(
        chrom="chr1",
        fwd_pos=np.array([100, 150], dtype=np.int64),
        fwd_cnt=np.array([10, 4], dtype=np.int64),
        rev_pos=np.array([150, 200], dtype=np.int64),
        rev_cnt=np.array([6, 12], dtype=np.int64),
    )
    scidx_path = write_scidx([cr], tmp_path / "out.scidx.gz")
    reloaded = list(iter_reads_chromosomes(scidx_path))
    assert len(reloaded) == 1
    assert np.array_equal(reloaded[0].fwd_pos, cr.fwd_pos)
    assert np.array_equal(reloaded[0].fwd_cnt, cr.fwd_cnt)
    assert np.array_equal(reloaded[0].rev_pos, cr.rev_pos)
    assert np.array_equal(reloaded[0].rev_cnt, cr.rev_cnt)

    peaks = [
        CalledPeak("chr1", "+", 110, 100, 120, 42.0, stddev=2.5, height=3.14),
        CalledPeak("chr1", "-", 145, 135, 155, 37.5, stddev=1.25, height=2.71),
    ]
    for fmt, suffix in [
        ("gff", "peaks.gff"),
        ("gff", "peaks.gff.gz"),
        ("bed", "peaks.bed"),
        ("narrowpeak", "peaks.narrowPeak"),
        ("txt", "peaks.txt"),
    ]:
        out_p = write_called_peaks(peaks, tmp_path / suffix, fmt=fmt)
        back = read_called_peaks(out_p)
        assert len(back) == 2
        assert back[0].chrom == "chr1"
        assert back[0].strand == "+"
        assert back[0].start == 100
        assert back[0].end == 120
        assert back[0].value == pytest.approx(42.0)
        assert back[1].strand == "-"
        assert back[1].start == 135
        assert back[1].end == 155
        if fmt == "gff":
            assert back[0].stddev == pytest.approx(2.5)
            assert back[0].height == pytest.approx(3.14)

    # read_replicate_peaks on cwpair GFF (both int and legacy float cw_distance) & TXT
    cw_gff = tmp_path / "S_rep1.gff"
    cw_gff.write_text(
        "chr1\tcwpair\t.\t125\t126\t80\t.\t.\tcw_distance=35\n"
        "chr1\tcwpair\t.\t500\t501\t60\t.\t.\tcw_distance=34.0\n",
        encoding="utf-8",
    )
    rpeaks = read_replicate_peaks(cw_gff, replicate_id=1)
    assert len(rpeaks) == 2
    assert rpeaks[0].midpoint == 125
    assert rpeaks[0].distance == 35
    assert rpeaks[1].midpoint == 500
    assert rpeaks[1].distance == 34
    assert rpeaks[0].replicate_id == 1

    cw_txt = tmp_path / "S_rep2.txt"
    cw_txt.write_text(
        "chrom\tstart\tend\tvalue\tcw_distance\n"
        "chr1\t125\t126\t80\t35\n",
        encoding="utf-8",
    )
    rpeaks2 = read_replicate_peaks(cw_txt, replicate_id=2)
    assert len(rpeaks2) == 1
    assert rpeaks2[0].midpoint == 125
    assert rpeaks2[0].distance == 35

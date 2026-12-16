"""Comprehensive tests for direct-BAM/CRAM/SAM and genomic file I/O (`genetrack.io`)."""

from __future__ import annotations

import gzip
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from genetrack.io import (
    PeakStreamWriter,
    ScIdxStreamWriter,
    _has_alignment_index,
    _iter_bgzf_chunks,
    _iter_sam_text,
    _iter_uncompressed_bam_stream,
    _parse_bam_header,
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
    # Unstranded dyads on '+': Pair A (199), Pair B (524), Pair C (1049; proper_pair=False)
    assert rmid["chr1"] == ({199: 1, 524: 1, 1049: 1}, {})

    rmid_pp = _cr_to_dicts(
        list(iter_bam_chromosomes(bam, read_mode="midpoint", proper_pair=True))
    )
    assert rmid_pp["chr1"] == ({199: 1, 524: 1}, {})  # pairC excluded when proper_pair=True

    rmid_str = _cr_to_dicts(
        list(
            iter_bam_chromosomes(
                bam, read_mode="midpoint", midpoint_stranded=True, proper_pair=True
            )
        )
    )
    assert rmid_str["chr1"] == ({199: 1}, {524: 1})

    rmid_str_alias = _cr_to_dicts(
        list(iter_bam_chromosomes(bam, read_mode="midpoint-stranded", proper_pair=True))
    )
    assert rmid_str_alias["chr1"] == ({199: 1}, {524: 1})

    # Insert size bounds: only Pair B (|tlen|=150) falls in [120, 180]
    rins = _cr_to_dicts(
        list(iter_bam_chromosomes(bam, read_mode="read1", min_insert=120, max_insert=180))
    )
    assert rins["chr1"] == ({}, {599: 1})

    with pytest.raises(ValueError, match="read_mode"):
        list(iter_bam_chromosomes(bam, read_mode="invalid"))


def test_pe_midpoint_dovetail_contained_and_all_scanners_parity(tmp_path: Path) -> None:
    """Dove-tailed/contained pairs, mate-unmapped filter, and R1 strand bit across all scanners."""
    seq = "A" * 50
    qual = "I" * 50
    # Pair D1 (dove-tailed/contained): R1 rev (flag 83) at 100 (covers 100..149),
    #   R2 fwd (flag 163) at 105 (covers 105..154), template [100..154], tlen = -55.
    #   left1 = min(100, 105) = 100 -> midpoint = (100*2 + 55 - 1)//2 = 127.
    # Pair D2 (dove-tailed with positive tlen on rev R1): R1 rev (flag 83) at 200,
    #   R2 fwd (flag 163) at 205, tlen = +55 -> midpoint = 227, R1 strand = '-'.
    # Pair M_unmap: mate unmapped (flag 0x1|0x8|0x40 = 73) with non-zero tlen -> excluded!
    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:10000",
        f"dove1\t83\tchr1\t100\t60\t50M\t=\t105\t-55\t{seq}\t{qual}",
        f"dove1\t163\tchr1\t105\t60\t50M\t=\t100\t55\t{seq}\t{qual}",
        f"dove2\t83\tchr1\t200\t60\t50M\t=\t205\t55\t{seq}\t{qual}",
        f"dove2\t163\tchr1\t205\t60\t50M\t=\t200\t-55\t{seq}\t{qual}",
        f"mate_unmap\t73\tchr1\t400\t60\t50M\t=\t400\t100\t{seq}\t{qual}",
    ]
    bam = _sam_to_bam("\n".join(sam_lines) + "\n", tmp_path / "dove.bam", sort=True)
    sam_path = bam.with_suffix(".sam")

    # Default unstranded midpoint: both in fwd, mate_unmap excluded
    res_unstr = _cr_to_dicts(list(iter_bam_chromosomes(bam, read_mode="midpoint")))
    assert res_unstr["chr1"] == ({127: 1, 227: 1}, {})

    # Stranded midpoint: uses R1's 0x10 bit (both are reverse!), NOT tlen < 0
    res_str = _cr_to_dicts(
        list(iter_bam_chromosomes(bam, read_mode="midpoint", midpoint_stranded=True))
    )
    assert res_str["chr1"] == ({}, {127: 1, 227: 1})

    # Verify exact parity with pure-Python BAM scanner and text SAM scanner
    for mode_id, expected in ((3, res_unstr), (4, res_str)):
        with bam.open("rb") as fh:
            res_py = _cr_to_dicts(
                list(
                    _iter_uncompressed_bam_stream(
                        _iter_bgzf_chunks(fh),
                        read_mode_id=mode_id,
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
        assert res_py == expected

        res_sam = _cr_to_dicts(
            list(
                _iter_sam_text(
                    sam_path,
                    read_mode_id=mode_id,
                    min_mapq=0,
                    reject_flags=0xF04,
                    require_proper_pair=False,
                    min_insert=-1,
                    max_insert=-1,
                    shift=0,
                    chrom=None,
                )
            )
        )
        assert res_sam == expected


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


# ---------------------------------------------------------------------------
# Memory hardening: periodic compaction parity, indexed BAM without @HD SO,
# and streaming output writers (PeakStreamWriter, ScIdxStreamWriter)
# ---------------------------------------------------------------------------


def test_periodic_compaction_parity_bam_scidx_bed_gff(tmp_path: Path) -> None:
    """Periodic compaction (compact_threshold=25) matches default across all formats."""
    rng = np.random.default_rng(2025)
    seq = "A" * 50
    qual = "I" * 50

    # 1. Sorted BAM & SAM text (forces multiple compactions + boundary-straddling rev reads)
    sam_sorted_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:50000",
        "@SQ\tSN:chr2\tLN:50000",
    ]
    for chrom in ("chr1", "chr2"):
        # Clustered positions with duplicates so compaction merges overlapping positions
        raw_pos = np.sort(rng.integers(100, 1000, size=240))
        for i, p in enumerate(raw_pos):
            flag = 16 if (i % 2 == 1) else 0
            cigar = "20M" if (i % 3 == 0) else "50M"
            s = "A" * (20 if cigar == "20M" else 50)
            q = "I" * len(s)
            sam_sorted_lines.append(
                f"sr_{chrom}_{i}\t{flag}\t{chrom}\t{int(p)}\t60\t{cigar}\t*\t0\t0\t{s}\t{q}"
            )
    sorted_bam = _sam_to_bam(
        "\n".join(sam_sorted_lines) + "\n", tmp_path / "compact_sorted.bam", sort=True
    )
    sorted_sam = sorted_bam.with_suffix(".sam")

    ref_sorted = _cr_to_dicts(list(iter_bam_chromosomes(sorted_bam)))
    cmp_sorted = _cr_to_dicts(list(iter_bam_chromosomes(sorted_bam, compact_threshold=25)))
    assert cmp_sorted == ref_sorted

    # Also verify pure-Python BAM scanner + small chunks + compact_threshold=25
    with sorted_bam.open("rb") as fh:
        cmp_sorted_py = _cr_to_dicts(
            list(
                _iter_uncompressed_bam_stream(
                    _iter_bgzf_chunks(fh, batch_target_bytes=4096),
                    read_mode_id=0,
                    min_mapq=0,
                    reject_flags=0xF04,
                    require_proper_pair=False,
                    min_insert=-1,
                    max_insert=-1,
                    shift=0,
                    chrom=None,
                    use_numba=False,
                    compact_threshold=25,
                )
            )
        )
    assert cmp_sorted_py == ref_sorted

    # Verify _iter_sam_text on sorted SAM with compact_threshold=25
    cmp_sam_sorted = _cr_to_dicts(
        list(
            _iter_sam_text(
                sorted_sam,
                read_mode_id=0,
                min_mapq=0,
                reject_flags=0xF04,
                require_proper_pair=False,
                min_insert=-1,
                max_insert=-1,
                shift=0,
                chrom=None,
                compact_threshold=25,
            )
        )
    )
    assert cmp_sam_sorted == ref_sorted

    # 2. Unsorted / interleaved BAM & SAM text with compact_threshold=25
    unsorted_records: list[str] = []
    for i in range(260):
        chrom = ("chr1", "chr2", "chr3")[i % 3]
        p = int(rng.integers(50, 120))  # heavy duplicate positions
        flag = 16 if (i % 2 == 1) else 0
        unsorted_records.append(
            f"ur_{i}\t{flag}\t{chrom}\t{p}\t60\t50M\t*\t0\t0\t{seq}\t{qual}"
        )
    rng.shuffle(unsorted_records)
    unsorted_sam_text = (
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:chr1\tLN:10000\n"
        "@SQ\tSN:chr2\tLN:10000\n"
        "@SQ\tSN:chr3\tLN:10000\n"
        + "\n".join(unsorted_records)
        + "\n"
    )
    unsorted_bam = _sam_to_bam(unsorted_sam_text, tmp_path / "compact_unsorted.bam", sort=False)
    unsorted_sam = unsorted_bam.with_suffix(".sam")

    ref_unsorted = _cr_to_dicts(list(iter_bam_chromosomes(unsorted_bam)))
    cmp_unsorted = _cr_to_dicts(
        list(iter_bam_chromosomes(unsorted_bam, compact_threshold=25))
    )
    assert cmp_unsorted == ref_unsorted

    cmp_sam_unsorted = _cr_to_dicts(
        list(
            _iter_sam_text(
                unsorted_sam,
                read_mode_id=0,
                min_mapq=0,
                reject_flags=0xF04,
                require_proper_pair=False,
                min_insert=-1,
                max_insert=-1,
                shift=0,
                chrom=None,
                compact_threshold=25,
            )
        )
    )
    assert cmp_sam_unsorted == ref_unsorted

    # 3. Unsorted / interleaved scIDX with duplicate coordinates across transitions
    idx_lines = ["chrom\tindex\tforward\treverse\tvalue"]
    for i in range(250):
        chrom = ("chr1", "chr2", "chr1", "chr3")[i % 4]
        p = int(rng.integers(10, 80))
        f = int(rng.integers(0, 5))
        r = int(rng.integers(0, 5))
        idx_lines.append(f"{chrom}\t{p}\t{f}\t{r}\t{f + r}")
    idx_path = tmp_path / "interleaved.scidx"
    idx_path.write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    ref_idx = _cr_to_dicts(list(iter_reads_chromosomes(idx_path)))
    cmp_idx = _cr_to_dicts(list(iter_reads_chromosomes(idx_path, compact_threshold=25)))
    assert cmp_idx == ref_idx

    # 4. Unsorted / interleaved BED with duplicate positions
    bed_lines = ["track name=interleaved"]
    for i in range(250):
        chrom = ("chr2", "chr1", "chr2", "chr3")[i % 4]
        s0 = int(rng.integers(10, 80))
        strand = "-" if (i % 2 == 1) else "+"
        bed_lines.append(f"{chrom}\t{s0}\t{s0 + 30}\tr{i}\t60\t{strand}")
    bed_path = tmp_path / "interleaved.bed"
    bed_path.write_text("\n".join(bed_lines) + "\n", encoding="utf-8")

    ref_bed = _cr_to_dicts(list(iter_reads_chromosomes(bed_path)))
    cmp_bed = _cr_to_dicts(list(iter_reads_chromosomes(bed_path, compact_threshold=25)))
    assert cmp_bed == ref_bed

    # 5. Unsorted / interleaved GFF with '.' and float scores
    gff_lines = ["##gff-version 3"]
    for i in range(250):
        chrom = ("chr1", "chr3", "chr2", "chr1")[i % 4]
        st = int(rng.integers(10, 80))
        strand = "-" if (i % 3 == 0) else "+"
        score = "." if (i % 5 == 0) else f"{(i % 4) + 1.2:.1f}"
        gff_lines.append(f"{chrom}\tsrc\tread\t{st}\t{st + 25}\t{score}\t{strand}\t.\tID={i}")
    gff_path = tmp_path / "interleaved.gff"
    gff_path.write_text("\n".join(gff_lines) + "\n", encoding="utf-8")

    ref_gff = _cr_to_dicts(list(iter_reads_chromosomes(gff_path)))
    cmp_gff = _cr_to_dicts(list(iter_reads_chromosomes(gff_path, compact_threshold=25)))
    assert cmp_gff == ref_gff


def test_indexed_bam_without_hd_so_coordinate_streams(tmp_path: Path) -> None:
    """An indexed BAM lacking `@HD SO:coordinate` still streams per chromosome."""
    samtools = _samtools()
    seq = "ACGT" * 25  # 100 bp -> multi-BGZF blocks across chr1 and chr2
    qual = "I" * 100
    # Intentionally omit SO:coordinate (use SO:unknown) while records are coordinate-sorted
    sam_lines = [
        "@HD\tVN:1.6\tSO:unknown",
        "@SQ\tSN:chr1\tLN:500000",
        "@SQ\tSN:chr2\tLN:500000",
    ]
    for chrom in ("chr1", "chr2"):
        for i in range(900):
            pos1 = 100 + i * 50
            sam_lines.append(
                f"r_{chrom}_{i:04d}\t0\t{chrom}\t{pos1}\t60\t100M\t*\t0\t0\t{seq}\t{qual}"
            )
    bam = _sam_to_bam(
        "\n".join(sam_lines) + "\n", tmp_path / "no_so_indexed.bam", sort=False, index=True
    )
    assert _has_alignment_index(bam)

    # Confirm header itself does NOT declare SO:coordinate
    with bam.open("rb") as fh:
        _refs, header_sorted, _rem = _parse_bam_header(_iter_bgzf_chunks(fh, batch_target_bytes=16384))
    assert header_sorted is False

    # Prove streaming: with has_index=True, chr1 is yielded BEFORE all chunks are consumed!
    with bam.open("rb") as fh:
        all_chunks = list(_iter_bgzf_chunks(fh, batch_target_bytes=16384))
    assert len(all_chunks) >= 6

    consumed_streaming = 0

    def _counting_chunks():
        nonlocal consumed_streaming
        for ch in all_chunks:
            consumed_streaming += 1
            yield ch

    stream_gen = _iter_uncompressed_bam_stream(
        _counting_chunks(),
        read_mode_id=0,
        min_mapq=0,
        reject_flags=0xF04,
        require_proper_pair=False,
        min_insert=-1,
        max_insert=-1,
        shift=0,
        chrom=None,
        has_index=True,
    )
    first_cr = next(stream_gen)
    assert first_cr.chrom == "chr1"
    assert first_cr.fwd_pos.size == 900
    assert consumed_streaming < len(all_chunks), (
        f"Expected chr1 to stream before EOF, but consumed {consumed_streaming}/{len(all_chunks)} chunks"
    )
    rest = list(stream_gen)
    assert len(rest) == 1 and rest[0].chrom == "chr2" and rest[0].fwd_pos.size == 900

    # End-to-end iter_bam_chromosomes detects the .bai automatically
    crs = list(iter_bam_chromosomes(bam))
    assert [c.chrom for c in crs] == ["chr1", "chr2"]
    assert all(c.fwd_pos.size == 900 for c in crs)


def test_streaming_writers_scidx_and_peaks(tmp_path: Path) -> None:
    """ScIdxStreamWriter and PeakStreamWriter match bulk writers byte-for-byte."""
    crs = [
        ChromosomeReads(
            chrom="chr1",
            fwd_pos=np.array([10, 20, 30, 50, 70, 90, 110, 130], dtype=np.int64),
            fwd_cnt=np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64),
            rev_pos=np.array([15, 20, 40, 50, 80, 100, 130, 140], dtype=np.int64),
            rev_cnt=np.array([9, 8, 7, 6, 5, 4, 3, 2], dtype=np.int64),
        ),
        ChromosomeReads(
            chrom="chr2",
            fwd_pos=np.array([5, 10], dtype=np.int64),
            fwd_cnt=np.array([3, 4], dtype=np.int64),
            rev_pos=np.empty(0, dtype=np.int64),
            rev_cnt=np.empty(0, dtype=np.int64),
        ),
        ChromosomeReads(
            chrom="chr3",
            fwd_pos=np.empty(0, dtype=np.int64),
            fwd_cnt=np.empty(0, dtype=np.int64),
            rev_pos=np.array([25, 35], dtype=np.int64),
            rev_cnt=np.array([6, 7], dtype=np.int64),
        ),
    ]
    bulk_idx = write_scidx(crs, tmp_path / "bulk.scidx")
    stream_idx = tmp_path / "stream.scidx"
    with ScIdxStreamWriter(stream_idx, include_header=True, chunk_size=3) as sw:
        for cr in crs:
            sw.write_chromosome(cr)
    assert stream_idx.read_bytes() == bulk_idx.read_bytes()

    # PeakStreamWriter: write_peaks vs write_arrays across all formats + running narrowPeak index
    peaks_c1 = [
        CalledPeak("chr1", "+", 100, 90, 110, 20.0, stddev=1.5, height=2.25),
        CalledPeak("chr1", "-", 105, 95, 115, 18.5, stddev=2.0, height=1.75),
    ]
    peaks_c2 = [
        CalledPeak("chr2", "+", 5, 1, 15, 1200.0, stddev=0.5, height=99.125),
        CalledPeak("chr2", "-", 200, 190, 210, 7.0, stddev=0.0, height=0.8),
    ]
    all_peaks = peaks_c1 + peaks_c2

    for fmt, ext in [
        ("gff", "gff"),
        ("gff3", "gff3"),
        ("bed", "bed"),
        ("narrowpeak", "narrowPeak"),
        ("txt", "txt"),
    ]:
        bulk_p = write_called_peaks(all_peaks, tmp_path / f"bulk.{ext}", fmt=fmt)

        # write_peaks streamed per chromosome
        sp_path = tmp_path / f"stream_peaks.{ext}"
        with PeakStreamWriter(sp_path, fmt=fmt, chunk_size=1) as pw:
            n1 = pw.write_peaks(peaks_c1)
            n2 = pw.write_peaks(peaks_c2)
            assert n1 == 2 and n2 == 2
            assert pw.total_written == 4
        assert sp_path.read_bytes() == bulk_p.read_bytes()

        # write_arrays streamed per chromosome (uint8 strand codes 0='+', 1='-')
        sa_path = tmp_path / f"stream_arrays.{ext}"
        with PeakStreamWriter(sa_path, fmt=fmt, chunk_size=1) as pw:
            for chrom, p_list in (("chr1", peaks_c1), ("chr2", peaks_c2)):
                pw.write_arrays(
                    chrom,
                    np.array([0 if p.strand == "+" else 1 for p in p_list], dtype=np.uint8),
                    np.array([p.index for p in p_list], dtype=np.int64),
                    np.array([p.start for p in p_list], dtype=np.int64),
                    np.array([p.end for p in p_list], dtype=np.int64),
                    np.array([p.value for p in p_list], dtype=np.float64),
                    np.array([p.stddev for p in p_list], dtype=np.float64),
                    np.array([p.height for p in p_list], dtype=np.float64),
                )
            assert pw.total_written == 4
        assert sa_path.read_bytes() == bulk_p.read_bytes()

        if fmt == "narrowpeak":
            lines = sa_path.read_text(encoding="utf-8").splitlines()
            names = [ln.split("\t")[3] for ln in lines]
            assert names == ["peak_1", "peak_2", "peak_3", "peak_4"]

    # Gzipped PeakStreamWriter roundtrip
    gz_path = tmp_path / "stream.gff.gz"
    with PeakStreamWriter(gz_path, fmt="gff") as pw:
        pw.write_peaks(all_peaks)
    assert len(read_called_peaks(gz_path)) == 4


def test_gff_index_clamped_roundtrip_stats_and_zero_length_bed(tmp_path: Path) -> None:
    """Verify GFF index= roundtrip on start=1 clamped peaks, optional stats, and 0-length BED."""
    clamped_peak = CalledPeak(
        chrom="chr1",
        strand="+",
        index=3,
        start=1,
        end=13,
        value=25.0,
        stddev=0.8,
        height=4.2,
        explicit_index=True,
        neg_log10_pvalue=12.3456,
        neg_log10_qvalue=10.5678,
    )
    plain_peak = CalledPeak(
        chrom="chr1",
        strand="-",
        index=500,
        start=495,
        end=515,
        value=35.0,
        stddev=1.1,
        height=5.0,
        explicit_index=True,
    )
    peaks = [clamped_peak, plain_peak]

    for fmt, ext in (("gff", "gff"), ("narrowpeak", "narrowPeak")):
        p_bulk = write_called_peaks(peaks, tmp_path / f"stats_bulk.{ext}", fmt=fmt)
        p_arr = tmp_path / f"stats_arr.{ext}"
        with PeakStreamWriter(p_arr, fmt=fmt) as pw:
            pw.write_arrays(
                "chr1",
                np.array([0, 1], dtype=np.uint8),
                np.array([3, 500], dtype=np.int64),
                np.array([1, 495], dtype=np.int64),
                np.array([13, 515], dtype=np.int64),
                np.array([25.0, 35.0], dtype=np.float64),
                np.array([0.8, 1.1], dtype=np.float64),
                np.array([4.2, 5.0], dtype=np.float64),
                neg_log10_pvalues=np.array([12.3456, -1.0], dtype=np.float64),
                neg_log10_qvalues=np.array([10.5678, -1.0], dtype=np.float64),
            )
        assert p_arr.read_bytes() == p_bulk.read_bytes()

        back = read_called_peaks(p_bulk)
        assert len(back) == 2
        assert back[0].index == 3
        assert back[0].midpoint == 3
        assert back[0].start == 1
        assert back[0].end == 13
        assert back[0].explicit_index is True
        assert back[0].center2 == 6
        assert back[0].neg_log10_pvalue == pytest.approx(12.3456, abs=1e-4)
        assert back[0].neg_log10_qvalue == pytest.approx(10.5678, abs=1e-4)

        assert back[1].index == 500
        assert back[1].midpoint == 500
        assert back[1].explicit_index is True
        assert back[1].neg_log10_pvalue == -1.0
        assert back[1].neg_log10_qvalue == -1.0

    # Legacy GFF without index= preserves odd-width center2 = start + end
    legacy_gff = tmp_path / "legacy.gff"
    legacy_gff.write_text(
        "chr1\tgenetrack\t.\t100\t121\t30\t+\t.\tstddev=1.0\n"
        "chr1\tgenetrack\t.\t135\t156\t30\t-\t.\tstddev=1.0\n",
        encoding="utf-8",
    )
    leg = read_called_peaks(legacy_gff)
    assert leg[0].explicit_index is False
    assert leg[0].index == 110
    assert leg[0].center2 == 221
    assert leg[1].center2 == 291
    assert (leg[0].center2 + leg[1].center2) // 4 == 128

    # 0-length BED (end1 <= start0) in both read_called_peaks and read_replicate_peaks
    zero_bed = tmp_path / "zero_len.bed"
    zero_bed.write_text(
        "chr1\t100\t100\tp1\t25\t+\n"
        "chr1\t200\t195\tp2\t10\t-\n",
        encoding="utf-8",
    )
    called_z = read_called_peaks(zero_bed)
    assert len(called_z) == 2
    assert (called_z[0].start, called_z[0].end, called_z[0].midpoint) == (101, 101, 101)
    assert (called_z[1].start, called_z[1].end, called_z[1].midpoint) == (201, 201, 201)

    rep_z = read_replicate_peaks(zero_bed, replicate_id=1)
    assert len(rep_z) == 2
    assert rep_z[0].midpoint == 101
    assert rep_z[1].midpoint == 201


def test_gff_local_bg_roundtrip_and_omission(tmp_path: Path) -> None:
    """Verify GFF ;bg= serialization, ordering, roundtrip, and omission when local_bg < 0."""
    # 1. Synthetic peaks with default local_bg=-1.0 omit ;bg=
    synth_peaks = [
        CalledPeak("chr1", "+", 100, 90, 110, 20.0, stddev=1.5, height=2.25),
        CalledPeak("chr1", "-", 200, 190, 210, 15.0, stddev=1.0, height=1.75),
    ]
    no_bg_gff = write_called_peaks(synth_peaks, tmp_path / "no_bg.gff", fmt="gff")
    no_bg_text = no_bg_gff.read_text(encoding="utf-8")
    assert ";bg=" not in no_bg_text
    no_bg_back = read_called_peaks(no_bg_gff)
    assert [p.local_bg for p in no_bg_back] == [-1.0, -1.0]

    # 2. Peaks with local_bg >= 0.0 (including 0.0) without p/q values, mixed with local_bg=-1.0
    bg_only_peaks = [
        CalledPeak("chr1", "+", 100, 90, 110, 25.0, stddev=1.2, height=3.5, local_bg=0.456789),
        CalledPeak("chr1", "-", 200, 190, 210, 18.0, stddev=0.5, height=2.1, local_bg=0.0),
        CalledPeak("chr1", "+", 300, 290, 310, 10.0, stddev=0.0, height=1.0, local_bg=-1.0),
    ]
    bg_bulk = write_called_peaks(bg_only_peaks, tmp_path / "bg_only_bulk.gff", fmt="gff")
    bg_arr = tmp_path / "bg_only_arr.gff"
    with PeakStreamWriter(bg_arr, fmt="gff") as pw:
        pw.write_arrays(
            "chr1",
            np.array([0, 1, 0], dtype=np.uint8),
            np.array([100, 200, 300], dtype=np.int64),
            np.array([90, 190, 290], dtype=np.int64),
            np.array([110, 210, 310], dtype=np.int64),
            np.array([25.0, 18.0, 10.0], dtype=np.float64),
            np.array([1.2, 0.5, 0.0], dtype=np.float64),
            np.array([3.5, 2.1, 1.0], dtype=np.float64),
            local_bgs=np.array([0.456789, 0.0, -1.0], dtype=np.float64),
        )
    assert bg_arr.read_bytes() == bg_bulk.read_bytes()

    lines = bg_bulk.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith(";index=100;bg=0.456789")
    assert lines[1].endswith(";index=200;bg=0.000000")
    assert lines[2].endswith(";index=300")
    assert ";bg=" not in lines[2]

    bg_back = read_called_peaks(bg_bulk)
    assert bg_back[0].local_bg == pytest.approx(0.456789, abs=1e-6)
    assert bg_back[1].local_bg == pytest.approx(0.0, abs=1e-6)
    assert bg_back[2].local_bg == -1.0

    # Constant-strand write_arrays with local_bgs matches write_peaks byte-for-byte
    const_peaks = [
        CalledPeak("chr1", "+", 50, 40, 60, 12.0, stddev=0.25, height=1.5, local_bg=1.25),
        CalledPeak("chr1", "+", 150, 140, 160, 22.0, stddev=0.75, height=2.5, local_bg=-1.0),
    ]
    const_bulk = write_called_peaks(const_peaks, tmp_path / "const_bulk.gff", fmt="gff")
    const_arr = tmp_path / "const_arr.gff"
    with PeakStreamWriter(const_arr, fmt="gff") as pw:
        pw.write_arrays(
            "chr1",
            "+",
            np.array([50, 150], dtype=np.int64),
            np.array([40, 140], dtype=np.int64),
            np.array([60, 160], dtype=np.int64),
            np.array([12.0, 22.0], dtype=np.float64),
            np.array([0.25, 0.75], dtype=np.float64),
            np.array([1.5, 2.5], dtype=np.float64),
            local_bgs=np.array([1.25, -1.0], dtype=np.float64),
        )
    assert const_arr.read_bytes() == const_bulk.read_bytes()

    # 3. Peaks with local_bg AND pvalue/qvalue: ;bg= appears after index= and before pvalue=
    stats_bg_peaks = [
        CalledPeak(
            "chr1",
            "+",
            500,
            490,
            510,
            50.0,
            stddev=1.0,
            height=4.0,
            neg_log10_pvalue=25.1234,
            neg_log10_qvalue=23.5678,
            local_bg=0.875,
        ),
        CalledPeak(
            "chr1",
            "-",
            600,
            590,
            610,
            30.0,
            stddev=1.5,
            height=2.5,
            neg_log10_pvalue=10.0,
            neg_log10_qvalue=9.25,
            local_bg=-1.0,
        ),
    ]
    sb_bulk = write_called_peaks(stats_bg_peaks, tmp_path / "stats_bg_bulk.gff", fmt="gff")
    sb_arr = tmp_path / "stats_bg_arr.gff"
    with PeakStreamWriter(sb_arr, fmt="gff") as pw:
        pw.write_arrays(
            "chr1",
            np.array([0, 1], dtype=np.uint8),
            np.array([500, 600], dtype=np.int64),
            np.array([490, 590], dtype=np.int64),
            np.array([510, 610], dtype=np.int64),
            np.array([50.0, 30.0], dtype=np.float64),
            np.array([1.0, 1.5], dtype=np.float64),
            np.array([4.0, 2.5], dtype=np.float64),
            neg_log10_pvalues=np.array([25.1234, 10.0], dtype=np.float64),
            neg_log10_qvalues=np.array([23.5678, 9.25], dtype=np.float64),
            local_bgs=np.array([0.875, -1.0], dtype=np.float64),
        )
    assert sb_arr.read_bytes() == sb_bulk.read_bytes()

    sb_lines = sb_bulk.read_text(encoding="utf-8").splitlines()
    assert sb_lines[0].endswith(";index=500;bg=0.875000;pvalue=25.1234;qvalue=23.5678")
    assert sb_lines[1].endswith(";index=600;pvalue=10.0000;qvalue=9.2500")
    assert ";bg=" not in sb_lines[1]

    sb_back = read_called_peaks(sb_bulk)
    assert sb_back[0].local_bg == pytest.approx(0.875, abs=1e-6)
    assert sb_back[0].neg_log10_pvalue == pytest.approx(25.1234, abs=1e-4)
    assert sb_back[0].neg_log10_qvalue == pytest.approx(23.5678, abs=1e-4)
    assert sb_back[1].local_bg == -1.0
    assert sb_back[1].neg_log10_pvalue == pytest.approx(10.0, abs=1e-4)
    assert sb_back[1].neg_log10_qvalue == pytest.approx(9.25, abs=1e-4)


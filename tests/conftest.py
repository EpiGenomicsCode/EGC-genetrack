"""Shared pytest fixtures and deterministic toy data generators for EGC-genetrack."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import pytest

DATA_DIR = Path(__file__).parent / "data"
SAMTOOLS = shutil.which("samtools") or "/opt/homebrew/bin/samtools"

DEFAULT_CONTIGS = [
    ("chr1", 20000),
    ("chr2", 20000),
    ("chr3", 5000),
]


def _cigar_ref_len(cigar: str) -> int:
    """Compute reference-consuming length of a SAM CIGAR string."""
    total = 0
    num = 0
    for ch in cigar:
        if ch.isdigit():
            num = num * 10 + int(ch)
        else:
            if ch in ("M", "D", "N", "=", "X"):
                total += num
            num = 0
    return total


def _cigar_query_len(cigar: str) -> int:
    """Compute query-consuming length of a SAM CIGAR string."""
    total = 0
    num = 0
    for ch in cigar:
        if ch.isdigit():
            num = num * 10 + int(ch)
        else:
            if ch in ("M", "I", "S", "=", "X"):
                total += num
            num = 0
    return total


def write_bam_from_sam_records(
    records: list[tuple[str, int, str, int, int, str, str, int, int]],
    output_bam: Path,
    contigs: list[tuple[str, int]] = DEFAULT_CONTIGS,
    *,
    sort_and_index: bool = True,
) -> Path:
    """Build a valid BAM (optionally coordinate-sorted + .bai indexed) via samtools.

    Each record is:
      (qname, flag, rname, pos_1based, mapq, cigar, rnext, pnext, tlen)
    """
    output_bam = Path(output_bam)
    output_bam.parent.mkdir(parents=True, exist_ok=True)
    header_lines = ["@HD\tVN:1.6\tSO:unsorted"]
    for cname, clen in contigs:
        header_lines.append(f"@SQ\tSN:{cname}\tLN:{clen}")

    sam_lines = list(header_lines)
    for qname, flag, rname, pos, mapq, cigar, rnext, pnext, tlen in records:
        if cigar == "*":
            seq = "A" * 50
            qual = "I" * 50
        else:
            qlen = max(1, _cigar_query_len(cigar))
            seq = "A" * qlen
            qual = "I" * qlen
        sam_lines.append(
            f"{qname}\t{flag}\t{rname}\t{pos}\t{mapq}\t{cigar}\t{rnext}\t{pnext}\t{tlen}\t{seq}\t{qual}"
        )
    sam_text = "\n".join(sam_lines) + "\n"

    if sort_and_index:
        unsorted = output_bam.with_suffix(".unsorted.bam")
        try:
            subprocess.run(
                [SAMTOOLS, "view", "-bS", "-o", str(unsorted), "-"],
                input=sam_text.encode("ascii"),
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [SAMTOOLS, "sort", "-o", str(output_bam), str(unsorted)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [SAMTOOLS, "index", str(output_bam)],
                check=True,
                capture_output=True,
            )
        finally:
            if unsorted.exists():
                unsorted.unlink()
    else:
        subprocess.run(
            [SAMTOOLS, "view", "-bS", "-o", str(output_bam), "-"],
            input=sam_text.encode("ascii"),
            check=True,
            capture_output=True,
        )
    return output_bam


def write_scidx_file(
    counts_by_chrom: dict[str, dict[int, list[int]]],
    output_path: Path,
    contig_order: list[str] | None = None,
) -> Path:
    """Write a 1-based 5-column scIDX file: chrom, index, forward, reverse, value."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    order = contig_order or list(counts_by_chrom.keys())
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write("# Generated deterministic toy scIDX\n")
        fh.write("chrom\tindex\tforward\treverse\tvalue\n")
        for chrom in order:
            pos_map = counts_by_chrom.get(chrom, {})
            for pos in sorted(pos_map.keys()):
                fwd, rev = pos_map[pos]
                if fwd > 0 or rev > 0:
                    fh.write(f"{chrom}\t{pos}\t{fwd}\t{rev}\t{fwd + rev}\n")
    return output_path


def _add_se_cluster(
    records: list,
    counts: dict[str, dict[int, list[int]]],
    prefix: str,
    chrom: str,
    strand: str,
    pos_counts: dict[int, int],
    *,
    read_len: int = 50,
    mapq: int = 40,
    extra_cigar_map: dict[int, list[str]] | None = None,
) -> None:
    """Append single-end SAM records with exact 1-based 5' ends and update expected scIDX counts."""
    idx = 0
    for five_prime, n_reads in sorted(pos_counts.items()):
        special_cigars = (extra_cigar_map or {}).get(five_prime, [])
        for k in range(n_reads):
            idx += 1
            cigar = special_cigars[k] if k < len(special_cigars) else f"{read_len}M"
            ref_len = _cigar_ref_len(cigar)
            if strand == "+":
                flag = 0
                pos = five_prime
                counts[chrom][five_prime][0] += 1
            else:
                flag = 16
                pos = five_prime - ref_len + 1
                counts[chrom][five_prime][1] += 1
            records.append((f"{prefix}_{idx}", flag, chrom, pos, mapq, cigar, "*", 0, 0))


def build_toy_se_dataset(out_dir: Path) -> tuple[Path, Path]:
    """Generate toy_se.bam (+ .bai) and ground-truth toy_se.scidx (default filter_duplicates=True, min_mapq=0)."""
    records: list = []
    counts: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    # Site 1 on chr1: Watson @ 1000, Crick @ 1035 (cw_distance = +35), includes soft-clip and indel CIGARs
    _add_se_cluster(
        records,
        counts,
        "s1w",
        "chr1",
        "+",
        {998: 3, 999: 6, 1000: 12, 1001: 6, 1002: 3},
        extra_cigar_map={1000: ["5S45M", "3S47M"]},
    )
    _add_se_cluster(
        records,
        counts,
        "s1c",
        "chr1",
        "-",
        {1033: 2, 1034: 6, 1035: 10, 1036: 6, 1037: 2},
        extra_cigar_map={1035: ["20M3D27M", "25M2I25M", "4S46M"]},
    )

    # Site 2 on chr1: Watson @ 5000, Crick @ 5035 (cw_distance = +35)
    _add_se_cluster(records, counts, "s2w", "chr1", "+", {4999: 5, 5000: 15, 5001: 5})
    _add_se_cluster(records, counts, "s2c", "chr1", "-", {5034: 4, 5035: 12, 5036: 4})

    # Site 3 on chr1: Orphan Watson peak @ 9000
    _add_se_cluster(records, counts, "s3w", "chr1", "+", {9000: 10})

    # Site 4 on chr1: Shoulder test (1 read @ 12991, 20 reads @ 13000)
    _add_se_cluster(records, counts, "s4w", "chr1", "+", {12991: 1, 13000: 20})

    # Low-MAPQ cluster @ chr1:15000 (included at min_mapq=0, excluded at min_mapq=10)
    _add_se_cluster(records, counts, "lowq", "chr1", "+", {15000: 4}, mapq=5)

    # Site 5 on chr2: Watson @ 2000, Crick @ 2035 (cw_distance = +35)
    _add_se_cluster(records, counts, "s5w", "chr2", "+", {1999: 4, 2000: 10, 2001: 4})
    _add_se_cluster(records, counts, "s5c", "chr2", "-", {2034: 4, 2035: 10, 2036: 4})

    # Site 6 on chr3: single-coordinate contig (lo == hi == 1000)
    _add_se_cluster(records, counts, "s6w", "chr3", "+", {1000: 8})

    # Filtered-out noise records (NOT added to ground-truth counts for default filter_duplicates=True):
    for i in range(5):
        records.append((f"dup_{i}", 1024, "chr1", 1000, 40, "50M", "*", 0, 0))
    for i in range(3):
        records.append((f"sec_{i}", 256, "chr1", 1000, 40, "50M", "*", 0, 0))
    for i in range(3):
        records.append((f"sup_{i}", 2048, "chr1", 1000, 40, "50M", "*", 0, 0))
    for i in range(2):
        records.append((f"qcfail_{i}", 512, "chr1", 1000, 40, "50M", "*", 0, 0))
    for i in range(2):
        records.append((f"unmapped_{i}", 4, "*", 0, 0, "*", "*", 0, 0))

    bam_path = write_bam_from_sam_records(records, out_dir / "toy_se.bam")
    scidx_path = write_scidx_file(counts, out_dir / "toy_se.scidx", contig_order=["chr1", "chr2", "chr3"])
    return bam_path, scidx_path


def build_toy_pe_dataset(out_dir: Path) -> tuple[Path, dict[str, Path]]:
    """Generate paired-end toy_pe.bam (+ .bai) and ground-truth scIDX for read1, read2, all, and midpoint modes."""
    records: list = []
    counts_r1: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    counts_r2: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    counts_all: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    counts_mid: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    def add_fr_pair(name: str, chrom: str, frag_start: int, frag_len: int, r1_forward: bool, read_len: int = 50) -> None:
        frag_end = frag_start + frag_len - 1
        r_fwd_pos = frag_start
        r_rev_pos = frag_end - read_len + 1
        if r1_forward:
            # R1 forward (99), R2 reverse (147)
            records.append((name, 99, chrom, r_fwd_pos, 40, f"{read_len}M", "=", r_rev_pos, frag_len))
            records.append((name, 147, chrom, r_rev_pos, 40, f"{read_len}M", "=", r_fwd_pos, -frag_len))
            counts_r1[chrom][frag_start][0] += 1
            counts_r2[chrom][frag_end][1] += 1
            counts_all[chrom][frag_start][0] += 1
            counts_all[chrom][frag_end][1] += 1
            mid = ((frag_start) * 2 + frag_len - 1) // 2
            counts_mid[chrom][mid][0] += 1
        else:
            # R1 reverse (83), R2 forward (163)
            records.append((name, 83, chrom, r_rev_pos, 40, f"{read_len}M", "=", r_fwd_pos, -frag_len))
            records.append((name, 163, chrom, r_fwd_pos, 40, f"{read_len}M", "=", r_rev_pos, frag_len))
            counts_r1[chrom][frag_end][1] += 1
            counts_r2[chrom][frag_start][0] += 1
            counts_all[chrom][frag_end][1] += 1
            counts_all[chrom][frag_start][0] += 1
            mid = ((frag_start) * 2 + frag_len - 1) // 2
            counts_mid[chrom][mid][0] += 1

    # Group 1 on chr1: R1 forward @ 1000 (12 pairs), R1 reverse @ 1035 (10 pairs)
    for i in range(12):
        add_fr_pair(f"g1f_{i}", "chr1", 1000, 150, r1_forward=True)
    for i in range(10):
        add_fr_pair(f"g1r_{i}", "chr1", 886, 150, r1_forward=False)  # frag_end = 1035

    # Group 2 on chr2: R1 forward @ 3000 (8 pairs), R1 reverse @ 3035 (8 pairs)
    for i in range(8):
        add_fr_pair(f"g2f_{i}", "chr2", 3000, 120, r1_forward=True)
    for i in range(8):
        add_fr_pair(f"g2r_{i}", "chr2", 2916, 120, r1_forward=False)  # frag_end = 3035

    # 2 duplicate pairs (filtered out when filter_duplicates=True)
    for i in range(2):
        records.append((f"pe_dup_{i}", 1024 | 99, "chr1", 1000, 40, "50M", "=", 1100, 150))
        records.append((f"pe_dup_{i}", 1024 | 147, "chr1", 1100, 40, "50M", "=", 1000, -150))

    # 2 improper pairs (flag=65 / 129, tlen=0): included in read1/read2/all when proper_pair=False, excluded in midpoint
    for i in range(2):
        records.append((f"pe_imp_{i}", 65, "chr1", 6000, 40, "50M", "=", 7000, 0))
        records.append((f"pe_imp_{i}", 129, "chr1", 7000, 40, "50M", "=", 6000, 0))
        counts_r1["chr1"][6000][0] += 1
        counts_r2["chr1"][7000][0] += 1
        counts_all["chr1"][6000][0] += 1
        counts_all["chr1"][7000][0] += 1

    bam_path = write_bam_from_sam_records(records, out_dir / "toy_pe.bam")
    scidx_paths = {
        "read1": write_scidx_file(counts_r1, out_dir / "toy_pe_read1.scidx", ["chr1", "chr2"]),
        "read2": write_scidx_file(counts_r2, out_dir / "toy_pe_read2.scidx", ["chr1", "chr2"]),
        "all": write_scidx_file(counts_all, out_dir / "toy_pe_all.scidx", ["chr1", "chr2"]),
        "midpoint": write_scidx_file(counts_mid, out_dir / "toy_pe_midpoint.scidx", ["chr1", "chr2"]),
    }
    return bam_path, scidx_paths


def build_toy_replicates_bams(out_dir: Path) -> list[Path]:
    """Generate 3 replicate BAMs (+ .bai) with known 3-rep, 2-of-3, and orphan ChIP-exo footprints."""
    rep_specs = [
        # (filename, depth_scale, sites: list[(chrom, w_center, c_center, base_w, base_c)])
        (
            "toy_rep1.bam",
            [
                ("chr1", 1000, 1035, 20, 18),  # all 3 reps
                ("chr1", 5000, 5035, 16, 14),  # rep1 + rep3 only (partial 2-of-3)
                ("chr1", 9000, 9035, 12, 12),  # rep1 orphan
                ("chr2", 2000, 2035, 18, 16),  # all 3 reps
            ],
        ),
        (
            "toy_rep2.bam",
            [
                ("chr1", 1002, 1037, 30, 28),  # all 3 reps (+2 bp jitter, 1.5x depth)
                ("chr2", 2001, 2036, 26, 24),  # all 3 reps
                ("chr2", 8000, 8035, 15, 15),  # rep2 orphan
            ],
        ),
        (
            "toy_rep3.bam",
            [
                ("chr1", 999, 1034, 40, 36),  # all 3 reps (-1 bp jitter, 2x depth)
                ("chr1", 5003, 5038, 30, 28),  # rep1 + rep3 only
                ("chr2", 2000, 2034, 34, 32),  # all 3 reps
                ("chr2", 12000, 12035, 14, 14),  # rep3 orphan
            ],
        ),
    ]
    bams: list[Path] = []
    for fname, sites in rep_specs:
        records: list = []
        counts: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for s_idx, (chrom, w_c, c_c, n_w, n_c) in enumerate(sites):
            _add_se_cluster(
                records,
                counts,
                f"s{s_idx}w",
                chrom,
                "+",
                {w_c - 1: max(1, n_w // 4), w_c: n_w, w_c + 1: max(1, n_w // 4)},
            )
            _add_se_cluster(
                records,
                counts,
                f"s{s_idx}c",
                chrom,
                "-",
                {c_c - 1: max(1, n_c // 4), c_c: n_c, c_c + 1: max(1, n_c // 4)},
            )
        bams.append(write_bam_from_sam_records(records, out_dir / fname))
    return bams


def build_toy_gff_fixtures(out_dir: Path) -> dict[str, Path]:
    """Write deterministic headerless GeneTrack GFF and 3-replicate CWPair GFF fixtures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_gff = out_dir / "toy_genetrack.gff"
    gt_rows = [
        ("chr1", "genetrack", ".", 990, 1010, 30, "+", ".", "stddev=1.12"),
        ("chr1", "genetrack", ".", 1025, 1045, 26, "-", ".", "stddev=1.08"),
        ("chr1", "genetrack", ".", 4990, 5010, 25, "+", ".", "stddev=0.63"),
        ("chr1", "genetrack", ".", 5025, 5045, 20, "-", ".", "stddev=0.63"),
        ("chr1", "genetrack", ".", 8990, 9010, 10, "+", ".", "stddev=0.0"),
        ("chr2", "genetrack", ".", 1990, 2010, 18, "+", ".", "stddev=0.67"),
        ("chr2", "genetrack", ".", 2025, 2045, 18, "-", ".", "stddev=0.67"),
    ]
    with gt_gff.open("w", encoding="utf-8") as fh:
        for row in gt_rows:
            fh.write("\t".join(map(str, row)) + "\n")

    rep_gffs = {
        "toy_cwpair_rep1.gff": [
            ("chr1", "cwpair", ".", 1017, 1018, 56.0, ".", ".", "cw_distance=35"),
            ("chr1", "cwpair", ".", 5017, 5018, 45.0, ".", ".", "cw_distance=35"),
            ("chr1", "cwpair", ".", 9017, 9018, 24.0, ".", ".", "cw_distance=35"),
            ("chr2", "cwpair", ".", 2017, 2018, 36.0, ".", ".", "cw_distance=35"),
            ("chr7", "cwpair", ".", 3000, 3001, 50.0, ".", ".", "cw_distance=35"),
        ],
        "toy_cwpair_rep2.gff": [
            ("chr1", "cwpair", ".", 1019, 1020, 84.0, ".", ".", "cw_distance=35"),
            ("chr2", "cwpair", ".", 2018, 2019, 54.0, ".", ".", "cw_distance=35"),
            ("chr2", "cwpair", ".", 8017, 8018, 30.0, ".", ".", "cw_distance=35"),
            ("chr9", "cwpair", ".", 3002, 3003, 55.0, ".", ".", "cw_distance=35"),
        ],
        "toy_cwpair_rep3.gff": [
            ("chr1", "cwpair", ".", 1016, 1017, 112.0, ".", ".", "cw_distance=35"),
            ("chr1", "cwpair", ".", 5020, 5021, 90.0, ".", ".", "cw_distance=35"),
            ("chr2", "cwpair", ".", 2017, 2018, 72.0, ".", ".", "cw_distance=34"),
            ("chr7", "cwpair", ".", 3003, 3004, 100.0, ".", ".", "cw_distance=35"),
        ],
    }
    paths: dict[str, Path] = {"genetrack_gff": gt_gff}
    for fname, rows in rep_gffs.items():
        p = out_dir / fname
        with p.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write("\t".join(map(str, row)) + "\n")
        paths[fname.replace(".gff", "")] = p
    return paths


def generate_all_toy_data(out_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Generate and commit all deterministic toy data files in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    se_bam, se_scidx = build_toy_se_dataset(out_dir)
    pe_bam, pe_scidx = build_toy_pe_dataset(out_dir)
    rep_bams = build_toy_replicates_bams(out_dir)
    gff_paths = build_toy_gff_fixtures(out_dir)
    result: dict[str, Path] = {
        "toy_se_bam": se_bam,
        "toy_se_scidx": se_scidx,
        "toy_pe_bam": pe_bam,
        "toy_rep1_bam": rep_bams[0],
        "toy_rep2_bam": rep_bams[1],
        "toy_rep3_bam": rep_bams[2],
    }
    for k, v in pe_scidx.items():
        result[f"toy_pe_{k}_scidx"] = v
    result.update(gff_paths)
    return result


@pytest.fixture(scope="session")
def toy_data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def toy_se_bam() -> Path:
    return DATA_DIR / "toy_se.bam"


@pytest.fixture(scope="session")
def toy_se_scidx() -> Path:
    return DATA_DIR / "toy_se.scidx"


@pytest.fixture(scope="session")
def toy_pe_bam() -> Path:
    return DATA_DIR / "toy_pe.bam"


@pytest.fixture(scope="session")
def toy_replicate_bams() -> list[Path]:
    return [DATA_DIR / "toy_rep1.bam", DATA_DIR / "toy_rep2.bam", DATA_DIR / "toy_rep3.bam"]


@pytest.fixture(scope="session")
def toy_genetrack_gff() -> Path:
    return DATA_DIR / "toy_genetrack.gff"


@pytest.fixture(scope="session")
def toy_cwpair_rep_gffs() -> list[Path]:
    return [
        DATA_DIR / "toy_cwpair_rep1.gff",
        DATA_DIR / "toy_cwpair_rep2.gff",
        DATA_DIR / "toy_cwpair_rep3.gff",
    ]

#!/usr/bin/env python3
"""Inspect Pugh Lab Yeast Epigenome Project (YEP) Reb1 datasets (12141 and 12467).

Reports:
1. Complete file tree under data/yep_reb1/{12141,12467}/ with sizes and line counts
   for bundled peak, motif, BED, GFF, tabular, and metadata files.
2. BAM header (@HD, @SQ chromosome names & lengths, @PG/@RG) and `samtools flagstat`.
3. Alignment flag breakdown (SE vs PE, read1/read2, duplicates, proper pairs,
   unmapped/secondary/supplementary), MAPQ distribution/quantiles, and insert size
   (|TLEN|) distribution for paired-end alignments.
4. Verification that `genetrack.iter_bam_chromosomes` reads each BAM cleanly.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import genetrack

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "yep_reb1"
DATASET_IDS = ("12141", "12467")
TEXT_INSPECT_SUFFIXES = {".bed", ".gff", ".gff3", ".tabular", ".tsv", ".txt", ".md", ".csv"}


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            count += chunk.count(b"\n")
    return count


def inspect_file_tree(dataset_dir: Path) -> list[Path]:
    print(f"\n--- File Tree: {dataset_dir} ---")
    if not dataset_dir.exists():
        print(f"  [MISSING] {dataset_dir}")
        return []

    files = sorted(p for p in dataset_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"Total files: {len(files)} ({human_size(total_bytes)})")

    alignments: list[Path] = []
    categories: dict[str, list[Path]] = {
        "alignment": [],
        "index": [],
        "peaks_bed_gff_motif": [],
        "plots_png": [],
        "other": [],
    }
    for p in files:
        suf = p.suffix.lower()
        name_lower = p.name.lower()
        if suf in {".bam", ".cram", ".sam"}:
            categories["alignment"].append(p)
            alignments.append(p)
        elif suf in {".bai", ".crai", ".csi"}:
            categories["index"].append(p)
        elif suf == ".png":
            categories["plots_png"].append(p)
        elif (
            suf in TEXT_INSPECT_SUFFIXES
            or "motif" in name_lower
            or "fimo" in name_lower
            or "peak" in name_lower
        ):
            categories["peaks_bed_gff_motif"].append(p)
        else:
            categories["other"].append(p)

    for rel_path in files:
        rel = rel_path.relative_to(dataset_dir)
        size = rel_path.stat().st_size
        extra = ""
        if rel_path in categories["peaks_bed_gff_motif"]:
            extra = f"  ({count_lines(rel_path):,} lines)"
        print(f"  {str(rel):<52} {human_size(size):>10}{extra}")

    print("\nSummary by category:")
    print(f"  Alignments (.bam/.cram/.sam): {len(categories['alignment'])}")
    print(f"  Indexes (.bai/.crai/.csi):    {len(categories['index'])}")
    print(f"  Peak/BED/GFF/Motif/Metadata:  {len(categories['peaks_bed_gff_motif'])}")
    print(f"  Plots (.png):                 {len(categories['plots_png'])}")
    print(f"  Other:                        {len(categories['other'])}")
    return alignments


def inspect_bam_header_and_flagstat(bam_path: Path, samtools: str) -> list[tuple[str, int]]:
    print(f"\n--- BAM Header & Flagstat: {bam_path} ---")

    # Header
    hdr = subprocess.run(
        [samtools, "view", "-H", str(bam_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    sq_records: list[tuple[str, int]] = []
    other_headers: list[str] = []
    for line in hdr.splitlines():
        if line.startswith("@SQ"):
            fields = dict(tok.split(":", 1) for tok in line.split("\t")[1:] if ":" in tok)
            sq_records.append((fields.get("SN", "?"), int(fields.get("LN", "0"))))
        elif line.startswith(("@HD", "@RG", "@PG")):
            other_headers.append(line)

    print("Header metadata (@HD/@RG/@PG):")
    for line in other_headers:
        print(f"  {line}")

    total_genome_len = sum(ln for _, ln in sq_records)
    print(f"\n@SQ chromosomes ({len(sq_records)} contigs, total {total_genome_len:,} bp):")
    for sn, ln in sq_records:
        print(f"  {sn:<16} {ln:>12,} bp")

    # Flagstat
    flagstat = subprocess.run(
        [samtools, "flagstat", "-@", "4", str(bam_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    print("\nsamtools flagstat:")
    for line in flagstat.splitlines():
        print(f"  {line}")

    return sq_records


def quantile_from_hist(hist: Counter[int], q: float) -> float:
    total = sum(hist.values())
    if total == 0:
        return float("nan")
    target = q * (total - 1)
    lo_idx = int(np.floor(target))
    hi_idx = int(np.ceil(target))
    frac = target - lo_idx
    cum = 0
    lo_val = None
    hi_val = None
    for k in sorted(hist):
        cum += hist[k]
        if lo_val is None and cum > lo_idx:
            lo_val = k
        if hi_val is None and cum > hi_idx:
            hi_val = k
            break
    assert lo_val is not None and hi_val is not None
    return lo_val + frac * (hi_val - lo_val)


def inspect_bam_distributions(bam_path: Path, samtools: str) -> bool:
    """Stream FLAG, MAPQ, TLEN via samtools view to gather exact alignment statistics."""
    print(f"\n--- Flag, MAPQ, and Insert Size (TLEN) Stats: {bam_path.name} ---")
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        [samtools, "view", "-@", "4", str(bam_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1 << 20,
    )
    assert proc.stdout is not None

    total = 0
    paired = 0
    single_end = 0
    proper_pair = 0
    unmapped = 0
    mate_unmapped = 0
    reverse = 0
    read1 = 0
    read2 = 0
    secondary = 0
    qc_fail = 0
    duplicate = 0
    supplementary = 0
    primary_mapped = 0
    primary_mapped_r1 = 0
    primary_mapped_r2 = 0

    mapq_hist: Counter[int] = Counter()
    tlen_hist_proper_r1: Counter[int] = Counter()
    tlen_hist_all_pe_r1: Counter[int] = Counter()

    for line in proc.stdout:
        parts = line.split(b"\t", 9)
        flag = int(parts[1])
        mapq = int(parts[4])
        tlen = int(parts[8])

        total += 1
        is_paired = bool(flag & 0x1)
        if is_paired:
            paired += 1
        else:
            single_end += 1
        if flag & 0x2:
            proper_pair += 1
        if flag & 0x4:
            unmapped += 1
        if flag & 0x8:
            mate_unmapped += 1
        if flag & 0x10:
            reverse += 1
        if flag & 0x40:
            read1 += 1
        if flag & 0x80:
            read2 += 1
        if flag & 0x100:
            secondary += 1
        if flag & 0x200:
            qc_fail += 1
        if flag & 0x400:
            duplicate += 1
        if flag & 0x800:
            supplementary += 1

        # Primary mapped reads
        if (flag & 0x904) == 0:
            primary_mapped += 1
            mapq_hist[mapq] += 1
            if flag & 0x40:
                primary_mapped_r1 += 1
                abs_tlen = abs(tlen)
                if abs_tlen > 0:
                    tlen_hist_all_pe_r1[abs_tlen] += 1
                    if flag & 0x2:
                        tlen_hist_proper_r1[abs_tlen] += 1
            elif flag & 0x80:
                primary_mapped_r2 += 1

    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"samtools view failed (rc={rc}): {stderr}")

    elapsed = time.perf_counter() - t0
    is_pe = paired > 0
    layout = "PAIRED-END (PE)" if is_pe and single_end == 0 else (
        "SINGLE-END (SE)" if not is_pe else "MIXED (SE + PE)"
    )

    print(f"Scanned {total:,} records in {elapsed:.2f}s | Layout: {layout}")
    print(f"  paired (0x1):          {paired:>12,}")
    print(f"  single-end (!0x1):     {single_end:>12,}")
    print(f"  proper_pair (0x2):     {proper_pair:>12,}")
    print(f"  unmapped (0x4):        {unmapped:>12,}")
    print(f"  mate_unmapped (0x8):   {mate_unmapped:>12,}")
    print(f"  reverse (0x10):        {reverse:>12,}")
    print(f"  read1 (0x40):          {read1:>12,}  (primary mapped: {primary_mapped_r1:,})")
    print(f"  read2 (0x80):          {read2:>12,}  (primary mapped: {primary_mapped_r2:,})")
    print(f"  secondary (0x100):     {secondary:>12,}")
    print(f"  qc_fail (0x200):       {qc_fail:>12,}")
    print(f"  duplicate (0x400):     {duplicate:>12,}")
    print(f"  supplementary (0x800): {supplementary:>12,}")
    print(f"  primary mapped:        {primary_mapped:>12,}")

    if primary_mapped > 0:
        mapq_sum = sum(k * v for k, v in mapq_hist.items())
        mapq_mean = mapq_sum / primary_mapped
        mapq_0 = mapq_hist.get(0, 0)
        mapq_ge20 = sum(v for k, v in mapq_hist.items() if k >= 20)
        mapq_ge30 = sum(v for k, v in mapq_hist.items() if k >= 30)
        print("\nMAPQ (primary mapped reads):")
        print(
            f"  min={min(mapq_hist)}  p10={quantile_from_hist(mapq_hist, 0.10):.1f}  "
            f"p25={quantile_from_hist(mapq_hist, 0.25):.1f}  "
            f"median={quantile_from_hist(mapq_hist, 0.50):.1f}  "
            f"p75={quantile_from_hist(mapq_hist, 0.75):.1f}  "
            f"p90={quantile_from_hist(mapq_hist, 0.90):.1f}  "
            f"max={max(mapq_hist)}  mean={mapq_mean:.2f}"
        )
        print(
            f"  MAPQ==0: {mapq_0:,} ({100.0 * mapq_0 / primary_mapped:.2f}%) | "
            f"MAPQ>=20: {mapq_ge20:,} ({100.0 * mapq_ge20 / primary_mapped:.2f}%) | "
            f"MAPQ>=30: {mapq_ge30:,} ({100.0 * mapq_ge30 / primary_mapped:.2f}%)"
        )
        top_mapq = ", ".join(
            f"{k}:{v:,} ({100.0 * v / primary_mapped:.1f}%)"
            for k, v in mapq_hist.most_common(8)
        )
        print(f"  Top MAPQ values: {top_mapq}")

    if is_pe:
        for label, hist in (
            ("Proper-pair Read1 |TLEN| > 0", tlen_hist_proper_r1),
            ("All PE primary mapped Read1 |TLEN| > 0", tlen_hist_all_pe_r1),
        ):
            n = sum(hist.values())
            print(f"\nInsert Size ({label}, n={n:,}):")
            if n == 0:
                print("  (none)")
                continue
            mean_ins = sum(k * v for k, v in hist.items()) / n
            print(
                f"  min={min(hist)}  p05={quantile_from_hist(hist, 0.05):.1f}  "
                f"p10={quantile_from_hist(hist, 0.10):.1f}  "
                f"p25={quantile_from_hist(hist, 0.25):.1f}  "
                f"median={quantile_from_hist(hist, 0.50):.1f}  "
                f"p75={quantile_from_hist(hist, 0.75):.1f}  "
                f"p90={quantile_from_hist(hist, 0.90):.1f}  "
                f"p95={quantile_from_hist(hist, 0.95):.1f}  "
                f"p99={quantile_from_hist(hist, 0.99):.1f}  "
                f"max={max(hist)}  mean={mean_ins:.2f}"
            )
            buckets = [
                (0, 50),
                (50, 100),
                (100, 150),
                (150, 200),
                (200, 300),
                (300, 500),
                (500, 1000),
                (1000, 10**9),
            ]
            bucket_parts = []
            for lo, hi in buckets:
                cnt = sum(v for k, v in hist.items() if lo <= k < hi)
                tag = f"{lo}-{hi - 1}" if hi < 10**9 else f">={lo}"
                bucket_parts.append(f"[{tag}]: {100.0 * cnt / n:.1f}%")
            print("  Buckets: " + " | ".join(bucket_parts))

    return is_pe


def verify_genetrack_reader(bam_path: Path, is_pe: bool) -> None:
    print(f"\n--- genetrack BAM Reader Check: {bam_path.name} ---")
    modes = ["read1", "all"]
    if is_pe:
        modes.append("midpoint")

    for mode in modes:
        t0 = time.perf_counter()
        n_chroms = 0
        total_fwd = 0
        total_rev = 0
        total_fwd_pos = 0
        total_rev_pos = 0
        chrom_summaries: list[str] = []
        for chrom_reads in genetrack.iter_bam_chromosomes(
            bam_path,
            read_mode=mode,
            min_mapq=0,
            filter_duplicates=True,
        ):
            n_chroms += 1
            fwd_sum = int(chrom_reads.fwd_cnt.sum())
            rev_sum = int(chrom_reads.rev_cnt.sum())
            total_fwd += fwd_sum
            total_rev += rev_sum
            total_fwd_pos += len(chrom_reads.fwd_pos)
            total_rev_pos += len(chrom_reads.rev_pos)
            if n_chroms <= 4:
                chrom_summaries.append(
                    f"{chrom_reads.chrom}(+pos={len(chrom_reads.fwd_pos):,}, +={fwd_sum:,}, -pos={len(chrom_reads.rev_pos):,}, -={rev_sum:,})"
                )
        elapsed = time.perf_counter() - t0
        print(
            f"  [OK] read_mode={mode:<8} | {n_chroms} chroms | "
            f"tags={total_fwd + total_rev:,} (+={total_fwd:,}, -={total_rev:,}) | "
            f"unique_pos=(+:{total_fwd_pos:,}, -:{total_rev_pos:,}) | {elapsed:.2f}s"
        )
        if chrom_summaries:
            print(f"       sample chroms: {', '.join(chrom_summaries)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to data/yep_reb1 directory",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASET_IDS),
        help="Dataset IDs to inspect (default: 12141 12467)",
    )
    args = parser.parse_args()

    samtools = shutil.which("samtools")
    if samtools is None:
        print("ERROR: samtools not found on PATH", file=sys.stderr)
        return 1

    print(f"Using Python:   {sys.executable}")
    print(f"Using genetrack:{genetrack.__version__} ({genetrack.__file__})")
    print(f"Using samtools: {samtools}")

    for ds_id in args.datasets:
        print("\n" + "=" * 80)
        print(f"DATASET {ds_id}")
        print("=" * 80)
        ds_dir = args.data_dir / ds_id
        alignments = inspect_file_tree(ds_dir)
        if not alignments:
            print(f"WARNING: No alignment files found in {ds_dir}")
            continue
        for aln in alignments:
            inspect_bam_header_and_flagstat(aln, samtools)
            is_pe = inspect_bam_distributions(aln, samtools)
            verify_genetrack_reader(aln, is_pe)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

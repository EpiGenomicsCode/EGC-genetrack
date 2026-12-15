#!/usr/bin/env python3
"""Genome-scale runtime benchmark for modernized GeneTrack, CWPair, and RepMatch.

Generates a realistic 5,000,000-read multi-chromosome synthetic ChIP-exo dataset
(chr1..chr5, 25,000 binding sites + background noise) in both coordinate-sorted
BAM and legacy scIDX formats, then measures wall-clock time for:
  1. Legacy `legacy/genetrack_v2.py` on `.idx`
  2. Modern `genetrack` on `.idx`
  3. Modern `genetrack` directly on `.bam` (1 thread and 4 threads)
  4. Modern `cwpair` on all called peaks (~50,000 strand peaks)
  5. Modern `repmatch` across 3 replicates (~25,000 paired sites per replicate)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from genetrack import (  # noqa: E402
    ReplicatePeak,
    call_peaks_file,
    get_current_max_rss_mb,
    iter_bam_chromosomes,
    match_replicates,
    pair_peaks,
    process_cwpair_file,
    process_repmatch_files,
    stream_peaks_file,
)

SAMTOOLS = shutil.which("samtools") or "/opt/homebrew/bin/samtools"


def _build_synthetic_dataset(
    work_dir: Path,
    *,
    n_chroms: int = 5,
    chrom_len: int = 10_000_000,
    sites_per_chrom: int = 5_000,
    reads_per_strand_site: int = 90,
    bg_reads_per_chrom: int = 100_000,
    seed: int = 2026,
) -> tuple[Path, Path, int]:
    """Generate a 5M-read multi-chromosome synthetic ChIP-exo BAM + matching scIDX."""
    rng = np.random.default_rng(seed)
    bam_path = work_dir / "bench_5m.bam"
    idx_path = work_dir / "bench_5m.idx"

    chroms = [f"chr{i}" for i in range(1, n_chroms + 1)]
    header = ["@HD\tVN:1.6\tSO:coordinate"] + [f"@SQ\tSN:{c}\tLN:{chrom_len}" for c in chroms]

    proc = subprocess.Popen(
        [SAMTOOLS, "view", "-bS", "-@", "4", "-o", str(bam_path), "-"],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(("\n".join(header) + "\n").encode("ascii"))

    seq50 = "A" * 50
    qual50 = "I" * 50
    total_reads = 0

    with idx_path.open("w", encoding="utf-8") as idx_fh:
        idx_fh.write("chrom\tindex\tforward\treverse\tvalue\n")
        for chrom in chroms:
            # Place sites regularly with jitter across [2000, chrom_len - 2000]
            spacing = (chrom_len - 4000) // sites_per_chrom
            centers = 2000 + np.arange(sites_per_chrom, dtype=np.int64) * spacing + rng.integers(
                -50, 51, size=sites_per_chrom
            )

            # Signal reads: Watson around center, Crick around center + 35
            w_offsets = rng.normal(0.0, 2.2, size=(sites_per_chrom, reads_per_strand_site)).round().astype(np.int64)
            c_offsets = rng.normal(35.0, 2.2, size=(sites_per_chrom, reads_per_strand_site)).round().astype(np.int64)
            w_5p = (centers[:, None] + w_offsets).ravel()
            c_5p = (centers[:, None] + c_offsets).ravel()

            # Background noise reads
            bg_half = bg_reads_per_chrom // 2
            bg_w = rng.integers(100, chrom_len - 100, size=bg_half, dtype=np.int64)
            bg_c = rng.integers(100, chrom_len - 100, size=bg_reads_per_chrom - bg_half, dtype=np.int64)

            all_w = np.concatenate([w_5p, bg_w])
            all_c = np.concatenate([c_5p, bg_c])
            np.clip(all_w, 100, chrom_len - 100, out=all_w)
            np.clip(all_c, 100, chrom_len - 100, out=all_c)

            total_reads += len(all_w) + len(all_c)

            # 1. Write exact sorted scIDX for this chromosome
            fwd_dense = np.bincount(all_w, minlength=chrom_len + 1)
            rev_dense = np.bincount(all_c, minlength=chrom_len + 1)
            nz = np.flatnonzero((fwd_dense > 0) | (rev_dense > 0))
            f_nz = fwd_dense[nz]
            r_nz = rev_dense[nz]
            idx_lines = [
                f"{chrom}\t{int(p)}\t{int(f)}\t{int(r)}\t{int(f + r)}\n"
                for p, f, r in zip(nz, f_nz, r_nz)
            ]
            idx_fh.writelines(idx_lines)

            # 2. Stream coordinate-sorted SAM records for this chromosome into samtools view -b
            # Reverse 50M read with 5' end at p has alignment start p - 49
            pos_all = np.concatenate([all_w, all_c - 49])
            flag_all = np.concatenate(
                [np.zeros(len(all_w), dtype=np.int16), np.full(len(all_c), 16, dtype=np.int16)]
            )
            order = np.argsort(pos_all, kind="mergesort")
            pos_sorted = pos_all[order]
            flag_sorted = flag_all[order]

            batch_size = 50_000
            for start in range(0, len(pos_sorted), batch_size):
                end = min(start + batch_size, len(pos_sorted))
                p_slice = pos_sorted[start:end]
                f_slice = flag_sorted[start:end]
                lines = [
                    f"r\t{int(fl)}\t{chrom}\t{int(po)}\t40\t50M\t*\t0\t0\t{seq50}\t{qual50}\n"
                    for po, fl in zip(p_slice, f_slice)
                ]
                proc.stdin.write("".join(lines).encode("ascii"))

    proc.stdin.close()
    assert proc.stderr is not None
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"samtools view failed: {err.decode()}")

    subprocess.run([SAMTOOLS, "index", str(bam_path)], check=True, capture_output=True)
    return bam_path, idx_path, total_reads


def run_benchmark(*, skip_legacy: bool = False) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="egc_genetrack_bench_") as tmp:
        work_dir = Path(tmp)
        print("Generating 5,000,000-read multi-chromosome synthetic ChIP-exo dataset (chr1..chr5, 25k sites)...")
        t_gen0 = time.perf_counter()
        bam_path, idx_path, total_reads = _build_synthetic_dataset(work_dir)
        t_gen = time.perf_counter() - t_gen0
        bam_mb = bam_path.stat().st_size / (1024 * 1024)
        idx_mb = idx_path.stat().st_size / (1024 * 1024)
        print(
            f"Dataset ready in {t_gen:.2f}s: {total_reads:,} reads | "
            f"BAM={bam_mb:.1f} MB | IDX={idx_mb:.1f} MB"
        )

        # Warm up Numba JIT on tiny toy BAM so JIT compilation is measured separately from runtime
        toy_bam = REPO_ROOT / "tests" / "data" / "toy_se.bam"
        if toy_bam.exists():
            t_jit0 = time.perf_counter()
            call_peaks_file(toy_bam, output_path=work_dir / "warmup.gff")
            t_jit = time.perf_counter() - t_jit0
            print(f"Numba JIT warm-up (one-time): {t_jit:.2f}s")

        timings: dict[str, float] = {}

        # 1. Legacy genetrack_v2.py on .idx
        if not skip_legacy:
            t0 = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "legacy" / "genetrack_v2.py"),
                    "-s", "5",
                    "-e", "20",
                    "-F", "5",
                    "-q",
                    str(idx_path),
                ],
                check=True,
                capture_output=True,
            )
            timings["legacy_genetrack_idx"] = time.perf_counter() - t0
            print(f"[1] legacy/genetrack_v2.py (.idx):          {timings['legacy_genetrack_idx']:.3f}s")

        # 2. Modern genetrack on .idx
        t0 = time.perf_counter()
        _, idx_peaks = call_peaks_file(
            idx_path,
            output_path=work_dir / "modern_idx.gff",
            sigma=5.0,
            exclusion=20,
            min_reads=5.0,
        )
        timings["modern_genetrack_idx"] = time.perf_counter() - t0
        print(
            f"[2] modern genetrack (.idx):                {timings['modern_genetrack_idx']:.3f}s "
            f"({len(idx_peaks):,} peaks)"
        )

        # 3a. Modern genetrack directly on .bam (1 thread)
        t0 = time.perf_counter()
        _, bam_peaks_1t = call_peaks_file(
            bam_path,
            output_path=work_dir / "modern_bam_1t.gff",
            sigma=5.0,
            exclusion=20,
            min_reads=5.0,
            threads=1,
        )
        timings["modern_genetrack_bam_1t"] = time.perf_counter() - t0
        print(
            f"[3] modern genetrack (.bam, 1 thread):      {timings['modern_genetrack_bam_1t']:.3f}s "
            f"({len(bam_peaks_1t):,} peaks, {total_reads / timings['modern_genetrack_bam_1t'] / 1e6:.2f}M reads/s)"
        )

        # 3b. Modern genetrack directly on .bam (4 threads)
        t0 = time.perf_counter()
        _, bam_peaks_4t = call_peaks_file(
            bam_path,
            output_path=work_dir / "modern_bam_4t.gff",
            sigma=5.0,
            exclusion=20,
            min_reads=5.0,
            threads=4,
        )
        timings["modern_genetrack_bam_4t"] = time.perf_counter() - t0
        print(
            f"[4] modern genetrack (.bam, 4 threads):     {timings['modern_genetrack_bam_4t']:.3f}s "
            f"({len(bam_peaks_4t):,} peaks, {total_reads / timings['modern_genetrack_bam_4t'] / 1e6:.2f}M reads/s)"
        )
        assert len(idx_peaks) == len(bam_peaks_1t) == len(bam_peaks_4t), (
            f"Peak count mismatch: idx={len(idx_peaks)}, bam1t={len(bam_peaks_1t)}, bam4t={len(bam_peaks_4t)}"
        )

        # 4. Modern cwpair on all ~50,000 strand peaks
        t0 = time.perf_counter()
        cw_res = pair_peaks(bam_peaks_4t, method="mode", up_distance=50, down_distance=100, binsize=1)
        timings["modern_cwpair"] = time.perf_counter() - t0
        print(
            f"[5] modern cwpair ({len(bam_peaks_4t):,} peaks):        {timings['modern_cwpair']:.3f}s "
            f"({len(cw_res.pairs):,} pairs, mode={cw_res.final_mode} bp)"
        )

        # 5. Modern repmatch across 3 replicates (~25,000 paired sites each)
        rng = np.random.default_rng(7)
        reps: dict[int, list[ReplicatePeak]] = {1: [], 2: [], 3: []}
        for p in cw_res.pairs:
            reps[1].append(ReplicatePeak(p.chrom, p.midpoint, p.value, p.cw_distance, 1))
            reps[2].append(
                ReplicatePeak(p.chrom, p.midpoint + int(rng.integers(-3, 4)), p.value * 1.15, p.cw_distance, 2)
            )
            reps[3].append(
                ReplicatePeak(p.chrom, p.midpoint + int(rng.integers(-3, 4)), p.value * 0.90, p.cw_distance, 3)
            )

        t0 = time.perf_counter()
        rm_res = match_replicates(reps, method="closest", distance=50, num_required=2)
        timings["modern_repmatch_3rep"] = time.perf_counter() - t0
        print(
            f"[6] modern repmatch (3 reps x {len(cw_res.pairs):,}):   {timings['modern_repmatch_3rep']:.3f}s "
            f"({len(rm_res.groups):,} groups, {len(rm_res.orphans):,} orphans)"
        )

        if "legacy_genetrack_idx" in timings:
            speedup_idx = timings["legacy_genetrack_idx"] / timings["modern_genetrack_idx"]
            speedup_bam = timings["legacy_genetrack_idx"] / timings["modern_genetrack_bam_4t"]
            print(
                f"\nSpeedup vs legacy genetrack_v2.py: "
                f"{speedup_idx:.1f}x (.idx -> .idx), {speedup_bam:.1f}x (direct .bam 4T vs legacy .idx)"
            )
        peak_rss_mb = get_current_max_rss_mb()
        timings["peak_rss_mb"] = peak_rss_mb
        print(f"Peak process RSS (benchmark): {peak_rss_mb:.1f} MB")
        return timings


def _run_subprocess_profile(code: str, label: str) -> tuple[float, float, str]:
    """Run an isolated subprocess so each stage's true max RSS is measured cleanly."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    summary_line = lines[-1] if lines else ""
    elapsed = 0.0
    rss_mb = 0.0
    for token in summary_line.split("|"):
        tok = token.strip()
        if tok.startswith("elapsed="):
            elapsed = float(tok.split("=", 1)[1].rstrip("s"))
        elif tok.startswith("max_rss="):
            rss_mb = float(tok.split("=", 1)[1].replace("MB", "").strip())
    print(f"[{label}] {summary_line}")
    return elapsed, rss_mb, summary_line


def run_mammalian_memory_benchmark() -> dict[str, float]:
    """Profile mammalian-scale peak RSS in isolated subprocesses across all 3 stages:
    1. Ultra-dense 249 Mb chr1 (~9.96M unique positions -> 9.96M peaks) via stream_peaks_file
    2. 500,000-peak CWPair streaming run (low_memory=True)
    3. Multi-replicate RepMatch run (6 x 500,000 = 3,000,000 peaks, low_memory=True)

    Synthetic input files are generated in the parent process so each subprocess's
    max RSS reflects only the tool under test, not fixture generation.
    """
    src_path = str(REPO_ROOT / "src")
    results: dict[str, float] = {}

    print("Running mammalian-scale memory profile (isolated subprocess per stage)...")

    with tempfile.TemporaryDirectory(prefix="egc_genetrack_mem_") as tmp:
        tmp_p = Path(tmp)

        # Stage 1 fixture: 9,960,000 unique positions spaced 25 bp apart across 249 Mb
        idx_path = tmp_p / "dense_chr1.scidx"
        out_gff = tmp_p / "dense_chr1.gff"
        with idx_path.open("w", encoding="utf-8") as fh:
            fh.write("chrom\tindex\tforward\treverse\tvalue\n")
            batch_n = 100_000
            for start_i in range(0, 9_960_000, batch_n):
                end_i = min(9_960_000, start_i + batch_n)
                fh.writelines(
                    f"chr1\t{100 + i * 25}\t5\t0\t5\n" for i in range(start_i, end_i)
                )

        stage1_code = f"""
import sys, time
sys.path.insert(0, {src_path!r})
from genetrack import stream_peaks_file, get_current_max_rss_mb

t0 = time.perf_counter()
_, n_peaks = stream_peaks_file({str(idx_path)!r}, output_path={str(out_gff)!r}, sigma=5.0, exclusion=20, min_reads=1.0)
elapsed = time.perf_counter() - t0
rss = get_current_max_rss_mb()
print(f"peaks={{n_peaks:,}} | elapsed={{elapsed:.2f}}s | max_rss={{rss:.1f}} MB")
"""
        t1, rss1, _ = _run_subprocess_profile(stage1_code, "1/3 genetrack stream_peaks_file (249 Mb chr1)")
        results["genetrack_chr1_s"] = t1
        results["genetrack_chr1_rss_mb"] = rss1
        idx_path.unlink(missing_ok=True)
        out_gff.unlink(missing_ok=True)

        # Stage 2 fixture: 500,000 strand peaks (250k Watson + 250k Crick)
        cw_in_gff = tmp_p / "peaks_500k.gff"
        cw_out_dir = tmp_p / "cw_out"
        with cw_in_gff.open("w", encoding="utf-8") as fh:
            batch: list[str] = []
            for i in range(250_000):
                base = 1000 + i * 200
                batch.append(f"chr1\tgenetrack\t.\t{base - 10}\t{base + 10}\t25.0\t+\t.\tstddev=1.5\n")
                batch.append(f"chr1\tgenetrack\t.\t{base + 25}\t{base + 45}\t25.0\t-\t.\tstddev=1.5\n")
                if len(batch) >= 50_000:
                    fh.writelines(batch)
                    batch.clear()
            if batch:
                fh.writelines(batch)

        stage2_code = f"""
import sys, time
sys.path.insert(0, {src_path!r})
from genetrack import process_cwpair_file, get_current_max_rss_mb

t0 = time.perf_counter()
stats = process_cwpair_file({str(cw_in_gff)!r}, output_dir={str(cw_out_dir)!r}, method="mode", up_distance=50, down_distance=100, binsize=1, generate_plots=False, low_memory=True)
elapsed = time.perf_counter() - t0
rss = get_current_max_rss_mb()
print(f"pairs={{stats[0]['num_pairs']:,}} | mode={{stats[0]['final_mode']}} | elapsed={{elapsed:.2f}}s | max_rss={{rss:.1f}} MB")
"""
        t2, rss2, _ = _run_subprocess_profile(stage2_code, "2/3 cwpair low_memory (500k strand peaks)")
        results["cwpair_500k_s"] = t2
        results["cwpair_500k_rss_mb"] = rss2
        cw_in_gff.unlink(missing_ok=True)
        shutil.rmtree(cw_out_dir, ignore_errors=True)

        # Stage 3 fixture: 6 replicates x 500,000 peaks = 3,000,000 total peaks
        rep_files: list[str] = []
        rm_out_dir = tmp_p / "rm_out"
        for r in range(1, 7):
            fp = tmp_p / f"rep{r}.gff"
            shift = (r - 3) * 2
            with fp.open("w", encoding="utf-8") as fh:
                batch = []
                for i in range(500_000):
                    pos = 1000 + i * 200 + shift
                    batch.append(f"chr1\tcwpair\t.\t{pos}\t{pos + 1}\t{40 + r}.0\t.\t.\tcw_distance=35\n")
                    if len(batch) >= 50_000:
                        fh.writelines(batch)
                        batch.clear()
                if batch:
                    fh.writelines(batch)
            rep_files.append(str(fp))

        stage3_code = f"""
import sys, time
sys.path.insert(0, {src_path!r})
from genetrack import process_repmatch_files, get_current_max_rss_mb

t0 = time.perf_counter()
res = process_repmatch_files({rep_files!r}, output_dir={str(rm_out_dir)!r}, method="closest", distance=50, num_required=2, generate_plots=False, low_memory=True)
elapsed = time.perf_counter() - t0
rss = get_current_max_rss_mb()
hist = res[0].replicate_count_hist
n_groups = sum(v for k, v in hist.items() if k >= 2)
n_orphans = hist.get(1, 0)
print(f"groups={{n_groups:,}} | orphans={{n_orphans:,}} | elapsed={{elapsed:.2f}}s | max_rss={{rss:.1f}} MB")
"""
        t3, rss3, _ = _run_subprocess_profile(stage3_code, "3/3 repmatch --low-memory (6 x 500k = 3M peaks)")
        results["repmatch_3m_s"] = t3
        results["repmatch_3m_rss_mb"] = rss3
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 5M-read GeneTrack/CWPair/RepMatch benchmark.")
    parser.add_argument("--skip-legacy", action="store_true", help="Skip running legacy/genetrack_v2.py.")
    parser.add_argument(
        "--mammalian-memory",
        action="store_true",
        help="Run mammalian-scale memory profile (249 Mb chr1 streaming, 500k cwpair, 6x500k repmatch).",
    )
    cli_args = parser.parse_args()
    if cli_args.mammalian_memory:
        run_mammalian_memory_benchmark()
    else:
        run_benchmark(skip_legacy=cli_args.skip_legacy)

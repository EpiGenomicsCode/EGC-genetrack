"""End-to-end pipeline, CLI smoke, legacy regression, and performance tests."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

import genetrack
from genetrack import (
    call_peaks_file,
    iter_bam_chromosomes,
    iter_reads_chromosomes,
    match_replicates,
    pair_peaks,
    process_cwpair_file,
    process_repmatch_files,
    read_called_peaks,
    read_replicate_peaks,
    write_scidx,
)
from conftest import DATA_DIR, SAMTOOLS, write_bam_from_sam_records

REPO_ROOT = Path(__file__).resolve().parent.parent
LEGACY_DIR = REPO_ROOT / "legacy"
VENV_BIN = Path(sys.executable).parent


def _cli_exe(name: str) -> str:
    candidate = VENV_BIN / name
    if candidate.exists():
        return str(candidate)
    found = shutil.which(name)
    assert found is not None, f"Console script {name!r} not found in {VENV_BIN} or PATH"
    return found


def test_public_api_exports() -> None:
    expected = [
        "ChromosomeReads",
        "CalledPeak",
        "PeakPair",
        "CWPairResult",
        "ReplicatePeak",
        "MatchedGroup",
        "RepMatchResult",
        "natural_chrom_key",
        "iter_bam_chromosomes",
        "iter_reads_chromosomes",
        "PeakStreamWriter",
        "ScIdxStreamWriter",
        "write_scidx",
        "read_called_peaks",
        "write_called_peaks",
        "read_replicate_peaks",
        "call_peaks_chromosome",
        "call_peaks_file",
        "stream_peaks_file",
        "pair_peaks",
        "process_cwpair_file",
        "write_cwpair_statistics",
        "match_replicates",
        "process_repmatch_files",
        "ResourceEstimate",
        "detect_system_ram_bytes",
        "get_current_max_rss_mb",
        "count_peak_records_fast",
        "estimate_genetrack_resources",
        "estimate_cwpair_resources",
        "estimate_repmatch_resources",
        "format_resource_report",
    ]
    for sym in expected:
        assert hasattr(genetrack, sym), f"Missing export {sym} in genetrack.__init__"
    assert not hasattr(genetrack, "convert_genetrack_to_repmatch_gff")
    assert not (VENV_BIN / "gff2repmatch").exists()


def test_toy_se_bam_matches_ground_truth_scidx_exactly(
    toy_se_bam: Path,
    toy_se_scidx: Path,
) -> None:
    bam_reads = {cr.chrom: cr for cr in iter_bam_chromosomes(toy_se_bam, read_mode="read1")}
    idx_reads = {cr.chrom: cr for cr in iter_reads_chromosomes(toy_se_scidx)}

    assert list(bam_reads.keys()) == list(idx_reads.keys()) == ["chr1", "chr2", "chr3"]
    for chrom in ["chr1", "chr2", "chr3"]:
        np.testing.assert_array_equal(bam_reads[chrom].fwd_pos, idx_reads[chrom].fwd_pos)
        np.testing.assert_array_equal(bam_reads[chrom].fwd_cnt, idx_reads[chrom].fwd_cnt)
        np.testing.assert_array_equal(bam_reads[chrom].rev_pos, idx_reads[chrom].rev_pos)
        np.testing.assert_array_equal(bam_reads[chrom].rev_cnt, idx_reads[chrom].rev_cnt)


@pytest.mark.parametrize("mode", ["read1", "read2", "all", "midpoint"])
def test_toy_pe_bam_matches_ground_truth_scidx_all_modes(
    toy_pe_bam: Path,
    toy_data_dir: Path,
    mode: str,
) -> None:
    bam_reads = {cr.chrom: cr for cr in iter_bam_chromosomes(toy_pe_bam, read_mode=mode)}
    idx_reads = {cr.chrom: cr for cr in iter_reads_chromosomes(toy_data_dir / f"toy_pe_{mode}.scidx")}

    assert set(bam_reads.keys()) == set(idx_reads.keys()) == {"chr1", "chr2"}
    for chrom in ["chr1", "chr2"]:
        np.testing.assert_array_equal(bam_reads[chrom].fwd_pos, idx_reads[chrom].fwd_pos)
        np.testing.assert_array_equal(bam_reads[chrom].fwd_cnt, idx_reads[chrom].fwd_cnt)
        np.testing.assert_array_equal(bam_reads[chrom].rev_pos, idx_reads[chrom].rev_pos)
        np.testing.assert_array_equal(bam_reads[chrom].rev_cnt, idx_reads[chrom].rev_cnt)


def test_end_to_end_3rep_bam_python_api(
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """BAM (3 reps) -> genetrack -> cwpair -> repmatch recovers all 3-of-3, 2-of-3, and orphan sites."""
    cwpair_summaries: list[Path] = []
    for idx, bam_path in enumerate(toy_replicate_bams, start=1):
        gt_out, peaks = call_peaks_file(
            bam_path,
            output_path=tmp_path / f"rep{idx}_gt.gff",
            sigma=5.0,
            exclusion=20,
            min_reads=1.0,
        )
        assert len(peaks) >= 6
        stats = process_cwpair_file(
            gt_out,
            output_dir=tmp_path / f"cwpair_rep{idx}",
            method="mode",
            up_distance=50,
            down_distance=100,
            binsize=1,
            generate_plots=False,
        )
        assert stats[0]["final_mode"] in (34, 35)
        cwpair_summaries.append(Path(stats[0]["summary_file"]))

    rm_results = process_repmatch_files(
        cwpair_summaries,
        output_dir=tmp_path / "repmatch_out",
        method="closest",
        distance=50,
        num_required=2,
        generate_plots=False,
    )
    res = rm_results[0]
    # Expected matched groups:
    # 1. chr1 ~1017 (all 3 reps)
    # 2. chr1 ~5018 (rep1 + rep3 -> 2 reps)
    # 3. chr2 ~2017 (all 3 reps)
    assert len(res.groups) == 3
    by_chrom_pos = sorted((g.chrom, g.midpoint, g.num_replicates) for g in res.groups)
    assert by_chrom_pos[0][0] == "chr1" and by_chrom_pos[0][2] == 3 and abs(by_chrom_pos[0][1] - 1017) <= 3
    assert by_chrom_pos[1][0] == "chr1" and by_chrom_pos[1][2] == 2 and abs(by_chrom_pos[1][1] - 5018) <= 3
    assert by_chrom_pos[2][0] == "chr2" and by_chrom_pos[2][2] == 3 and abs(by_chrom_pos[2][1] - 2017) <= 3
    # 3 replicate-specific orphans (chr1:9017, chr2:8017, chr2:12017)
    assert len(res.orphans) == 3

    # Verify detail.txt is strictly rectangular even with the 2-of-3 partial match
    with (tmp_path / "repmatch_out" / "detail.txt").open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    assert len(rows) == 4  # header + 3 groups
    header_len = len(rows[0])
    assert all(len(r) == header_len for r in rows)


def test_direct_genetrack_to_repmatch_without_cwpair(
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """Genetrack GFF outputs feed directly into RepMatch (no cwpair or Perl converter required)."""
    gt_gffs: list[Path] = []
    for idx, bam_path in enumerate(toy_replicate_bams, start=1):
        gt_out, _ = call_peaks_file(bam_path, output_path=tmp_path / f"rep{idx}.gff")
        gt_gffs.append(gt_out)

    rm_results = process_repmatch_files(
        gt_gffs,
        output_dir=tmp_path / "direct_rm",
        method="closest",
        distance=10,
        num_required=2,
        strand_aware=True,
        generate_plots=False,
    )
    res = rm_results[0]
    # 3 shared TF sites x 2 strands (+ and -) = 6 strand-specific matched peak groups
    assert len(res.groups) == 6
    assert sum(1 for g in res.groups if g.num_replicates == 3) == 4
    assert sum(1 for g in res.groups if g.num_replicates == 2) == 2


def test_all_four_cli_entry_points_and_pipeline(
    toy_se_bam: Path,
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """Smoke test all 4 console scripts: genetrack, cwpair, repmatch, egc-genetrack."""
    # 1. genetrack CLI directly from BAM + --bedgraph + --export-idx
    gt_out = tmp_path / "se_peaks.gff"
    idx_export = tmp_path / "se_exported.scidx"
    subprocess.run(
        [
            _cli_exe("genetrack"),
            "-s", "5",
            "-e", "20",
            "-F", "1",
            "-o", str(gt_out),
            "--bedgraph",
            "--export-idx", str(idx_export),
            str(toy_se_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert gt_out.exists()
    assert idx_export.exists()
    se_peaks = read_called_peaks(gt_out)
    # Single-coordinate contig chr3 (lo == hi == 1000) MUST be recovered!
    assert any(p.chrom == "chr3" and p.index == 1000 and p.value == 8 for p in se_peaks)
    # Always-on bg= attribute is emitted in GFF col 9
    assert "bg=" in gt_out.read_text(encoding="utf-8")

    # 2. cwpair CLI on genetrack output (modern default: optimal + weighted mode + unbiased midpoint)
    cw_dir = tmp_path / "cw_cli"
    subprocess.run(
        [
            _cli_exe("cwpair"),
            "-u", "50",
            "-d", "100",
            "-b", "1",
            "--output-dir", str(cw_dir),
            "--no-plots",
            str(gt_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (cw_dir / "S_se_peaks.gff").exists()
    assert (cw_dir / "statistics.txt").exists()

    # 3. repmatch CLI directly on explicit GFF files (modern default: deseq + order-independent)
    rm_dir = tmp_path / "rm_cli"
    subprocess.run(
        [
            _cli_exe("repmatch"),
            "-m", "closest",
            "-d", "50",
            "-r", "2",
            "--output-dir", str(rm_dir),
            "--no-plots",
            str(DATA_DIR / "toy_cwpair_rep1.gff"),
            str(DATA_DIR / "toy_cwpair_rep2.gff"),
            str(DATA_DIR / "toy_cwpair_rep3.gff"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (rm_dir / "summary.gff").exists()
    assert (rm_dir / "key.txt").exists()
    assert (rm_dir / "detail.txt").exists()
    assert (rm_dir / "orphan.txt").exists()

    # 4. egc-genetrack unified CLI (`bam2idx` and `pipeline` end-to-end from 3 BAMs)
    b2i_out = tmp_path / "suite_b2i.scidx"
    subprocess.run(
        [_cli_exe("egc-genetrack"), "bam2idx", str(toy_se_bam), str(b2i_out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert b2i_out.exists()

    pipe_dir = tmp_path / "suite_pipeline"
    subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "-o", str(pipe_dir),
            "--no-plots",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (pipe_dir / "genetrack" / "toy_rep1_genetrack.gff").exists()
    assert (pipe_dir / "cwpair" / "statistics.txt").exists()
    assert (pipe_dir / "repmatch" / "summary.gff").exists()

    # Also test `pipeline --skip-cwpair --strand-aware`
    pipe_direct = tmp_path / "suite_pipeline_direct"
    subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "-o", str(pipe_direct),
            "--skip-cwpair",
            "--strand-aware",
            "--repmatch-distance", "10",
            "--no-plots",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not (pipe_direct / "cwpair").exists()
    summary_rows = [
        ln for ln in (pipe_direct / "repmatch" / "summary.gff").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert len(summary_rows) == 6


def test_legacy_genetrack_v2_and_cwpair_v2_oracle_parity(tmp_path: Path) -> None:
    """Compare modern genetrack & cwpair directly against legacy scripts on clean interior toy data."""
    # Clean interior scIDX (guard reads at 100 and 10000 so legacy `<` boundary bug does not drop test sites)
    clean_idx = tmp_path / "clean_oracle.idx"
    rows = [
        ("chr1", 100, 1, 0),
        ("chr1", 998, 3, 0),
        ("chr1", 999, 6, 0),
        ("chr1", 1000, 12, 0),
        ("chr1", 1001, 6, 0),
        ("chr1", 1002, 3, 0),
        ("chr1", 1033, 0, 2),
        ("chr1", 1034, 0, 6),
        ("chr1", 1035, 0, 10),
        ("chr1", 1036, 0, 6),
        ("chr1", 1037, 0, 2),
        ("chr1", 4999, 5, 0),
        ("chr1", 5000, 15, 0),
        ("chr1", 5001, 5, 0),
        ("chr1", 5034, 0, 4),
        ("chr1", 5035, 0, 12),
        ("chr1", 5036, 0, 4),
        ("chr1", 10000, 1, 0),
    ]
    with clean_idx.open("w", encoding="utf-8") as fh:
        fh.write("chrom\tindex\tforward\treverse\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")

    # Run legacy genetrack_v2.py
    subprocess.run(
        [sys.executable, str(LEGACY_DIR / "genetrack_v2.py"), "-s", "5", "-e", "20", "-F", "1", str(clean_idx)],
        check=True,
        capture_output=True,
        text=True,
    )
    legacy_gff = tmp_path / "genetrack_s5e20F1" / "clean_oracle_s5e20F1.gff"
    assert legacy_gff.exists()

    # Run modern genetrack with legacy=True on the exact same .idx
    modern_gff, modern_peaks = call_peaks_file(
        clean_idx,
        output_path=tmp_path / "modern_oracle.gff",
        sigma=5.0,
        exclusion=20,
        min_reads=1.0,
        legacy=True,
    )
    legacy_peaks = read_called_peaks(legacy_gff)

    assert len(modern_peaks) == len(legacy_peaks) == 4
    modern_map = {(p.chrom, p.strand, p.start, p.end): (p.value, p.stddev) for p in modern_peaks}
    legacy_map = {(p.chrom, p.strand, p.start, p.end): (p.value, p.stddev) for p in legacy_peaks}
    assert set(modern_map.keys()) == set(legacy_map.keys())
    for key in modern_map:
        assert modern_map[key][0] == legacy_map[key][0]
        assert math.isclose(modern_map[key][1], legacy_map[key][1], abs_tol=1e-9)

    # Compare against legacy cwpair_v2.py (prepend a dummy header line because legacy cwpair_v2.py skips row 1!)
    legacy_cw_input = tmp_path / "oracle_for_legacy_cwpair.gff"
    legacy_cw_input.write_text("# header\n" + legacy_gff.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(LEGACY_DIR / "cwpair_v2.py"),
            "-m", "mode",
            "-u", "50",
            "-d", "100",
            "-b", "1",
            "-o", "gff",
            str(legacy_cw_input),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    legacy_s = tmp_path / "cwpair_output_mode_f0u50d100b1" / "S_oracle_for_legacy_cwpair.gff"
    assert legacy_s.exists()
    legacy_pairs = read_replicate_peaks(legacy_s, replicate_id=1)

    modern_cw = pair_peaks(modern_peaks, up_distance=50, down_distance=100, binsize=1, legacy=True)
    assert len(modern_cw.pairs) == len(legacy_pairs) == 2
    for mp, lp in zip(
        sorted(modern_cw.pairs, key=lambda p: p.midpoint),
        sorted(legacy_pairs, key=lambda p: p.midpoint),
    ):
        assert mp.chrom == lp.chrom
        assert mp.midpoint == lp.midpoint
        assert mp.value == lp.value
        assert mp.cw_distance == lp.distance == 35


def test_fast_pipeline_performance_sanity(tmp_path: Path) -> None:
    """200k-read synthetic BAM -> genetrack -> cwpair should finish well under 3 seconds."""
    rng = np.random.default_rng(42)
    n_sites = 1000
    reads_per_site = 100  # 100k Watson + 100k Crick = 200k reads
    site_centers = np.arange(1000, 1000 + n_sites * 200, 200)
    contigs = [("chr1", 500_000)]

    sam_lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:500000"]
    all_recs: list[tuple[int, int]] = []  # (pos_1based, flag)
    for c in site_centers:
        w_pos = c + rng.integers(-3, 4, size=reads_per_site)
        c_pos = (c + 35) + rng.integers(-3, 4, size=reads_per_site) - 49  # 50M reverse alignment start
        for p in w_pos:
            all_recs.append((int(p), 0))
        for p in c_pos:
            all_recs.append((int(p), 16))
    all_recs.sort(key=lambda x: x[0])

    bam_path = tmp_path / "perf_200k.bam"
    proc = subprocess.Popen(
        [SAMTOOLS, "view", "-bS", "-@", "2", "-o", str(bam_path), "-"],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(("\n".join(sam_lines) + "\n").encode("ascii"))
    chunk: list[str] = []
    seq50 = "A" * 50
    qual50 = "I" * 50
    for i, (pos, flag) in enumerate(all_recs):
        chunk.append(f"r{i}\t{flag}\tchr1\t{pos}\t40\t50M\t*\t0\t0\t{seq50}\t{qual50}\n")
        if len(chunk) >= 20000:
            proc.stdin.write("".join(chunk).encode("ascii"))
            chunk.clear()
    if chunk:
        proc.stdin.write("".join(chunk).encode("ascii"))
    proc.stdin.close()
    assert proc.stderr is not None
    err = proc.stderr.read()
    proc.wait()
    assert proc.returncode == 0, err.decode()

    # Warm up numba once on toy_se.bam so we measure steady-state execution
    _ = list(iter_bam_chromosomes(DATA_DIR / "toy_se.bam"))

    t0 = time.perf_counter()
    _, peaks = call_peaks_file(bam_path, output_path=tmp_path / "perf.gff", sigma=5.0, exclusion=20, min_reads=5.0)
    cw_res = pair_peaks(peaks, method="mode", up_distance=50, down_distance=100, binsize=1)
    elapsed = time.perf_counter() - t0

    assert len(peaks) == 2000
    assert len(cw_res.pairs) == 1000
    assert cw_res.final_mode == 35
    assert elapsed < 3.0, f"200k-read BAM -> genetrack -> cwpair took {elapsed:.2f}s (expected < 3.0s)"


def test_cli_estimate_resources_all_entry_points(
    toy_se_bam: Path,
    toy_genetrack_gff: Path,
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """--estimate-resources prints Resource Estimate report and exits 0 without writing outputs."""
    gt_out = tmp_path / "should_not_exist.gff"
    gt_proc = subprocess.run(
        [
            _cli_exe("genetrack"),
            "--estimate-resources",
            "-o", str(gt_out),
            str(toy_se_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Resource Estimate [genetrack]" in gt_proc.stdout
    assert "Estimated peak RAM:" in gt_proc.stdout
    assert not gt_out.exists()

    cw_dir = tmp_path / "should_not_exist_cw"
    cw_proc = subprocess.run(
        [
            _cli_exe("cwpair"),
            "--estimate-resources",
            "--output-dir", str(cw_dir),
            str(toy_genetrack_gff),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Resource Estimate [cwpair]" in cw_proc.stdout
    assert "low-memory" in cw_proc.stdout
    assert not cw_dir.exists()

    rm_dir = tmp_path / "should_not_exist_rm"
    rm_inputs = [
        str(DATA_DIR / "toy_cwpair_rep1.gff"),
        str(DATA_DIR / "toy_cwpair_rep2.gff"),
        str(DATA_DIR / "toy_cwpair_rep3.gff"),
    ]
    rm_proc = subprocess.run(
        [
            _cli_exe("repmatch"),
            "--estimate-resources",
            "--low-memory",
            "--output-dir", str(rm_dir),
            *rm_inputs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Resource Estimate [repmatch]" in rm_proc.stdout
    assert "low-memory" in rm_proc.stdout
    assert not rm_dir.exists()

    pipe_dir = tmp_path / "should_not_exist_pipe"
    pipe_proc = subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "--estimate-resources",
            "-o", str(pipe_dir),
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Resource Estimate [genetrack]" in pipe_proc.stdout
    assert "Resource Estimate [cwpair]" in pipe_proc.stdout
    assert "Resource Estimate [repmatch]" in pipe_proc.stdout
    assert not pipe_dir.exists()

    # Also verify pipeline --estimate-resources works without requiring -o
    pipe_no_out = subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "--estimate-resources",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Resource Estimate [genetrack]" in pipe_no_out.stdout


def test_cli_repmatch_low_memory_vs_no_low_memory_parity(tmp_path: Path) -> None:
    """repmatch --low-memory and --no-low-memory produce identical files and accurate CLI logs."""
    rm_inputs = [
        str(DATA_DIR / "toy_cwpair_rep1.gff"),
        str(DATA_DIR / "toy_cwpair_rep2.gff"),
        str(DATA_DIR / "toy_cwpair_rep3.gff"),
    ]
    dir_low = tmp_path / "rm_low"
    dir_std = tmp_path / "rm_std"

    proc_low = subprocess.run(
        [
            _cli_exe("repmatch"),
            "-m", "closest",
            "-d", "50",
            "-r", "2",
            "--low-memory",
            "--no-plots",
            "-v",
            "--output-dir", str(dir_low),
            *rm_inputs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    proc_std = subprocess.run(
        [
            _cli_exe("repmatch"),
            "-m", "closest",
            "-d", "50",
            "-r", "2",
            "--no-low-memory",
            "--no-plots",
            "-v",
            "--output-dir", str(dir_std),
            *rm_inputs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    for fname in ("summary.gff", "detail.txt", "orphan.txt", "key.txt"):
        assert (dir_low / fname).read_text(encoding="utf-8") == (
            dir_std / fname
        ).read_text(encoding="utf-8"), f"Mismatch in {fname} between --low-memory and --no-low-memory"

    # Both modes must report exact non-zero matched group & orphan counts (not 0/0 in low-memory)
    assert "RepMatch (closest): 4 matched groups, 3 orphans" in proc_low.stderr
    assert "RepMatch (closest): 4 matched groups, 3 orphans" in proc_std.stderr
    # Verbose mode logs Peak process RSS
    assert "Peak process RSS:" in proc_low.stderr
    assert "Peak process RSS:" in proc_std.stderr


def test_cli_genetrack_streaming_path_end_to_end_on_toy_bams(
    toy_se_bam: Path,
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """genetrack CLI streaming path matches in-memory call_peaks_file byte-for-byte and logs RSS."""
    cli_out = tmp_path / "cli_stream.gff"
    api_out = tmp_path / "api_inmem.gff"

    proc = subprocess.run(
        [
            _cli_exe("genetrack"),
            "-s", "5",
            "-e", "20",
            "-F", "1",
            "-o", str(cli_out),
            "-v",
            str(toy_se_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    _, api_peaks = call_peaks_file(
        toy_se_bam,
        output_path=api_out,
        sigma=5.0,
        exclusion=20,
        min_reads=1.0,
    )

    assert cli_out.read_text(encoding="utf-8") == api_out.read_text(encoding="utf-8")
    assert f"Wrote {len(api_peaks)} peaks" in proc.stderr
    assert "Peak process RSS:" in proc.stderr

    # Also verify pipeline Stage 1 (streaming) + Stage 2 (--low-memory) + Stage 3 (--low-memory)
    pipe_dir = tmp_path / "pipe_low_mem"
    pipe_proc = subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "-o", str(pipe_dir),
            "--low-memory",
            "--no-plots",
            "-v",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Stage 3 [repmatch closest]: 3 matched groups, 3 orphans" in pipe_proc.stderr
    assert "Peak process RSS:" in pipe_proc.stderr
    assert (pipe_dir / "repmatch" / "summary.gff").exists()


def test_cli_repmatch_low_memory_temp_dir_clean(
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """repmatch --low-memory --temp-dir and pipeline --repmatch-temp-dir succeed and leave temp dirs clean."""
    rm_inputs = [
        str(DATA_DIR / "toy_cwpair_rep1.gff"),
        str(DATA_DIR / "toy_cwpair_rep2.gff"),
        str(DATA_DIR / "toy_cwpair_rep3.gff"),
    ]
    out_dir = tmp_path / "rm_temp_out"
    spool_dir = tmp_path / "rm_spool_dir"
    spool_dir.mkdir()

    proc = subprocess.run(
        [
            _cli_exe("repmatch"),
            "-m", "closest",
            "-d", "50",
            "-r", "2",
            "--low-memory",
            "--temp-dir", str(spool_dir),
            "--no-plots",
            "--output-dir", str(out_dir),
            *rm_inputs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for fname in ("summary.gff", "detail.txt", "orphan.txt", "key.txt"):
        assert (out_dir / fname).exists()
    assert "RepMatch (closest): 4 matched groups, 3 orphans" in proc.stderr
    assert list(spool_dir.iterdir()) == []

    pipe_dir = tmp_path / "pipe_temp_out"
    pipe_spool = tmp_path / "pipe_spool_dir"
    pipe_spool.mkdir()
    pipe_proc = subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "-o", str(pipe_dir),
            "--low-memory",
            "--repmatch-temp-dir", str(pipe_spool),
            "--no-plots",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (pipe_dir / "repmatch" / "summary.gff").exists()
    assert "Stage 3 [repmatch closest]: 3 matched groups, 3 orphans" in pipe_proc.stderr
    assert list(pipe_spool.iterdir()) == []


def test_cli_modern_defaults_postfilter_and_legacy_all_entry_points(
    toy_se_bam: Path,
    toy_pe_bam: Path,
    toy_replicate_bams: list[Path],
    tmp_path: Path,
) -> None:
    """Exercise modern defaults, Stage-2 post-pairing filters (-P / --max-qvalue), --legacy, and clean --help across all 4 entry points."""
    # 0. Verify removed internal micro-flags and gff2repmatch are absent from --help
    gt_help = subprocess.run([_cli_exe("genetrack"), "--help"], check=True, capture_output=True, text=True).stdout
    for removed in ("--strand-symmetric-ties", "--normalize-kernel", "--legacy-exclusion"):
        assert removed not in gt_help
    assert "--legacy" in gt_help

    cw_help = subprocess.run([_cli_exe("cwpair"), "--help"], check=True, capture_output=True, text=True).stdout
    for removed in ("--weighted-mode", "--unbiased-midpoint"):
        assert removed not in cw_help
    for present in ("--legacy", "--pair-filter", "--max-qvalue", "--stats"):
        assert present in cw_help

    rm_help = subprocess.run([_cli_exe("repmatch"), "--help"], check=True, capture_output=True, text=True).stdout
    assert "--order-independent" not in rm_help
    assert "--legacy" in rm_help

    suite_help = subprocess.run([_cli_exe("egc-genetrack"), "--help"], check=True, capture_output=True, text=True).stdout
    assert "gff2repmatch" not in suite_help

    pipe_help = subprocess.run(
        [_cli_exe("egc-genetrack"), "pipeline", "--help"], check=True, capture_output=True, text=True
    ).stdout
    for removed in (
        "--strand-symmetric-ties",
        "--normalize-kernel",
        "--legacy-exclusion",
        "--cwpair-weighted-mode",
        "--cwpair-unbiased-midpoint",
        "--repmatch-order-independent",
    ):
        assert removed not in pipe_help
    for present in ("--legacy", "--cwpair-pair-filter", "--cwpair-max-qvalue", "--cwpair-stats"):
        assert present in pipe_help

    # 1. genetrack CLI: --stats, --max-qvalue, --control, and --legacy
    gt_stats_out = tmp_path / "se_stats.gff"
    subprocess.run(
        [
            _cli_exe("genetrack"),
            "-s", "5",
            "-e", "20",
            "-F", "1",
            "--stats",
            "--max-qvalue", "0.5",
            "--control", str(toy_se_bam),
            "-o", str(gt_stats_out),
            str(toy_se_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert gt_stats_out.exists()

    gt_self_stats = tmp_path / "se_self_stats.gff"
    subprocess.run(
        [
            _cli_exe("genetrack"),
            "-s", "5",
            "-e", "20",
            "-F", "1",
            "--stats",
            "-o", str(gt_self_stats),
            str(toy_se_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    gt_text = gt_self_stats.read_text(encoding="utf-8")
    assert "index=" in gt_text
    assert "bg=" in gt_text
    assert "pvalue=" in gt_text
    assert "qvalue=" in gt_text

    gt_legacy_out = tmp_path / "se_legacy.gff"
    subprocess.run(
        [
            _cli_exe("genetrack"),
            "-s", "5",
            "-e", "20",
            "-F", "1",
            "--legacy",
            "-o", str(gt_legacy_out),
            str(toy_se_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert gt_legacy_out.exists()
    assert len(read_called_peaks(gt_legacy_out)) == len(read_called_peaks(gt_self_stats))

    # 2. genetrack & bam2idx CLI: --read-mode midpoint vs --midpoint-stranded on paired-end BAM
    idx_unstranded = tmp_path / "pe_mid_unstranded.scidx"
    idx_stranded = tmp_path / "pe_mid_stranded.scidx"
    subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "bam2idx",
            "--read-mode", "midpoint",
            str(toy_pe_bam),
            str(idx_unstranded),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "bam2idx",
            "--read-mode", "midpoint",
            "--midpoint-stranded",
            str(toy_pe_bam),
            str(idx_stranded),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    u_reads = {cr.chrom: cr for cr in iter_reads_chromosomes(idx_unstranded)}
    s_reads = {cr.chrom: cr for cr in iter_reads_chromosomes(idx_stranded)}
    assert sum(int(cr.rev_cnt.sum()) for cr in u_reads.values()) == 0
    assert sum(int(cr.rev_cnt.sum()) for cr in s_reads.values()) > 0
    assert sum(int(cr.fwd_cnt.sum() + cr.rev_cnt.sum()) for cr in u_reads.values()) == sum(
        int(cr.fwd_cnt.sum() + cr.rev_cnt.sum()) for cr in s_reads.values()
    )

    gt_mid_stranded = tmp_path / "pe_mid_stranded.gff"
    subprocess.run(
        [
            _cli_exe("genetrack"),
            "--read-mode", "midpoint",
            "--midpoint-stranded",
            "-o", str(gt_mid_stranded),
            str(toy_pe_bam),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert gt_mid_stranded.exists()

    # 3. cwpair CLI: modern defaults + post-pairing -P / --stats / --max-qvalue + --strict-gff3 + --legacy
    cw_opt_dir = tmp_path / "cw_opt"
    subprocess.run(
        [
            _cli_exe("cwpair"),
            "-u", "50",
            "-d", "100",
            "-b", "1",
            "-P", "5",
            "--stats",
            "--max-qvalue", "0.5",
            "--strict-gff3",
            "--no-plots",
            "--output-dir", str(cw_opt_dir),
            str(gt_self_stats),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cw_summary = cw_opt_dir / "S_se_self_stats.gff"
    assert cw_summary.exists()
    cw_lines = [ln for ln in cw_summary.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert cw_lines[0] == "##gff-version 3"
    data_lines = [ln for ln in cw_lines if not ln.startswith("#")]
    assert len(data_lines) >= 2
    for ln in data_lines:
        cols = ln.split("\t")
        assert int(cols[3]) == int(cols[4]), f"Expected 1-bp strict GFF3 start==end, got {cols[3]}..{cols[4]}"
        assert "pvalue=" in cols[8] and "qvalue=" in cols[8]

    cw_legacy_dir = tmp_path / "cw_legacy"
    subprocess.run(
        [
            _cli_exe("cwpair"),
            "--legacy",
            "--no-plots",
            "--output-dir", str(cw_legacy_dir),
            str(gt_legacy_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (cw_legacy_dir / "S_se_legacy.gff").exists()

    # 4. repmatch CLI: modern defaults (deseq + order-independent) + --max-span, --missing-as-zero, --estimate-fdr, --strict-gff3, and --legacy
    rm_inputs = [
        str(DATA_DIR / "toy_cwpair_rep1.gff"),
        str(DATA_DIR / "toy_cwpair_rep2.gff"),
        str(DATA_DIR / "toy_cwpair_rep3.gff"),
    ]
    rm_opt_dir = tmp_path / "rm_opt"
    rm_proc = subprocess.run(
        [
            _cli_exe("repmatch"),
            "-m", "closest",
            "-d", "50",
            "-r", "2",
            "--max-span", "50",
            "--missing-as-zero",
            "--estimate-fdr",
            "--fdr-shift", "500",
            "--strict-gff3",
            "--no-plots",
            "--output-dir", str(rm_opt_dir),
            *rm_inputs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rm_summary_lines = [
        ln for ln in (rm_opt_dir / "summary.gff").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert rm_summary_lines[0] == "##gff-version 3"
    for ln in rm_summary_lines[1:]:
        cols = ln.split("\t")
        assert int(cols[3]) == int(cols[4])
    key_txt = (rm_opt_dir / "key.txt").read_text(encoding="utf-8")
    assert "empirical_spatial_fdr" in key_txt
    assert "null_shifted_groups" in key_txt
    assert "empirical_fdr=" in rm_proc.stderr

    rm_legacy_dir = tmp_path / "rm_legacy"
    subprocess.run(
        [
            _cli_exe("repmatch"),
            "-m", "closest",
            "-d", "50",
            "-r", "2",
            "--legacy",
            "--no-plots",
            "--output-dir", str(rm_legacy_dir),
            *rm_inputs,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (rm_legacy_dir / "summary.gff").exists()

    # 5. egc-genetrack pipeline with modern defaults + Stage-2 post-pairing thresholding + --legacy
    pipe_opt = tmp_path / "pipe_modern"
    pipe_proc = subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "-o", str(pipe_opt),
            "-s", "5",
            "-e", "20",
            "-F", "1",
            "-P", "5",
            "--cwpair-max-qvalue", "0.5",
            "--repmatch-max-span", "50",
            "--repmatch-missing-as-zero",
            "--repmatch-estimate-fdr",
            "--repmatch-fdr-shift", "500",
            "--strict-gff3",
            "--no-plots",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "empirical_fdr=" in pipe_proc.stderr
    p_sum = [
        ln for ln in (pipe_opt / "repmatch" / "summary.gff").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert p_sum[0] == "##gff-version 3"
    assert len(p_sum) == 4  # header + 3 matched groups
    for ln in p_sum[1:]:
        cols = ln.split("\t")
        assert int(cols[3]) == int(cols[4])

    pipe_legacy = tmp_path / "pipe_legacy"
    subprocess.run(
        [
            _cli_exe("egc-genetrack"),
            "pipeline",
            "-o", str(pipe_legacy),
            "--legacy",
            "--no-plots",
            *[str(p) for p in toy_replicate_bams],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (pipe_legacy / "repmatch" / "summary.gff").exists()


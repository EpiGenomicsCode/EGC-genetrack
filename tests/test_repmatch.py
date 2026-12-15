"""Comprehensive test suite for genetrack.repmatch and genetrack.convert."""

from __future__ import annotations

import gzip
import logging
import time
from pathlib import Path

import pytest

from genetrack.convert import convert_genetrack_to_repmatch_gff
from genetrack.models import MatchedGroup, RepMatchResult, ReplicatePeak
from genetrack.repmatch import (
    discover_replicate_files,
    match_replicates,
    parse_replicate_file,
    process_repmatch_files,
)


def _pk(
    chrom: str,
    midpoint: int,
    value: float,
    rep_id: int,
    distance: int = 35,
    strand: str = ".",
) -> ReplicatePeak:
    return ReplicatePeak(
        chrom=chrom,
        midpoint=midpoint,
        value=value,
        distance=distance,
        replicate_id=rep_id,
        strand=strand,
    )


def _write_cwpair_gff(path: Path, rows: list[tuple[str, int, float, int | float]], *, gz: bool = False) -> None:
    lines = []
    for chrom, mid, val, dist in rows:
        lines.append(f"{chrom}\tcwpair\t.\t{mid}\t{mid + 1}\t{val}\t.\t.\tcw_distance={dist}\n")
    content = "".join(lines)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(content)
    else:
        path.write_text(content, encoding="utf-8")


def _write_genetrack_gff(
    path: Path,
    rows: list[tuple[str, int, int, float, str]],
    *,
    gz: bool = False,
) -> None:
    lines = ["##gff-version 3\n"]
    for chrom, start, end, val, strand in rows:
        lines.append(f"{chrom}\tgenetrack\t.\t{start}\t{end}\t{val}\t{strand}\t.\tstddev=2.5;height=15.0\n")
    content = "".join(lines)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(content)
    else:
        path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. File parsing tests
# ---------------------------------------------------------------------------


def test_parse_cwpair_gff_int_and_legacy_float_distance(tmp_path: Path) -> None:
    gff = tmp_path / "cwpair.gff"
    gff.write_text(
        "# comment line\n"
        "\n"
        "chr1\tcwpair\t.\t100\t101\t250.5\t.\t.\tcw_distance=35\n"
        "chr1\tcwpair\t.\t500\t501\t120.0\t.\t.\tcw_distance=35.0\n"
        "chr2\tcwpair\t.\t200\t201\t80.0\t.\t.\tid=3;cw_distance=-12.0;extra=ok\n",
        encoding="utf-8",
    )
    peaks = parse_replicate_file(gff, replicate_id=1)
    assert len(peaks) == 3
    assert peaks[0] == _pk("chr1", 100, 250.5, 1, distance=35)
    assert peaks[1] == _pk("chr1", 500, 120.0, 1, distance=35)
    assert peaks[2] == _pk("chr2", 200, 80.0, 1, distance=-12)


def test_parse_cwpair_txt_and_headers(tmp_path: Path) -> None:
    txt = tmp_path / "cwpair.txt"
    txt.write_text(
        "# header comment\n"
        "chrom\tstart\tend\tvalue\tcw_distance\n"
        "chr1\t100\t101\t50.0\t30\n"
        "chr1\t300\t301\t75.5\t40.0\n",
        encoding="utf-8",
    )
    peaks = parse_replicate_file(txt, replicate_id=2)
    assert len(peaks) == 2
    assert peaks[0] == _pk("chr1", 100, 50.0, 2, distance=30)
    assert peaks[1] == _pk("chr1", 300, 75.5, 2, distance=40)


def test_parse_direct_genetrack_gff_and_gz(tmp_path: Path) -> None:
    gff_gz = tmp_path / "genetrack.gff.gz"
    _write_genetrack_gff(
        gff_gz,
        [
            ("chr1", 90, 110, 100.0, "+"),
            ("chr1", 125, 145, 95.0, "-"),
        ],
        gz=True,
    )
    peaks = parse_replicate_file(gff_gz, replicate_id=1)
    assert len(peaks) == 2
    assert peaks[0] == _pk("chr1", 100, 100.0, 1, distance=0, strand="+")
    assert peaks[1] == _pk("chr1", 135, 95.0, 1, distance=0, strand="-")


def test_parse_bed6_file(tmp_path: Path) -> None:
    bed = tmp_path / "peaks.bed"
    bed.write_text(
        "track name=peaks\n"
        "chr1\t99\t100\tpeak1\t42.0\t+\n"
        "chr1\t190\t210\tpeak2\t88.5\t-\n",
        encoding="utf-8",
    )
    peaks = parse_replicate_file(bed, replicate_id=3)
    assert len(peaks) == 2
    assert peaks[0] == _pk("chr1", 100, 42.0, 3, distance=0, strand="+")
    assert peaks[1] == _pk("chr1", 200, 88.5, 3, distance=0, strand="-")


# ---------------------------------------------------------------------------
# 2. Multi-replicate matching (2-rep, 3-rep, 4-rep; closest, largest, all)
# ---------------------------------------------------------------------------


def test_two_replicate_closest_vs_largest() -> None:
    # Rep 1 has peak at 100. Rep 2 has a closer weak peak (105, val=20)
    # and a farther strong peak (130, val=500) within distance=50.
    reps = {
        1: [_pk("chr1", 100, 100.0, 1, distance=30)],
        2: [
            _pk("chr1", 105, 20.0, 2, distance=32),
            _pk("chr1", 130, 500.0, 2, distance=34),
        ],
    }

    res_closest = match_replicates(reps, method="closest", distance=50, num_required=2)
    assert len(res_closest.groups) == 1
    assert res_closest.groups[0].peaks[2].midpoint == 105
    assert len(res_closest.orphans) == 1
    assert res_closest.orphans[0].midpoint == 130

    res_largest = match_replicates(reps, method="largest", distance=50, num_required=2)
    assert len(res_largest.groups) == 1
    assert res_largest.groups[0].peaks[2].midpoint == 130
    assert len(res_largest.orphans) == 1
    assert res_largest.orphans[0].midpoint == 105


def test_three_replicate_full_and_partial_matches_no_unboundlocal() -> None:
    # Regression for legacy Bug 2 (3+-replicate UnboundLocalError: peak).
    reps = {
        1: [
            _pk("chr1", 100, 80.0, 1, distance=34),
            _pk("chr1", 500, 60.0, 1, distance=30),
        ],
        2: [
            _pk("chr1", 104, 90.0, 2, distance=36),
            _pk("chr1", 900, 50.0, 2, distance=32),
        ],
        3: [
            _pk("chr1", 108, 70.0, 3, distance=38),
            _pk("chr1", 506, 65.0, 3, distance=32),
            _pk("chr1", 905, 55.0, 3, distance=34),
        ],
    }

    res = match_replicates(reps, method="closest", distance=20, num_required=2)
    assert len(res.groups) == 3
    assert len(res.orphans) == 0
    # 1 group with all 3 reps (100/104/108), 2 groups with 2 reps (500/506 and 900/905)
    assert res.replicate_count_hist[1] == 0
    assert res.replicate_count_hist[2] == 2
    assert res.replicate_count_hist[3] == 1

    by_mid = {g.midpoint: g for g in res.groups}
    assert set(by_mid[104].peaks.keys()) == {1, 2, 3}
    assert by_mid[104].peakpeak_distance == 8
    assert by_mid[104].median_distance == 36
    assert set(by_mid[503].peaks.keys()) == {1, 3}
    assert set(by_mid[902].peaks.keys()) == {2, 3}


def test_four_replicate_matching_and_num_required_3() -> None:
    reps = {
        1: [_pk("chr1", 200, 100.0, 1, 30), _pk("chr1", 800, 50.0, 1, 30)],
        2: [_pk("chr1", 205, 110.0, 2, 32), _pk("chr1", 805, 55.0, 2, 32)],
        3: [_pk("chr1", 210, 120.0, 3, 34)],
        4: [_pk("chr1", 208, 130.0, 4, 36), _pk("chr1", 1500, 40.0, 4, 36)],
    }

    res_req3 = match_replicates(reps, method="closest", distance=25, num_required=3)
    assert len(res_req3.groups) == 1
    assert res_req3.groups[0].num_replicates == 4
    # 800 (rep1), 805 (rep2), 1500 (rep4) fail num_required=3 -> all 3 remain orphans!
    assert len(res_req3.orphans) == 3
    assert {p.midpoint for p in res_req3.orphans} == {800, 805, 1500}

    res_req2 = match_replicates(reps, method="largest", distance=25, num_required=2)
    assert len(res_req2.groups) == 2
    assert len(res_req2.orphans) == 1
    assert res_req2.orphans[0].midpoint == 1500


def test_duplicate_midpoints_never_double_matched() -> None:
    reps = {
        1: [
            _pk("chr1", 100, 200.0, 1, 30),
            _pk("chr1", 100, 50.0, 1, 32),
        ],
        2: [
            _pk("chr1", 100, 180.0, 2, 31),
            _pk("chr1", 100, 40.0, 2, 33),
        ],
    }
    res = match_replicates(reps, method="closest", distance=10, num_required=2)
    assert len(res.groups) == 2
    assert len(res.orphans) == 0
    matched_rep1_vals = sorted(g.peaks[1].value for g in res.groups)
    matched_rep2_vals = sorted(g.peaks[2].value for g in res.groups)
    assert matched_rep1_vals == [50.0, 200.0]
    assert matched_rep2_vals == [40.0, 180.0]


# ---------------------------------------------------------------------------
# 3. Regression tests for Bugs 1-5
# ---------------------------------------------------------------------------


def test_cross_chromosome_isolation_same_coordinate() -> None:
    # Regression for Bug 2: chr7:100 and chr9:100 must NEVER match across chromosomes!
    reps = {
        1: [_pk("chr7", 100, 100.0, 1, 35)],
        2: [_pk("chr9", 100, 100.0, 2, 35)],
    }
    res = match_replicates(reps, method="closest", distance=50, num_required=2)
    assert len(res.groups) == 0
    assert len(res.orphans) == 2
    assert {p.chrom for p in res.orphans} == {"chr7", "chr9"}


def test_inclusive_distance_step_not_multiple_and_progressive_enlargement() -> None:
    # distance=25, distance_step=10 -> steps [0, 10, 20, 25] (inclusive of 25!)
    # Rep 1 at 100, Rep 2 at 125 (distance 25 -> must match at final step 25!)
    # Also test progressive clustering:
    # Rep 1 at 500, Rep 2 at 504 (dist 4), Rep 3 at 525 (dist 21 from 504, dist 25 from 500)
    # At d=10, {1:500, 2:504} forms; at d=25, group enlarges to include 3:525!
    reps = {
        1: [_pk("chr1", 100, 50.0, 1), _pk("chr1", 500, 80.0, 1)],
        2: [_pk("chr1", 125, 60.0, 2), _pk("chr1", 504, 85.0, 2)],
        3: [_pk("chr1", 525, 90.0, 3)],
    }
    res = match_replicates(
        reps, method="closest", distance=25, distance_step=10, num_required=2
    )
    assert len(res.groups) == 2
    assert len(res.orphans) == 0
    by_chrom_pos = sorted(res.groups, key=lambda g: g.midpoint)
    assert by_chrom_pos[0].num_replicates == 2
    assert by_chrom_pos[0].peakpeak_distance == 25
    assert by_chrom_pos[1].num_replicates == 3
    assert set(by_chrom_pos[1].peaks.keys()) == {1, 2, 3}


def test_median_ratio_normalization_key_and_summary_gff(tmp_path: Path) -> None:
    # Rep 1 values: [10, 20, 30] -> median 20.0
    # Rep 2 values: [100, 200, 300] -> median 200.0 (10x deeper library)
    # Global median of replicate medians = (20 + 200) / 2 = 110.0
    # Normalized values:
    #   Group 1: rep1 10*(110/20)=55, rep2 100*(110/200)=55 -> 55.0
    #   Group 2: rep1 20*(110/20)=110, rep2 200*(110/200)=110 -> 110.0
    #   Group 3: rep1 30*(110/20)=165, rep2 300*(110/200)=165 -> 165.0
    r1 = tmp_path / "alpha_rep1.gff"
    r2 = tmp_path / "beta_rep2.gff"
    _write_cwpair_gff(r1, [("chr1", 100, 10.0, 30), ("chr1", 300, 20.0, 35), ("chr1", 500, 30.0, 40)])
    _write_cwpair_gff(r2, [("chr1", 102, 100.0, 30), ("chr1", 302, 200.0, 35), ("chr1", 502, 300.0, 40)])

    out_dir = tmp_path / "out"
    results = process_repmatch_files(
        [r1, r2],
        output_dir=out_dir,
        method="closest",
        distance=20,
        generate_plots=False,
    )
    assert len(results) == 1
    res = results[0]
    assert res.replicate_medians == {1: pytest.approx(20.0), 2: pytest.approx(200.0)}
    assert res.global_median == pytest.approx(110.0)
    assert [g.normalized_value for g in res.groups] == [
        pytest.approx(55.0),
        pytest.approx(110.0),
        pytest.approx(165.0),
    ]

    # Verify key.txt contents
    key_text = (out_dir / "key.txt").read_text(encoding="utf-8")
    assert "20.0000" in key_text
    assert "200.0000" in key_text
    assert "# global_median\t110.0000" in key_text

    # Verify summary.gff has integer start/end and normalized score (Bug 1 fix!)
    gff_lines = [
        ln for ln in (out_dir / "summary.gff").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(gff_lines) == 3
    for line, expected_mid, expected_score in zip(
        gff_lines, [101, 301, 501], [55.0, 110.0, 165.0], strict=True
    ):
        cols = line.split("\t")
        assert len(cols) == 9
        assert cols[3] == str(expected_mid)
        assert cols[4] == str(expected_mid + 1)
        assert "." not in cols[3] and "." not in cols[4]
        assert float(cols[5]) == pytest.approx(expected_score)
        assert "cw_distance=" in cols[8]


def test_zero_orphans_no_keyerror_and_plot_generation(tmp_path: Path) -> None:
    # Regression for Bug 3: 0-orphan datasets previously raised KeyError: 1!
    r1 = tmp_path / "repA.gff"
    r2 = tmp_path / "repB.gff"
    _write_cwpair_gff(r1, [("chr1", 100, 50.0, 35), ("chr1", 400, 80.0, 35)])
    _write_cwpair_gff(r2, [("chr1", 102, 55.0, 35), ("chr1", 402, 75.0, 35)])

    out_dir = tmp_path / "out_plots"
    results = process_repmatch_files(
        [r1, r2],
        output_dir=out_dir,
        method="all",
        distance=20,
        plot_format="png",
        generate_plots=True,
    )
    assert len(results) == 2
    for res in results:
        assert len(res.orphans) == 0
        assert res.replicate_count_hist[1] == 0
        assert res.replicate_count_hist[2] == 2

    for method_name in ("closest", "largest"):
        sub = out_dir / method_name
        assert (sub / "key.txt").is_file()
        assert (sub / "summary.gff").is_file()
        assert (sub / "detail.txt").is_file()
        assert (sub / "orphan.txt").is_file()
        assert (sub / "histogram.png").is_file()
        assert (sub / "histogram.png").stat().st_size > 0
        assert (sub / "combined.png").is_file()
        assert (sub / "combined.png").stat().st_size > 0

    # Ensure matplotlib closed all figures (no figure leak)
    from matplotlib import pyplot as plt

    assert plt.get_fignums() == []


def test_empty_and_unmatched_replicate_no_zerodivision(caplog: pytest.LogCaptureFixture) -> None:
    # Case A: Rep 3 is completely empty -> replicate_medians[3] == 0.0, no ZeroDivisionError
    reps_empty = {
        1: [_pk("chr1", 100, 40.0, 1)],
        2: [_pk("chr1", 105, 80.0, 2)],
        3: [],
    }
    res = match_replicates(reps_empty, method="closest", distance=20, num_required=2)
    assert len(res.groups) == 1
    assert res.replicate_medians[3] == 0.0
    assert res.global_median == pytest.approx(60.0)
    assert res.groups[0].normalized_value == pytest.approx(60.0)

    # Case B: Rep 3 has peaks that don't match anything -> unmatched replicate
    reps_unmatched = {
        1: [_pk("chr1", 100, 40.0, 1)],
        2: [_pk("chr1", 105, 80.0, 2)],
        3: [_pk("chr2", 9000, 50.0, 3)],
    }
    res2 = match_replicates(reps_unmatched, method="closest", distance=20, num_required=2)
    assert len(res2.groups) == 1
    assert len(res2.orphans) == 1
    assert res2.replicate_medians[3] == 0.0

    # Case C: Matched peaks all have value 0.0 -> global_median == 0.0, warning logged, no crash
    reps_zero = {
        1: [_pk("chr1", 100, 0.0, 1)],
        2: [_pk("chr1", 102, 0.0, 2)],
    }
    with caplog.at_level(logging.WARNING, logger="genetrack.repmatch"):
        res3 = match_replicates(reps_zero, method="closest", distance=20, num_required=2)
    assert res3.global_median == 0.0
    assert res3.groups[0].normalized_value == 0.0
    assert any("median" in rec.message.lower() for rec in caplog.records)


def test_rectangular_detail_txt_on_partial_matches(tmp_path: Path) -> None:
    # Regression for Bug 4: 2-of-3 partial matches must produce rectangular detail.txt!
    r1 = tmp_path / "r1.gff"
    r2 = tmp_path / "r2.gff"
    r3 = tmp_path / "r3.gff"
    # Group at 100: reps 1, 2, 3
    # Group at 400: reps 1, 3 (rep 2 absent)
    # Group at 800: reps 2, 3 (rep 1 absent)
    _write_cwpair_gff(r1, [("chr1", 100, 50.0, 30), ("chr1", 400, 60.0, 32)])
    _write_cwpair_gff(r2, [("chr1", 102, 55.0, 30), ("chr1", 800, 70.0, 34)])
    _write_cwpair_gff(r3, [("chr1", 104, 65.0, 30), ("chr1", 405, 75.0, 32), ("chr1", 803, 85.0, 34)])

    out_dir = tmp_path / "out_rect"
    process_repmatch_files(
        [r1, r2, r3],
        output_dir=out_dir,
        method="closest",
        distance=20,
        num_required=2,
        fmt="txt",
        generate_plots=False,
    )

    detail_lines = (out_dir / "detail.txt").read_text(encoding="utf-8").splitlines()
    assert len(detail_lines) == 4  # header + 3 matched groups
    header = detail_lines[0].split("\t")
    expected_ncols = 7 + 6 * 3  # 7 group cols + 6 cols * 3 reps = 25
    assert len(header) == expected_ncols

    rows = [ln.split("\t") for ln in detail_lines[1:]]
    for row in rows:
        assert len(row) == expected_ncols

    # Row for midpoint ~402 (rep 2 absent -> cols 13..18 are '.', '.', '.', '.', '.', '2')
    row_400 = [r for r in rows if int(r[1]) == 402][0]
    assert row_400[7 + 6 : 7 + 12] == [".", ".", ".", ".", ".", "2"]

    # Row for midpoint ~801 (rep 1 absent -> cols 7..12 are '.', '.', '.', '.', '.', '1')
    row_800 = [r for r in rows if int(r[1]) == 801][0]
    assert row_800[7 : 7 + 6] == [".", ".", ".", ".", ".", "1"]

    # Also verify summary.txt was written cleanly
    summary_lines = (out_dir / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert len(summary_lines) == 4


def test_direct_genetrack_gff_strand_aware_and_unaware(tmp_path: Path) -> None:
    # Direct genetrack GFF without Perl conversion!
    # Rep 1 has '+' peak centered at 100 (90..110) and '-' peak centered at 102 (92..112).
    # Rep 2 has '-' peak centered at 101 (91..111) only.
    g1 = tmp_path / "sample1_genetrack.gff"
    g2 = tmp_path / "sample2_genetrack.gff"
    _write_genetrack_gff(
        g1,
        [
            ("chr1", 90, 110, 200.0, "+"),
            ("chr1", 92, 112, 50.0, "-"),
        ],
    )
    _write_genetrack_gff(
        g2,
        [
            ("chr1", 91, 111, 60.0, "-"),
        ],
    )

    # strand_aware=False: Rep 1's stronger '+' peak (200.0) seeds first and matches Rep 2's '-' peak!
    res_unaware = process_repmatch_files(
        [g1, g2],
        output_dir=tmp_path / "unaware",
        distance=10,
        strand_aware=False,
        generate_plots=False,
    )[0]
    assert len(res_unaware.groups) == 1
    assert res_unaware.groups[0].peaks[1].strand == "+"
    assert res_unaware.groups[0].peaks[2].strand == "-"
    assert res_unaware.groups[0].median_distance == 0

    # strand_aware=True: '+' and '-' are strictly partitioned; '-' matches '-' and '+' is orphan!
    res_aware = process_repmatch_files(
        [g1, g2],
        output_dir=tmp_path / "aware",
        distance=10,
        strand_aware=True,
        generate_plots=False,
    )[0]
    assert len(res_aware.groups) == 1
    assert res_aware.groups[0].peaks[1].strand == "-"
    assert res_aware.groups[0].peaks[2].strand == "-"
    assert len(res_aware.orphans) == 1
    assert res_aware.orphans[0].strand == "+"

    # Verify strand is preserved in summary.gff when strand_aware=True
    summary_cols = (tmp_path / "aware" / "summary.gff").read_text(encoding="utf-8").strip().split("\t")
    assert summary_cols[6] == "-"


def test_directory_vs_explicit_file_discovery(tmp_path: Path) -> None:
    # Directory with S_* files + D_*/O_*/statistics.txt -> should select ONLY S_* files
    cwpair_dir = tmp_path / "cwpair_dir"
    cwpair_dir.mkdir()
    _write_cwpair_gff(cwpair_dir / "S_rep1.gff", [("chr1", 100, 50.0, 35)])
    _write_cwpair_gff(cwpair_dir / "S_rep2.gff", [("chr1", 105, 60.0, 35)])
    _write_cwpair_gff(cwpair_dir / "D_rep1.gff", [("chr1", 999, 10.0, 35)])
    _write_cwpair_gff(cwpair_dir / "O_rep1.gff", [("chr1", 888, 10.0, 35)])
    (cwpair_dir / "statistics.txt").write_text("stats\n", encoding="utf-8")
    (cwpair_dir / "summary.gff").write_text("chr1\tx\t.\t1\t2\t1\t.\t.\t.\n", encoding="utf-8")

    found_s = discover_replicate_files([cwpair_dir])
    assert [p.name for p in found_s] == ["S_rep1.gff", "S_rep2.gff"]

    # Directory WITHOUT S_* files -> should pick peak files and skip output/non-peak files
    plain_dir = tmp_path / "plain_dir"
    plain_dir.mkdir()
    _write_cwpair_gff(plain_dir / "condA_bio1.gff", [("chr1", 100, 50.0, 35)])
    _write_cwpair_gff(plain_dir / "condA_bio2.gff", [("chr1", 105, 60.0, 35)])
    (plain_dir / "key.txt").write_text("key\n", encoding="utf-8")
    (plain_dir / "detail.txt").write_text("detail\n", encoding="utf-8")
    (plain_dir / "orphan.txt").write_text("orphan\n", encoding="utf-8")
    (plain_dir / "my_output.gff").write_text("chr1\tx\t.\t1\t2\t1\t.\t.\t.\n", encoding="utf-8")

    found_plain = discover_replicate_files([plain_dir])
    assert [p.name for p in found_plain] == ["condA_bio1.gff", "condA_bio2.gff"]

    # Process directly from directory without explicit output_dir
    results = process_repmatch_files([plain_dir], distance=20, generate_plots=False)
    assert len(results) == 1
    assert len(results[0].groups) == 1


def test_cw_distance_limits_filtering() -> None:
    reps = {
        1: [_pk("chr1", 100, 50.0, 1, distance=35), _pk("chr1", 500, 50.0, 1, distance=250)],
        2: [_pk("chr1", 102, 55.0, 2, distance=35), _pk("chr1", 502, 55.0, 2, distance=250)],
    }
    res = match_replicates(reps, distance=20, low_limit=0, up_limit=100)
    assert len(res.groups) == 1
    assert res.groups[0].midpoint == 101
    assert len(res.orphans) == 0


def test_invalid_arguments_raise() -> None:
    reps = {1: [], 2: []}
    with pytest.raises(ValueError):
        match_replicates(reps, method="unknown")
    with pytest.raises(ValueError):
        match_replicates(reps, distance=-1)
    with pytest.raises(ValueError):
        match_replicates(reps, num_required=1)
    with pytest.raises(ValueError):
        match_replicates(reps, low_limit=100, up_limit=50)


# ---------------------------------------------------------------------------
# 4. convert.py tests (legacy mode + recenter + strand-shifting + gz)
# ---------------------------------------------------------------------------


def test_convert_legacy_mode_matches_perl_script(tmp_path: Path) -> None:
    src = tmp_path / "genetrack.gff"
    dst = tmp_path / "repmatch_legacy.gff"
    src.write_text(
        "# comment\n"
        "\n"
        "chr1\tgenetrack\t.\t90\t110\t125.5\t+\t.\tstddev=2.1;height=30.0\n"
        "chr1\tgenetrack\t.\t190\t210\t88.0\t-\t.\tstddev=1.8;height=22.0\n",
        encoding="utf-8",
    )

    count = convert_genetrack_to_repmatch_gff(src, dst, fragment_size=40)
    assert count == 2

    lines = dst.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0] == "chr1\tgenetrack\t.\t90\t110\t125.5\t+\t.\tcw_distance=40"
    assert lines[1] == "chr1\tgenetrack\t.\t190\t210\t88.0\t-\t.\tcw_distance=40"

    # Output should parse cleanly via parse_replicate_file
    parsed = parse_replicate_file(dst, replicate_id=1)
    assert [p.midpoint for p in parsed] == [100, 200]
    assert [p.distance for p in parsed] == [40, 40]


def test_convert_recenter_and_shift_strands_with_clamping_and_gz(tmp_path: Path) -> None:
    src = tmp_path / "genetrack.gff.gz"
    _write_genetrack_gff(
        src,
        [
            ("chr1", 90, 110, 100.0, "+"),   # center 100 -> +20 => 120..121
            ("chr1", 130, 150, 95.0, "-"),   # center 140 -> -20 => 120..121
            ("chr1", 5, 15, 50.0, "-"),      # center 10 -> -20 => clamped to 1..2
            ("chr1", 200, 220, 75.0, "."),   # center 210 -> unshifted => 210..211
        ],
        gz=True,
    )

    # Recenter only (no strand shift)
    dst_recenter = tmp_path / "recentered.gff"
    n1 = convert_genetrack_to_repmatch_gff(
        src, dst_recenter, fragment_size=40, recenter_to_midpoint=True
    )
    assert n1 == 4
    rec_rows = [ln.split("\t") for ln in dst_recenter.read_text(encoding="utf-8").splitlines()]
    assert [(int(r[3]), int(r[4]), r[8]) for r in rec_rows] == [
        (100, 101, "cw_distance=40"),
        (140, 141, "cw_distance=40"),
        (10, 11, "cw_distance=40"),
        (210, 211, "cw_distance=40"),
    ]

    # Shift strands + gzipped output
    dst_shift = tmp_path / "shifted.gff.gz"
    n2 = convert_genetrack_to_repmatch_gff(
        src, dst_shift, fragment_size=40, shift_strands=True
    )
    assert n2 == 4
    with gzip.open(dst_shift, "rt", encoding="utf-8") as fh:
        shift_rows = [ln.strip().split("\t") for ln in fh if ln.strip()]
    assert [(int(r[3]), int(r[4]), r[6], r[8]) for r in shift_rows] == [
        (120, 121, "+", "cw_distance=40"),
        (120, 121, "-", "cw_distance=40"),
        (1, 2, "-", "cw_distance=40"),
        (210, 211, ".", "cw_distance=40"),
    ]


# ---------------------------------------------------------------------------
# 5. Speed benchmark sanity check (DSU next-alive index)
# ---------------------------------------------------------------------------


def test_repmatch_speed_on_large_3rep_dataset() -> None:
    n_peaks = 15_000
    reps = {
        1: [_pk("chr1", i * 100, float((i % 97) + 10), 1, 35) for i in range(1, n_peaks + 1)],
        2: [_pk("chr1", i * 100 + 3, float((i % 89) + 12), 2, 35) for i in range(1, n_peaks + 1)],
        3: [_pk("chr1", i * 100 - 2, float((i % 83) + 15), 3, 35) for i in range(1, n_peaks + 1)],
    }
    t0 = time.perf_counter()
    res = match_replicates(reps, method="closest", distance=25, distance_step=5, num_required=2)
    elapsed = time.perf_counter() - t0
    assert len(res.groups) == n_peaks
    assert len(res.orphans) == 0
    assert res.replicate_count_hist[3] == n_peaks
    assert elapsed < 3.0


def test_pdf_plots_on_zero_group_dataset_and_natural_chrom_order(tmp_path: Path) -> None:
    # 0 matched groups (all orphans) -> PDF plots must still succeed without crashing
    r1 = tmp_path / "r1.gff"
    r2 = tmp_path / "r2.gff"
    _write_cwpair_gff(r1, [("chr10", 100, 50.0, 35), ("chr2", 100, 50.0, 35), ("chrX", 100, 50.0, 35)])
    _write_cwpair_gff(r2, [("chr1", 900, 50.0, 35), ("chrM", 900, 50.0, 35)])

    out_dir = tmp_path / "zero_groups_pdf"
    res = process_repmatch_files(
        [r1, r2],
        output_dir=out_dir,
        distance=10,
        plot_format="pdf",
        generate_plots=True,
    )[0]
    assert len(res.groups) == 0
    assert len(res.orphans) == 5
    assert [p.chrom for p in res.orphans] == ["chr1", "chr2", "chr10", "chrX", "chrM"]
    assert (out_dir / "histogram.pdf").stat().st_size > 0
    assert (out_dir / "combined.pdf").stat().st_size > 0

    orphan_lines = (out_dir / "orphan.txt").read_text(encoding="utf-8").splitlines()
    assert len(orphan_lines) == 6  # header + 5 orphans
    assert [ln.split("\t")[0] for ln in orphan_lines[1:]] == ["chr1", "chr2", "chr10", "chrX", "chrM"]


def test_convert_empty_and_header_only_gff(tmp_path: Path) -> None:
    src = tmp_path / "empty.gff"
    dst = tmp_path / "out.gff"
    src.write_text("# comment\nchrom\tsource\tfeat\tstart\tend\tscore\tstrand\tframe\tattrs\n", encoding="utf-8")
    assert convert_genetrack_to_repmatch_gff(src, dst, fragment_size=50) == 0
    assert dst.read_text(encoding="utf-8") == ""


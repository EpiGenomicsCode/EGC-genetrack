"""Comprehensive test suite for genetrack.repmatch."""

from __future__ import annotations

import gzip
import logging
import time
from pathlib import Path

import pytest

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
    # Legacy sequential seeding (legacy=True): Rep 1 seeds first at 100.
    # Rep 2 has a closer weak peak (105, val=20) and a farther strong peak (130, val=500).
    reps = {
        1: [_pk("chr1", 100, 100.0, 1, distance=30)],
        2: [
            _pk("chr1", 105, 20.0, 2, distance=32),
            _pk("chr1", 130, 500.0, 2, distance=34),
        ],
    }

    res_closest = match_replicates(reps, method="closest", distance=50, num_required=2, legacy=True)
    assert len(res_closest.groups) == 1
    assert res_closest.groups[0].peaks[2].midpoint == 105
    assert len(res_closest.orphans) == 1
    assert res_closest.orphans[0].midpoint == 130

    res_largest = match_replicates(reps, method="largest", distance=50, num_required=2, legacy=True)
    assert len(res_largest.groups) == 1
    assert res_largest.groups[0].peaks[2].midpoint == 130
    assert len(res_largest.orphans) == 1
    assert res_largest.orphans[0].midpoint == 105

    # Modern default (order_independent=True): when Rep 1's peak is the strongest seed,
    # closest vs largest still distinguishes Rep 2's closer weak vs farther strong candidate.
    reps_modern = {
        1: [_pk("chr1", 100, 1000.0, 1, distance=30)],
        2: [
            _pk("chr1", 105, 20.0, 2, distance=32),
            _pk("chr1", 130, 500.0, 2, distance=34),
        ],
    }
    res_mod_closest = match_replicates(reps_modern, method="closest", distance=50, num_required=2)
    assert res_mod_closest.groups[0].peaks[2].midpoint == 105
    res_mod_largest = match_replicates(reps_modern, method="largest", distance=50, num_required=2)
    assert res_mod_largest.groups[0].peaks[2].midpoint == 130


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
        legacy=True,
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
# 4. Speed benchmark sanity check (DSU next-alive index)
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


# ---------------------------------------------------------------------------
# 5. Byte-for-byte parity tests: low_memory=True vs low_memory=False
# ---------------------------------------------------------------------------


def _assert_repmatch_dirs_byte_identical(
    dir_a: Path,
    dir_b: Path,
    *,
    fmt: str = "gff",
    methods: tuple[str, ...] = (),
) -> None:
    summary_name = "summary.gff" if fmt in {"gff", "gff3"} else "summary.txt"
    expected_files = ("key.txt", summary_name, "detail.txt", "orphan.txt")
    subdirs = [Path(m) for m in methods] if methods else [Path(".")]
    for sub in subdirs:
        for fname in expected_files:
            pa = dir_a / sub / fname
            pb = dir_b / sub / fname
            assert pa.is_file(), f"Missing {pa}"
            assert pb.is_file(), f"Missing {pb}"
            assert pa.read_bytes() == pb.read_bytes(), (
                f"Byte mismatch in {sub / fname}:\n"
                f"--- standard ---\n{pa.read_text(encoding='utf-8')[:600]}\n"
                f"--- low_memory ---\n{pb.read_text(encoding='utf-8')[:600]}"
            )


def _assert_result_metadata_parity(
    std_results: list[RepMatchResult],
    low_results: list[RepMatchResult],
) -> None:
    assert len(std_results) == len(low_results)
    for std, low in zip(std_results, low_results, strict=True):
        assert low.method == std.method
        assert low.groups == []
        assert low.orphans == []
        assert low.replicate_files == std.replicate_files
        assert low.replicate_count_hist == std.replicate_count_hist
        assert low.global_median == pytest.approx(std.global_median)
        assert low.global_median_distance == pytest.approx(std.global_median_distance)
        assert low.null_shifted_groups == std.null_shifted_groups
        if std.empirical_fdr is None:
            assert low.empirical_fdr is None
        else:
            assert low.empirical_fdr == pytest.approx(std.empirical_fdr)
        assert set(low.replicate_medians.keys()) == set(std.replicate_medians.keys())
        for k, v in std.replicate_medians.items():
            assert low.replicate_medians[k] == pytest.approx(v)
        assert sum(v for k, v in low.replicate_count_hist.items() if k >= 2) == len(std.groups)
        assert low.replicate_count_hist.get(1, 0) == len(std.orphans)


@pytest.mark.parametrize("method", ["closest", "largest", "all"])
@pytest.mark.parametrize("fmt", ["gff", "txt"])
def test_low_memory_parity_2rep_3rep_partial_and_distance_step(
    tmp_path: Path, method: str, fmt: str
) -> None:
    r1 = tmp_path / "rep1.gff"
    r2 = tmp_path / "rep2.gff"
    r3 = tmp_path / "rep3.gff"
    _write_cwpair_gff(
        r1,
        [
            ("chr10", 100, 80.0, 34),
            ("chr1", 100, 120.0, 30),
            ("chr1", 500, 60.0, 28),
            ("chr1", 900, 45.0, 32),
            ("chr2", 200, 25.0, 35),
            ("chrX", 400, 99.0, 40),
        ],
    )
    _write_cwpair_gff(
        r2,
        [
            ("chr10", 106, 95.0, 36),
            ("chr1", 105, 30.0, 32),
            ("chr1", 122, 400.0, 34),
            ("chr1", 504, 85.0, 30),
            ("chr1", 1200, 50.0, 38),
            ("chr2", 225, 65.0, 35),
        ],
    )
    _write_cwpair_gff(
        r3,
        [
            ("chr10", 103, 70.0, 38),
            ("chr1", 110, 90.0, 31),
            ("chr1", 525, 110.0, 32),
            ("chr1", 1205, 55.0, 36),
            ("chrM", 750, 40.0, 33),
        ],
    )

    out_std = tmp_path / f"std_{method}_{fmt}"
    out_low = tmp_path / f"low_{method}_{fmt}"
    kwargs = dict(
        method=method,
        distance=25,
        distance_step=10,
        num_required=2,
        fmt=fmt,
        generate_plots=False,
    )
    std_res = process_repmatch_files([r1, r2, r3], output_dir=out_std, low_memory=False, **kwargs)
    low_res = process_repmatch_files([r1, r2, r3], output_dir=out_low, low_memory=True, **kwargs)

    _assert_result_metadata_parity(std_res, low_res)
    _assert_repmatch_dirs_byte_identical(
        out_std,
        out_low,
        fmt=fmt,
        methods=("closest", "largest") if method == "all" else (),
    )


def test_low_memory_parity_4rep_duplicate_midpoints_and_num_required_3(tmp_path: Path) -> None:
    r1 = tmp_path / "r1.gff"
    r2 = tmp_path / "r2.gff"
    r3 = tmp_path / "r3.gff"
    r4 = tmp_path / "r4.gff"
    _write_cwpair_gff(
        r1,
        [
            ("chr1", 100, 200.0, 30),
            ("chr1", 100, 50.0, 32),
            ("chr1", 400, 75.0, 34),
            ("chr1", 800, 50.0, 30),
        ],
    )
    _write_cwpair_gff(
        r2,
        [
            ("chr1", 100, 180.0, 31),
            ("chr1", 100, 40.0, 33),
            ("chr1", 404, 80.0, 35),
            ("chr1", 805, 55.0, 32),
        ],
    )
    _write_cwpair_gff(
        r3,
        [
            ("chr1", 102, 160.0, 32),
            ("chr1", 100, 45.0, 34),
            ("chr1", 409, 90.0, 36),
        ],
    )
    _write_cwpair_gff(
        r4,
        [
            ("chr1", 101, 170.0, 33),
            ("chr1", 407, 95.0, 37),
            ("chr1", 1500, 40.0, 36),
        ],
    )

    for num_req in (2, 3):
        out_std = tmp_path / f"std_n{num_req}"
        out_low = tmp_path / f"low_n{num_req}"
        std_res = process_repmatch_files(
            [r1, r2, r3, r4],
            output_dir=out_std,
            method="closest",
            distance=20,
            distance_step=5,
            num_required=num_req,
            generate_plots=False,
            low_memory=False,
        )
        low_res = process_repmatch_files(
            [r1, r2, r3, r4],
            output_dir=out_low,
            method="closest",
            distance=20,
            distance_step=5,
            num_required=num_req,
            generate_plots=False,
            low_memory=True,
        )
        _assert_result_metadata_parity(std_res, low_res)
        _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")


@pytest.mark.parametrize("strand_aware", [False, True])
def test_low_memory_parity_direct_genetrack_gff_and_gz(
    tmp_path: Path, strand_aware: bool
) -> None:
    g1 = tmp_path / "gt1.gff.gz"
    g2 = tmp_path / "gt2.gff"
    g3 = tmp_path / "gt3.gff.gz"
    _write_genetrack_gff(
        g1,
        [
            ("chr1", 90, 110, 200.0, "+"),
            ("chr1", 92, 112, 50.0, "-"),
            ("chr1", 290, 310, 80.0, "+"),
            ("chr2", 190, 210, 60.0, "-"),
        ],
        gz=True,
    )
    _write_genetrack_gff(
        g2,
        [
            ("chr1", 91, 111, 60.0, "-"),
            ("chr1", 292, 312, 70.0, "+"),
            ("chr2", 193, 213, 65.0, "-"),
        ],
    )
    _write_genetrack_gff(
        g3,
        [
            ("chr1", 93, 113, 180.0, "+"),
            ("chr1", 94, 114, 55.0, "-"),
            ("chr2", 195, 215, 75.0, "+"),
        ],
        gz=True,
    )

    out_std = tmp_path / f"std_sa_{strand_aware}"
    out_low = tmp_path / f"low_sa_{strand_aware}"
    std_res = process_repmatch_files(
        [g1, g2, g3],
        output_dir=out_std,
        method="closest",
        distance=15,
        strand_aware=strand_aware,
        generate_plots=False,
        low_memory=False,
    )
    low_res = process_repmatch_files(
        [g1, g2, g3],
        output_dir=out_low,
        method="closest",
        distance=15,
        strand_aware=strand_aware,
        generate_plots=False,
        low_memory=True,
    )
    _assert_result_metadata_parity(std_res, low_res)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")


def test_low_memory_parity_zero_orphans_zero_groups_and_plots(tmp_path: Path) -> None:
    # Case A: 0 orphans + PNG plots
    r1 = tmp_path / "zo1.gff"
    r2 = tmp_path / "zo2.gff"
    _write_cwpair_gff(r1, [("chr1", 100, 50.0, 35), ("chr1", 400, 80.0, 35)])
    _write_cwpair_gff(r2, [("chr1", 102, 55.0, 35), ("chr1", 402, 75.0, 35)])

    out_std = tmp_path / "zo_std"
    out_low = tmp_path / "zo_low"
    std_res = process_repmatch_files(
        [r1, r2], output_dir=out_std, distance=20, plot_format="png", generate_plots=True, low_memory=False
    )
    low_res = process_repmatch_files(
        [r1, r2], output_dir=out_low, distance=20, plot_format="png", generate_plots=True, low_memory=True
    )
    _assert_result_metadata_parity(std_res, low_res)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
    assert (out_low / "histogram.png").stat().st_size > 0
    assert (out_low / "combined.png").stat().st_size > 0

    # Case B: 0 matched groups (all orphans)
    a1 = tmp_path / "zg1.gff"
    a2 = tmp_path / "zg2.gff"
    _write_cwpair_gff(a1, [("chr10", 100, 50.0, 35), ("chr2", 100, 50.0, 35)])
    _write_cwpair_gff(a2, [("chr1", 900, 50.0, 35), ("chrM", 900, 50.0, 35)])

    zg_std = tmp_path / "zg_std"
    zg_low = tmp_path / "zg_low"
    std_zg = process_repmatch_files(
        [a1, a2], output_dir=zg_std, distance=10, generate_plots=False, low_memory=False
    )
    low_zg = process_repmatch_files(
        [a1, a2], output_dir=zg_low, distance=10, generate_plots=False, low_memory=True
    )
    _assert_result_metadata_parity(std_zg, low_zg)
    _assert_repmatch_dirs_byte_identical(zg_std, zg_low, fmt="gff")


def test_low_memory_parity_bed6_txt_limits_and_python_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import genetrack.repmatch as repmatch_mod

    b1 = tmp_path / "rep1.bed"
    b2 = tmp_path / "rep2.txt"
    b1.write_text(
        "track name=r1\n"
        "chr1\t99\t100\tcw_distance=30\t42.0\t+\n"
        "chr1\t499\t500\tcw_distance=250\t80.0\t+\n",
        encoding="utf-8",
    )
    b2.write_text(
        "chrom\tstart\tend\tvalue\tcw_distance\n"
        "chr1\t102\t103\t64.0\t32\n"
        "chr1\t502\t503\t90.0\t250\n",
        encoding="utf-8",
    )

    out_std = tmp_path / "mixed_std"
    out_nb = tmp_path / "mixed_nb"
    out_py = tmp_path / "mixed_py"

    std_res = process_repmatch_files(
        [b1, b2],
        output_dir=out_std,
        distance=20,
        low_limit=0,
        up_limit=100,
        generate_plots=False,
        low_memory=False,
    )
    nb_res = process_repmatch_files(
        [b1, b2],
        output_dir=out_nb,
        distance=20,
        low_limit=0,
        up_limit=100,
        generate_plots=False,
        low_memory=True,
    )
    monkeypatch.setattr(repmatch_mod, "_HAS_NUMBA", False)
    py_res = process_repmatch_files(
        [b1, b2],
        output_dir=out_py,
        distance=20,
        low_limit=0,
        up_limit=100,
        generate_plots=False,
        low_memory=True,
    )

    _assert_result_metadata_parity(std_res, nb_res)
    _assert_result_metadata_parity(std_res, py_res)
    _assert_repmatch_dirs_byte_identical(out_std, out_nb, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_py, fmt="gff")


# ---------------------------------------------------------------------------
# 7. Resource estimation & communication tests (src/genetrack/resources.py)
# ---------------------------------------------------------------------------


def test_resources_system_detection_and_fast_counter(tmp_path: Path) -> None:
    from genetrack.resources import (
        count_peak_records_fast,
        detect_system_ram_bytes,
        get_current_max_rss_mb,
    )

    ram = detect_system_ram_bytes()
    assert ram is None or ram > 0
    rss_mb = get_current_max_rss_mb()
    assert rss_mb > 0.0

    # Plain GFF with comments, blank lines, header, and trailing line without newline
    gff = tmp_path / "peaks.gff"
    gff.write_text(
        "# comment 1\n"
        "##gff-version 3\n"
        "\n"
        "chrom\tsource\tfeat\tstart\tend\tscore\tstrand\tframe\tattrs\n"
        "chr1\tcwpair\t.\t100\t101\t50.0\t.\t.\tcw_distance=35\n"
        "# inline comment\n"
        "\n"
        "chr1\tcwpair\t.\t200\t201\t60.0\t.\t.\tcw_distance=35\n"
        "chr1\tcwpair\t.\t300\t301\t70.0\t.\t.\tcw_distance=35",
        encoding="utf-8",
    )
    assert count_peak_records_fast(gff) == 3

    # Gzipped file
    gff_gz = tmp_path / "peaks.gff.gz"
    with gzip.open(gff_gz, "wt", encoding="utf-8") as fh:
        fh.write(gff.read_text(encoding="utf-8") + "\n")
    assert count_peak_records_fast(gff_gz) == 3

    # Header-only / empty files
    empty = tmp_path / "empty.gff"
    empty.write_text("# comment only\n", encoding="utf-8")
    assert count_peak_records_fast(empty) == 0

    # Multi-chunk plain-text file (> 1 MiB)
    big_gff = tmp_path / "big.gff"
    row = "chr1\tcwpair\t.\t100000\t100001\t50.0\t.\t.\tcw_distance=35\n"
    n_rows = 25_000
    big_gff.write_text("##gff-version 3\n" + row * n_rows, encoding="utf-8")
    assert big_gff.stat().st_size > 1024 * 1024
    assert count_peak_records_fast(big_gff) == n_rows


def test_resources_genetrack_and_cwpair_estimators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import genetrack.resources as res_mod
    from genetrack.resources import (
        estimate_cwpair_resources,
        estimate_genetrack_resources,
        format_resource_report,
    )

    bam = tmp_path / "sample.bam"
    bam.write_bytes(b"\x00" * 1024)
    gt_stream = estimate_genetrack_resources(
        [bam], streaming=True, system_ram_bytes=16 * 1024**3
    )
    assert gt_stream.tool == "genetrack"
    assert gt_stream.exceeds_safe_ram is False
    assert gt_stream.system_ram_mb == pytest.approx(16 * 1024.0)
    assert "streaming" in gt_stream.mode_label.lower()

    # Simulate a huge 10 GB BAM in-memory vs streaming on 8 GB host
    import stat

    class _FakeStat:
        st_mode = stat.S_IFREG | 0o644
        st_size = 10 * 1024**3

    monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: _FakeStat())
    gt_mem_big = estimate_genetrack_resources(
        [bam], streaming=False, system_ram_bytes=8 * 1024**3
    )
    gt_stream_big = estimate_genetrack_resources(
        [bam], streaming=True, system_ram_bytes=8 * 1024**3
    )
    assert gt_mem_big.estimated_peak_mb > gt_stream_big.estimated_peak_mb
    assert gt_mem_big.exceeds_safe_ram is True
    assert len(gt_mem_big.warnings) >= 1

    # CWPair estimator: simulate 10M strand peaks
    monkeypatch.setattr(res_mod, "count_peak_records_fast", lambda p: 10_000_000)
    cw_low = estimate_cwpair_resources(
        [tmp_path / "peaks.gff"],
        method="mode",
        sort_score="none",
        low_memory=True,
        system_ram_bytes=16 * 1024**3,
    )
    cw_std = estimate_cwpair_resources(
        [tmp_path / "peaks.gff"],
        method="mode",
        sort_score="desc",
        low_memory=False,
        system_ram_bytes=4 * 1024**3,
    )
    assert cw_low.tool == "cwpair"
    assert cw_low.estimated_peaks == 10_000_000
    assert cw_low.estimated_peak_mb < cw_std.estimated_peak_mb
    assert cw_low.exceeds_safe_ram is False
    assert cw_std.exceeds_safe_ram is True
    assert any("--low-memory" in t for t in cw_std.tips)
    report = format_resource_report(cw_std)
    assert "cwpair" in report
    assert "WARNING:" in report


def test_resources_repmatch_mammalian_10m_x_8_cohort_8gb_vs_64gb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import genetrack.resources as res_mod
    from genetrack.resources import estimate_repmatch_resources, format_resource_report

    fake_reps = [tmp_path / f"S_nuc_rep{i}.gff" for i in range(1, 9)]
    # 10M nucleosome peaks per sample x 8 replicates = 80,000,000 total peaks
    monkeypatch.setattr(res_mod, "count_peak_records_fast", lambda p: 10_000_000)

    # Auto mode (low_memory=None) should activate two-pass disk-spooled mode (>= 10M peaks)
    est_8gb_auto = estimate_repmatch_resources(
        fake_reps, low_memory=None, method="closest", system_ram_bytes=8 * 1024**3
    )
    est_64gb_auto = estimate_repmatch_resources(
        fake_reps, low_memory=None, method="closest", system_ram_bytes=64 * 1024**3
    )
    est_8gb_full = estimate_repmatch_resources(
        fake_reps, low_memory=False, method="closest", system_ram_bytes=8 * 1024**3
    )

    assert est_8gb_auto.tool == "repmatch"
    assert est_8gb_auto.num_replicates == 8
    assert est_8gb_auto.estimated_peaks == 80_000_000
    assert "low-memory" in est_8gb_auto.mode_label.lower()
    assert "disk-spooled" in est_8gb_auto.mode_label.lower()
    assert "genome-wide" in est_8gb_auto.mode_label.lower()

    # Two-pass disk-spooled mode keeps 10M x 8 peak RAM ~700-900 MB + ~2.5-3.5 GB temp disk spool
    assert 650.0 <= est_8gb_auto.estimated_peak_mb <= 950.0
    assert 2_400.0 <= est_8gb_auto.estimated_temp_disk_mb <= 3_600.0
    assert est_8gb_auto.exceeds_safe_ram is False
    assert est_8gb_auto.warnings == []

    # Full Python-object mode (~40.6 GB) still triggers OOM warning and zero temp disk spool
    assert est_8gb_full.estimated_peak_mb > 35_000.0
    assert est_8gb_full.estimated_temp_disk_mb == 0.0
    assert est_8gb_full.exceeds_safe_ram is True
    assert len(est_8gb_full.warnings) >= 1

    # Tips must explain genome-wide disk spooling + --temp-dir / $TMPDIR and NEVER recommend sharding
    assert any("--temp-dir" in tip and "genome-wide" in tip.lower() for tip in est_8gb_auto.tips)
    assert any("-F" in tip for tip in est_8gb_auto.tips)
    for est_obj in (est_8gb_auto, est_64gb_auto, est_8gb_full):
        all_msg = " ".join(est_obj.warnings + est_obj.tips).lower()
        assert "shard" not in all_msg

    # On a 64 GB host, spooled mode also fits with zero warnings
    assert est_64gb_auto.exceeds_safe_ram is False
    assert est_64gb_auto.warnings == []

    # 15M x 10 = 150M cohort in spooled mode: ~1.1-1.4 GB RAM + ~4.5-6.0 GB temp disk spool
    fake_reps_10 = [tmp_path / f"S_nuc_rep{i}.gff" for i in range(1, 11)]
    monkeypatch.setattr(res_mod, "count_peak_records_fast", lambda p: 15_000_000)
    est_15m_10_8gb = estimate_repmatch_resources(
        fake_reps_10, low_memory=True, method="closest", system_ram_bytes=8 * 1024**3
    )
    assert "disk-spooled" in est_15m_10_8gb.mode_label.lower()
    assert 1_000.0 <= est_15m_10_8gb.estimated_peak_mb <= 1_450.0
    assert 4_500.0 <= est_15m_10_8gb.estimated_temp_disk_mb <= 6_200.0
    assert est_15m_10_8gb.exceeds_safe_ram is False
    assert est_15m_10_8gb.warnings == []
    assert "shard" not in " ".join(est_15m_10_8gb.warnings + est_15m_10_8gb.tips).lower()

    # Report displays temp disk spool line when > 0 and omits it when == 0
    report_spooled = format_resource_report(est_8gb_auto)
    assert "repmatch" in report_spooled
    assert "80,000,000" in report_spooled
    assert "Estimated temp disk spool:" in report_spooled
    assert "Tip:" in report_spooled
    assert "shard" not in report_spooled.lower()

    report_full = format_resource_report(est_8gb_full)
    assert "Estimated temp disk spool:" not in report_full
    assert "WARNING:" in report_full
    assert "shard" not in report_full.lower()


# ---------------------------------------------------------------------------
# 8. Large-scale 6-replicate x 100k-peak (600,000 peaks) low_memory test
# ---------------------------------------------------------------------------


def test_repmatch_low_memory_6rep_x_100k_speed_and_correctness(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    n_peaks = 100_000
    n_reps = 6
    rep_files: list[Path] = []
    offsets = (0, 2, -2, 4, -3, 1)

    for ri in range(n_reps):
        p = tmp_path / f"S_rep{ri + 1}.gff"
        off = offsets[ri]
        scale_val = 10.0 * (ri + 1)
        # Split across 2 chromosomes (50k each) for realistic multi-chrom execution
        lines: list[str] = []
        half = n_peaks // 2
        for i in range(1, half + 1):
            mid = i * 150 + off
            val = scale_val + (i % 17)
            lines.append(f"chr1\tcwpair\t.\t{mid}\t{mid + 1}\t{val:.1f}\t.\t.\tcw_distance=35\n")
        for i in range(1, half + 1):
            mid = i * 150 + off
            val = scale_val + (i % 19)
            lines.append(f"chr2\tcwpair\t.\t{mid}\t{mid + 1}\t{val:.1f}\t.\t.\tcw_distance=35\n")
        p.write_text("".join(lines), encoding="utf-8")
        rep_files.append(p)

    out_dir = tmp_path / "out_600k"
    with caplog.at_level(logging.INFO, logger="genetrack.repmatch"):
        t0 = time.perf_counter()
        results = process_repmatch_files(
            rep_files,
            output_dir=out_dir,
            method="closest",
            distance=20,
            distance_step=0,
            num_required=2,
            generate_plots=False,
            low_memory=True,
        )
        elapsed = time.perf_counter() - t0

    assert len(results) == 1
    res = results[0]
    assert res.groups == []
    assert res.orphans == []
    assert res.replicate_count_hist[1] == 0
    assert res.replicate_count_hist[6] == n_peaks
    assert sum(v for k, v in res.replicate_count_hist.items() if k >= 2) == n_peaks
    assert res.global_median_distance == pytest.approx(7.0)
    assert elapsed < 30.0

    # Pre-flight INFO resource report should have been logged (>= 500k peaks)
    assert any("Resource Estimate [repmatch]" in rec.message for rec in caplog.records)

    # Verify streamed files exist and have exact expected line counts
    key_text = (out_dir / "key.txt").read_text(encoding="utf-8")
    assert f"# total_groups\t{n_peaks}\n" in key_text
    assert "# total_orphans\t0\n" in key_text
    with (out_dir / "summary.gff").open("r", encoding="utf-8") as fh:
        assert sum(1 for _ in fh) == n_peaks
    with (out_dir / "detail.txt").open("r", encoding="utf-8") as fh:
        assert sum(1 for _ in fh) == n_peaks + 1
    with (out_dir / "orphan.txt").open("r", encoding="utf-8") as fh:
        assert sum(1 for _ in fh) == 1


# ---------------------------------------------------------------------------
# 9. Two-pass chromosome disk spooling: exact genome-wide normalization,
#    byte-for-byte parity, cleanup, LRU FD cap, and window-edge semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["gff", "txt"])
def test_spooled_skewed_multichrom_parity_and_interchrom_ratios(
    tmp_path: Path, fmt: str
) -> None:
    """Prove 100% byte-for-byte parity and exact genome-wide normalization across
    standard, unspooled low-memory, and disk-spooled low-memory modes on a skewed
    multi-chromosome cohort (chr1 1x, chr19 5x, chrX 0.5x in male rep, chrM 50x).
    """
    r1 = tmp_path / "female_rep1_1x.gff"
    r2 = tmp_path / "female_rep2_2x.gff"
    r3 = tmp_path / "male_rep3_4x.gff.gz"

    rows1: list[tuple[str, int, int, float, str]] = []
    rows2: list[tuple[str, int, int, float, str]] = []
    rows3: list[tuple[str, int, int, float, str]] = []

    # chr1: 24 baseline loci (1x depth = 100), alternating '+' and '-',
    # including progressive distance_step=10 offsets and a closest-vs-largest locus.
    for i in range(24):
        pos = 1_000 + i * 500
        strand = "+" if i % 2 == 0 else "-"
        rows1.append(("chr1", pos - 10, pos + 10, 100.0, strand))
        rows2.append(("chr1", pos - 10 + 4, pos + 10 + 4, 200.0, strand))
        rows3.append(("chr1", pos - 10 + 18, pos + 10 + 18, 400.0, strand))

    # Add a closest-vs-largest competing pair on chr1 '+' (rep2 has closer weak & farther strong)
    rows1.append(("chr1", 20_000 - 10, 20_000 + 10, 100.0, "+"))
    rows2.append(("chr1", 20_004 - 10, 20_004 + 10, 40.0, "+"))
    rows2.append(("chr1", 20_022 - 10, 20_022 + 10, 900.0, "+"))

    # Partial matches (2-of-3) + orphans on chr1
    rows1.append(("chr1", 25_000 - 10, 25_000 + 10, 100.0, "-"))
    rows3.append(("chr1", 25_006 - 10, 25_006 + 10, 400.0, "-"))
    rows2.append(("chr1", 30_000 - 10, 30_000 + 10, 200.0, "+"))
    rows3.append(("chr1", 30_012 - 10, 30_012 + 10, 400.0, "+"))
    rows1.append(("chr1", 40_000 - 10, 40_000 + 10, 100.0, "+"))  # orphan

    # chr19: 5x depth across all 3 replicates (500 / 1000 / 2000)
    for i in range(4):
        pos = 2_000 + i * 400
        strand = "+" if i % 2 == 0 else "-"
        rows1.append(("chr19", pos - 10, pos + 10, 500.0, strand))
        rows2.append(("chr19", pos - 10 + 3, pos + 10 + 3, 1_000.0, strand))
        rows3.append(("chr19", pos - 10 + 6, pos + 10 + 6, 2_000.0, strand))

    # chrX: 1x in female reps 1 & 2 (100 / 200), 0.5x in male rep 3 (200 instead of 400)
    for i in range(4):
        pos = 3_000 + i * 400
        strand = "+" if i % 2 == 0 else "-"
        rows1.append(("chrX", pos - 10, pos + 10, 100.0, strand))
        rows2.append(("chrX", pos - 10 + 2, pos + 10 + 2, 200.0, strand))
        rows3.append(("chrX", pos - 10 + 5, pos + 10 + 5, 200.0, strand))
    rows3.append(("chrX", 9_000 - 10, 9_000 + 10, 150.0, "-"))  # orphan on chrX

    # chrM: 50x depth across all 3 replicates (5000 / 10000 / 20000)
    for i in range(4):
        pos = 4_000 + i * 400
        strand = "+" if i % 2 == 0 else "-"
        rows1.append(("chrM", pos - 10, pos + 10, 5_000.0, strand))
        rows2.append(("chrM", pos - 10 + 1, pos + 10 + 1, 10_000.0, strand))
        rows3.append(("chrM", pos - 10 + 3, pos + 10 + 3, 20_000.0, strand))

    # Deliberately write chromosomes out of natural order to verify deterministic sorting
    _write_genetrack_gff(r1, list(reversed(rows1)))
    _write_genetrack_gff(r2, rows2)
    _write_genetrack_gff(r3, list(reversed(rows3)), gz=True)

    out_std = tmp_path / f"std_{fmt}"
    out_unspooled = tmp_path / f"unspooled_{fmt}"
    out_spooled = tmp_path / f"spooled_{fmt}"
    spool_dir = tmp_path / f"spool_{fmt}"

    common_kwargs = dict(
        method="all",
        distance=25,
        distance_step=10,
        num_required=2,
        fmt=fmt,
        strand_aware=True,
        generate_plots=False,
    )

    res_std = process_repmatch_files(
        [r1, r2, r3], output_dir=out_std, low_memory=False, **common_kwargs
    )
    res_unspooled = process_repmatch_files(
        [r1, r2, r3],
        output_dir=out_unspooled,
        low_memory=True,
        spool_threshold=10_000_000,
        **common_kwargs,
    )
    res_spooled = process_repmatch_files(
        [r1, r2, r3],
        output_dir=out_spooled,
        low_memory=True,
        spool_threshold=1,
        temp_dir=spool_dir,
        **common_kwargs,
    )

    # 1. Exact metadata parity across all 3 modes
    _assert_result_metadata_parity(res_std, res_unspooled)
    _assert_result_metadata_parity(res_std, res_spooled)

    # 2. 100% byte-for-byte identical outputs across all 3 modes for both closest & largest
    _assert_repmatch_dirs_byte_identical(
        out_std, out_unspooled, fmt=fmt, methods=("closest", "largest")
    )
    _assert_repmatch_dirs_byte_identical(
        out_std, out_spooled, fmt=fmt, methods=("closest", "largest")
    )

    # 3. Temp spool directory must be completely clean (zero leftover dirs or files)
    assert spool_dir.is_dir()
    assert list(spool_dir.iterdir()) == []

    # 4. Quantitative proof that genome-wide normalization preserves true inter-chromosomal
    #    occupancy ratios: chr19/chr1 == 5x, chrM/chr1 == 50x, and male rep3 chrX/chr1 == 0.5x
    detail_lines = (out_spooled / "closest" / "detail.txt").read_text(encoding="utf-8").splitlines()
    header = detail_lines[0].split("\t")
    col_idx = {name: idx for idx, name in enumerate(header)}

    norm_by_chrom: dict[str, list[float]] = {"chr1": [], "chr19": [], "chrX": [], "chrM": []}
    rep3_norm_by_chrom: dict[str, list[float]] = {"chr1": [], "chr19": [], "chrX": [], "chrM": []}
    for line in detail_lines[1:]:
        cols = line.split("\t")
        ch = cols[col_idx["chrom"]]
        if ch in norm_by_chrom:
            norm_by_chrom[ch].append(float(cols[col_idx["normalized_value"]]))
            r3_nv = cols[col_idx["rep3_norm_value"]]
            if r3_nv != ".":
                rep3_norm_by_chrom[ch].append(float(r3_nv))

    import statistics

    chr1_med = statistics.median(norm_by_chrom["chr1"])
    chr19_med = statistics.median(norm_by_chrom["chr19"])
    chrM_med = statistics.median(norm_by_chrom["chrM"])
    rep3_chr1_med = statistics.median(rep3_norm_by_chrom["chr1"])
    rep3_chrX_med = statistics.median(rep3_norm_by_chrom["chrX"])

    assert chr19_med / chr1_med == pytest.approx(5.0)
    assert chrM_med / chr1_med == pytest.approx(50.0)
    assert rep3_chrX_med / rep3_chr1_med == pytest.approx(0.5)

    # Contrast: independent per-chromosome normalization on chrX alone falsely equalizes
    # male rep3 chrX to 1.0x (200.0 instead of 100.0), destroying the true 0.5x haploid ratio!
    chrx_only_reps = {
        1: [p for p in parse_replicate_file(r1, 1) if p.chrom == "chrX"],
        2: [p for p in parse_replicate_file(r2, 2) if p.chrom == "chrX"],
        3: [p for p in parse_replicate_file(r3, 3) if p.chrom == "chrX"],
    }
    biased_chrx = match_replicates(
        chrx_only_reps, method="closest", distance=25, distance_step=10, strand_aware=True
    )
    biased_rep3_chrx = statistics.median(g.normalized_values[3] for g in biased_chrx.groups)
    assert biased_rep3_chrx / rep3_chr1_med == pytest.approx(1.0)


def test_repmatch_window_edge_and_single_linkage_expansion(tmp_path: Path) -> None:
    """Verify exact inclusive distance boundary and multi-replicate [min_mid - d, max_mid + d] expansion."""
    # Case 1: exact boundary |mid2 - mid1| == distance matches; distance + 1 stays orphan.
    # Case 2: single-linkage expansion:
    #   rep1 at 1000 (seed), rep2 at 1020 (|1020 - 1000| == 20 -> joins; span [1000, 1020]),
    #   rep3 at 1040 (|1040 - 1020| == 20 -> within [min_mid - 20, max_mid + 20] = [980, 1040] -> joins!),
    #   rep4 at 1061 (|1061 - 1040| == 21 > 20 -> outside [980, 1060] -> orphan!).
    # Case 3: reverse-order single-linkage expansion (rep2 is at 2040, rep3 is at 2020):
    #   rep1 seeds at 2000; on first pass rep2 (2040) misses, rep3 (2020) matches and expands
    #   max_mid to 2020; next iteration re-checks remaining rep2 (2040) which now matches!
    r1 = tmp_path / "edge_r1.gff"
    r2 = tmp_path / "edge_r2.gff"
    r3 = tmp_path / "edge_r3.gff"
    r4 = tmp_path / "edge_r4.gff"

    _write_cwpair_gff(
        r1,
        [
            ("chr1", 100, 100.0, 35),
            ("chr1", 500, 100.0, 35),
            ("chr1", 1000, 200.0, 35),
            ("chr1", 2000, 200.0, 35),
        ],
    )
    _write_cwpair_gff(
        r2,
        [
            ("chr1", 120, 100.0, 35),   # exact distance == 20 -> match with 100
            ("chr1", 521, 100.0, 35),   # distance + 1 == 21 -> orphan
            ("chr1", 1020, 150.0, 35),  # expands span to [1000, 1020]
            ("chr1", 2040, 150.0, 35),  # picked up on 2nd inner iteration after rep3 expands span
        ],
    )
    _write_cwpair_gff(
        r3,
        [
            ("chr1", 1040, 140.0, 35),  # joins via expanded [980, 1040]
            ("chr1", 2020, 140.0, 35),  # expands span to [2000, 2020]
        ],
    )
    _write_cwpair_gff(
        r4,
        [
            ("chr1", 1061, 130.0, 35),  # 21 bp past 1040 -> stays orphan
        ],
    )

    out_std = tmp_path / "edge_std"
    out_low = tmp_path / "edge_low"
    out_spool = tmp_path / "edge_spool"
    spool_tmp = tmp_path / "edge_tmp"

    std_res = process_repmatch_files(
        [r1, r2, r3, r4],
        output_dir=out_std,
        method="closest",
        distance=20,
        distance_step=0,
        num_required=2,
        generate_plots=False,
        low_memory=False,
    )
    low_res = process_repmatch_files(
        [r1, r2, r3, r4],
        output_dir=out_low,
        method="closest",
        distance=20,
        distance_step=0,
        num_required=2,
        generate_plots=False,
        low_memory=True,
        spool_threshold=10_000_000,
    )
    spool_res = process_repmatch_files(
        [r1, r2, r3, r4],
        output_dir=out_spool,
        method="closest",
        distance=20,
        distance_step=0,
        num_required=2,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_tmp,
    )

    g_list = std_res[0].groups
    assert len(g_list) == 3
    by_mid = {g.midpoint: g for g in g_list}
    # Boundary match: 100 & 120 -> midpoint 110, peakpeak_distance 20
    assert set(by_mid[110].peaks.keys()) == {1, 2}
    assert by_mid[110].peakpeak_distance == 20
    # Forward single-linkage chain: 1000, 1020, 1040 -> midpoint 1020, pp_dist 40
    assert set(by_mid[1020].peaks.keys()) == {1, 2, 3}
    assert by_mid[1020].peakpeak_distance == 40
    # Reverse-order single-linkage chain: 2000, 2020, 2040 -> midpoint 2020, pp_dist 40
    assert set(by_mid[2020].peaks.keys()) == {1, 2, 3}
    assert by_mid[2020].peakpeak_distance == 40
    # Orphans: 500 (rep1), 521 (rep2), 1061 (rep4)
    assert {(p.replicate_id, p.midpoint) for p in std_res[0].orphans} == {
        (1, 500),
        (2, 521),
        (4, 1061),
    }

    _assert_result_metadata_parity(std_res, low_res)
    _assert_result_metadata_parity(std_res, spool_res)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_spool, fmt="gff")
    assert list(spool_tmp.iterdir()) == []


def test_spooled_many_contigs_lru_handles_plots_and_python_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify disk spooling with >64 contigs (LRU FD cap), plots, mixed formats, and Python fallback."""
    import genetrack.repmatch as repmatch_mod

    # 90 contigs (> _SPOOL_MAX_OPEN_FILES == 64) to exercise LRU eviction and reopening.
    f1 = tmp_path / "contigs_rep1.bed"
    f2 = tmp_path / "contigs_rep2.txt"
    bed_lines = ["track name=contigs\n"]
    txt_lines = ["chrom\tstart\tend\tvalue\tcw_distance\n"]
    for i in range(90):
        contig = f"contig_{i:03d}"
        mid = 200 + i
        bed_lines.append(f"{contig}\t{mid - 1}\t{mid}\tcw_distance=30\t{50.0 + i:.1f}\t+\n")
        txt_lines.append(f"{contig}\t{mid + 3}\t{mid + 4}\t{100.0 + 2 * i:.1f}\t32\n")
    # Add an extra out-of-range peak filtered by up_limit=100
    bed_lines.append("contig_000\t999\t1000\tcw_distance=250\t999.0\t+\n")
    txt_lines.append("contig_000\t1000\t1001\t999.0\t250\n")

    f1.write_text("".join(bed_lines), encoding="utf-8")
    f2.write_text("".join(txt_lines), encoding="utf-8")

    out_std = tmp_path / "lru_std"
    out_spool_nb = tmp_path / "lru_spool_nb"
    out_spool_py = tmp_path / "lru_spool_py"
    spool_dir = tmp_path / "lru_spool_tmp"

    std_res = process_repmatch_files(
        [f1, f2],
        output_dir=out_std,
        distance=15,
        low_limit=0,
        up_limit=100,
        plot_format="png",
        generate_plots=True,
        low_memory=False,
    )
    nb_res = process_repmatch_files(
        [f1, f2],
        output_dir=out_spool_nb,
        distance=15,
        low_limit=0,
        up_limit=100,
        plot_format="png",
        generate_plots=True,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_dir,
    )
    assert list(spool_dir.iterdir()) == []
    assert (out_spool_nb / "histogram.png").stat().st_size > 0
    assert (out_spool_nb / "combined.png").stat().st_size > 0

    monkeypatch.setattr(repmatch_mod, "_HAS_NUMBA", False)
    py_res = process_repmatch_files(
        [f1, f2],
        output_dir=out_spool_py,
        distance=15,
        low_limit=0,
        up_limit=100,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_dir,
    )
    assert list(spool_dir.iterdir()) == []

    _assert_result_metadata_parity(std_res, nb_res)
    _assert_result_metadata_parity(std_res, py_res)
    _assert_repmatch_dirs_byte_identical(out_std, out_spool_nb, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_spool_py, fmt="gff")


# ---------------------------------------------------------------------------
# 10. Regression tests for Bug Fixes 1, 2, 4, 5 and statistical/algorithmic
#     upgrades (DESeq2/shared normalization, order-independence, max_span,
#     missing_as_zero, empirical spatial FDR, and 3-mode parity)
# ---------------------------------------------------------------------------


def _parse_key_scales(key_path: Path) -> dict[int, float]:
    scales: dict[int, float] = {}
    for line in key_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("replicate_id"):
            continue
        cols = line.split("\t")
        scales[int(cols[0])] = float(cols[5])
    return scales


def test_global_median_distance_uses_peakpeak_distance_not_cw_distance(tmp_path: Path) -> None:
    """Verify global_median_distance reports median inter-replicate peakpeak_distance
    (not C-W distance) consistently across standard, compact, and spooled modes."""
    r1 = tmp_path / "r1.gff"
    r2 = tmp_path / "r2.gff"
    # cw_distance is huge (80), while inter-replicate peakpeak_distances are 2, 6, 12 -> median 6.0
    _write_cwpair_gff(
        r1,
        [
            ("chr1", 100, 50.0, 80),
            ("chr1", 500, 60.0, 80),
            ("chr1", 900, 70.0, 80),
        ],
    )
    _write_cwpair_gff(
        r2,
        [
            ("chr1", 102, 55.0, 80),
            ("chr1", 506, 65.0, 80),
            ("chr1", 912, 75.0, 80),
        ],
    )

    out_std = tmp_path / "std"
    out_low = tmp_path / "low"
    out_spool_noplot = tmp_path / "spool_noplot"
    out_spool_plot = tmp_path / "spool_plot"
    spool_tmp = tmp_path / "spool_tmp"

    res_std = process_repmatch_files(
        [r1, r2], output_dir=out_std, distance=25, generate_plots=False, low_memory=False
    )
    res_low = process_repmatch_files(
        [r1, r2],
        output_dir=out_low,
        distance=25,
        generate_plots=False,
        low_memory=True,
        spool_threshold=10_000_000,
    )
    res_sp_np = process_repmatch_files(
        [r1, r2],
        output_dir=out_spool_noplot,
        distance=25,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_tmp,
    )
    assert list(spool_tmp.iterdir()) == []
    res_sp_p = process_repmatch_files(
        [r1, r2],
        output_dir=out_spool_plot,
        distance=25,
        generate_plots=True,
        plot_format="png",
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_tmp,
    )
    assert list(spool_tmp.iterdir()) == []

    for res_list in (res_std, res_low, res_sp_np, res_sp_p):
        assert res_list[0].global_median_distance == pytest.approx(6.0)
        assert res_list[0].global_median_distance != pytest.approx(80.0)

    _assert_result_metadata_parity(res_std, res_low)
    _assert_result_metadata_parity(res_std, res_sp_np)
    _assert_result_metadata_parity(res_std, res_sp_p)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_spool_noplot, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_spool_plot, fmt="gff")


def test_index_attr_zero_length_bed_and_strict_gff3_for_repmatch(
    tmp_path: Path,
) -> None:
    """Verify GFF col-9 index= summit parsing, 0-length BED handling, and strict_gff3=True
    for repmatch across all 3 execution modes without any external converter."""
    # Asymmetric GeneTrack GFF: [90, 120] has (start+end)//2 == 105, but explicit index=98!
    gt_gff1 = tmp_path / "gt1.gff"
    gt_gff2 = tmp_path / "gt2.gff"
    gt_gff1.write_text(
        "chr1\tgenetrack\t.\t90\t120\t100.0\t+\t.\tstddev=2.5;index=98;height=12.0\n"
        "chr1\tgenetrack\t.\t500\t520\t80.0\t-\t.\tstddev=1.5\n",
        encoding="utf-8",
    )
    gt_gff2.write_text(
        "chr1\tgenetrack\t.\t92\t122\t100.0\t+\t.\tindex=100;stddev=2.0\n"
        "chr1\tgenetrack\t.\t502\t522\t80.0\t-\t.\tstddev=1.5\n",
        encoding="utf-8",
    )

    p1 = parse_replicate_file(gt_gff1, replicate_id=1)
    assert [p.midpoint for p in p1] == [98, 510]
    p2 = parse_replicate_file(gt_gff2, replicate_id=2)
    assert [p.midpoint for p in p2] == [100, 512]

    # 0-length BED: start0=100, end0=100 -> midpoint = start0 + 1 == 101
    bed1 = tmp_path / "z1.bed"
    bed2 = tmp_path / "z2.bed"
    bed1.write_text("chr1\t100\t100\tcw_distance=10\t50.0\t+\n", encoding="utf-8")
    bed2.write_text("chr1\t100\t100\tcw_distance=10\t50.0\t+\n", encoding="utf-8")
    bp1 = parse_replicate_file(bed1, replicate_id=1)
    assert len(bp1) == 1 and bp1[0].midpoint == 101

    bed_std = process_repmatch_files(
        [bed1, bed2], output_dir=tmp_path / "bed_std", distance=5, generate_plots=False
    )
    bed_low = process_repmatch_files(
        [bed1, bed2],
        output_dir=tmp_path / "bed_low",
        distance=5,
        generate_plots=False,
        low_memory=True,
        spool_threshold=10_000_000,
    )
    bed_sp = process_repmatch_files(
        [bed1, bed2],
        output_dir=tmp_path / "bed_sp",
        distance=5,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
    )
    assert bed_std[0].groups[0].midpoint == 101
    _assert_repmatch_dirs_byte_identical(tmp_path / "bed_std", tmp_path / "bed_low", fmt="gff")
    _assert_repmatch_dirs_byte_identical(tmp_path / "bed_std", tmp_path / "bed_sp", fmt="gff")

    # Test repmatch strict_gff3=True across all 3 modes (also verifying index= in compact/spooled)
    out_std = tmp_path / "strict_std"
    out_low = tmp_path / "strict_low"
    out_sp = tmp_path / "strict_sp"
    res_std = process_repmatch_files(
        [gt_gff1, gt_gff2],
        output_dir=out_std,
        distance=10,
        strict_gff3=True,
        generate_plots=False,
        low_memory=False,
    )
    res_low = process_repmatch_files(
        [gt_gff1, gt_gff2],
        output_dir=out_low,
        distance=10,
        strict_gff3=True,
        generate_plots=False,
        low_memory=True,
        spool_threshold=10_000_000,
    )
    res_sp = process_repmatch_files(
        [gt_gff1, gt_gff2],
        output_dir=out_sp,
        distance=10,
        strict_gff3=True,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
    )
    # First matched group uses index=98 and index=100 -> midpoint 99 (NOT (105+107)//2=106!)
    assert [g.midpoint for g in res_std[0].groups] == [99, 511]
    summary_lines = (out_std / "summary.gff").read_text(encoding="utf-8").splitlines()
    assert summary_lines[0] == "##gff-version 3"
    cols0 = summary_lines[1].split("\t")
    assert cols0[3] == "99" and cols0[4] == "99"
    cols1 = summary_lines[2].split("\t")
    assert cols1[3] == "511" and cols1[4] == "511"

    _assert_result_metadata_parity(res_std, res_low)
    _assert_result_metadata_parity(res_std, res_sp)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_sp, fmt="gff")


def test_mnar_shallow_replicate_normalization_legacy_vs_deseq_vs_shared(tmp_path: Path) -> None:
    """MNAR 3-replicate (-r 2) shallow-replicate test:
    Rep 1 & Rep 3 detect 100 sites (80 weak ~20, 20 strong = 90 -> median 20).
    Rep 2 is 0.5x depth and only detects the 20 strongest sites (count 45 vs 90).
    Legacy median scales Rep 2 DOWN (< 0.6), whereas 'deseq' and 'shared' recover
    the exact 2.0x scale factor for Rep 2 across all 3 execution modes.
    """
    f1 = tmp_path / "rep1.gff"
    f2 = tmp_path / "rep2.gff"
    f3 = tmp_path / "rep3.gff"

    rows1: list[tuple[str, int, float, int]] = []
    rows2: list[tuple[str, int, float, int]] = []
    rows3: list[tuple[str, int, float, int]] = []

    # 80 weak sites present only in Rep 1 & Rep 3 (raw count ~20)
    for i in range(80):
        pos = 1_000 + i * 200
        val = 18.0 + (i % 5)  # median = 20.0
        rows1.append(("chr1", pos, val, 30))
        rows3.append(("chr1", pos + 1, val, 30))

    # 20 strong sites detected in all 3 reps (90 in Rep 1 & 3, 45 in 0.5x Rep 2)
    for i in range(20):
        pos = 50_000 + i * 200
        rows1.append(("chr1", pos, 90.0, 30))
        rows2.append(("chr1", pos + 1, 45.0, 30))
        rows3.append(("chr1", pos + 2, 90.0, 30))

    _write_cwpair_gff(f1, rows1)
    _write_cwpair_gff(f2, rows2)
    _write_cwpair_gff(f3, rows3)

    # 1. Legacy scales Rep 2 DOWN (< 0.6) due to MNAR ascertainment bias!
    out_leg = tmp_path / "out_legacy"
    process_repmatch_files(
        [f1, f2, f3],
        output_dir=out_leg,
        distance=10,
        num_required=2,
        normalization="legacy",
        generate_plots=False,
    )
    leg_scales = _parse_key_scales(out_leg / "key.txt")
    assert leg_scales[2] < 0.6

    # 2. 'deseq' and 'shared' both recover exact 2.0x scale for Rep 2 (and 1.0x for Reps 1 & 3)
    for norm_mode in ("deseq", "shared"):
        out_std = tmp_path / f"out_{norm_mode}_std"
        out_low = tmp_path / f"out_{norm_mode}_low"
        out_sp = tmp_path / f"out_{norm_mode}_sp"

        res_std = process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_std,
            distance=10,
            num_required=2,
            normalization=norm_mode,
            generate_plots=False,
            low_memory=False,
        )
        res_low = process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_low,
            distance=10,
            num_required=2,
            normalization=norm_mode,
            generate_plots=False,
            low_memory=True,
            spool_threshold=10_000_000,
        )
        res_sp = process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_sp,
            distance=10,
            num_required=2,
            normalization=norm_mode,
            generate_plots=False,
            low_memory=True,
            spool_threshold=0,
        )
        scales = _parse_key_scales(out_std / "key.txt")
        assert scales[1] == pytest.approx(1.0, rel=1e-5)
        assert scales[2] == pytest.approx(2.0, rel=1e-5)
        assert scales[3] == pytest.approx(1.0, rel=1e-5)

        _assert_result_metadata_parity(res_std, res_low)
        _assert_result_metadata_parity(res_std, res_sp)
        _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
        _assert_repmatch_dirs_byte_identical(out_std, out_sp, fmt="gff")


def test_deseq_and_shared_pairwise_laplacian_fallback_and_disconnected_fallback(
    tmp_path: Path,
) -> None:
    """When |G_R| < 20 (here |G_3| == 0) with R == 3, both 'deseq' and 'shared'
    solve the weighted pairwise log-ratio Laplacian accurately across all 3 modes;
    if the pairwise graph is disconnected, they safely fall back to legacy."""
    f1 = tmp_path / "p1.gff"
    f2 = tmp_path / "p2.gff"
    f3 = tmp_path / "p3.gff"

    # Rep 1 depth = 1x, Rep 2 depth = 0.5x, Rep 3 depth = 2x.
    # Only pairwise overlaps (1,2) and (2,3) -> 0 complete 3-way groups, connected graph 1-2-3!
    rows1 = [("chr1", 1_000 + i * 200, 100.0 + i, 20) for i in range(10)]
    rows2 = [("chr1", 1_000 + i * 200 + 2, 0.5 * (100.0 + i), 20) for i in range(10)] + [
        ("chr1", 5_000 + i * 200, 0.5 * (80.0 + i), 20) for i in range(10)
    ]
    rows3 = [("chr1", 5_000 + i * 200 + 2, 2.0 * (80.0 + i), 20) for i in range(10)]

    _write_cwpair_gff(f1, rows1)
    _write_cwpair_gff(f2, rows2)
    _write_cwpair_gff(f3, rows3)

    for norm_mode in ("deseq", "shared"):
        out_std = tmp_path / f"pw_{norm_mode}_std"
        out_low = tmp_path / f"pw_{norm_mode}_low"
        out_sp = tmp_path / f"pw_{norm_mode}_sp"

        res_std = process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_std,
            distance=10,
            num_required=2,
            normalization=norm_mode,
            generate_plots=False,
            low_memory=False,
        )
        res_low = process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_low,
            distance=10,
            num_required=2,
            normalization=norm_mode,
            generate_plots=False,
            low_memory=True,
            spool_threshold=10_000_000,
        )
        res_sp = process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_sp,
            distance=10,
            num_required=2,
            normalization=norm_mode,
            generate_plots=False,
            low_memory=True,
            spool_threshold=0,
        )
        scales = _parse_key_scales(out_std / "key.txt")
        assert scales[1] == pytest.approx(1.0, rel=1e-4)
        assert scales[2] == pytest.approx(2.0, rel=1e-4)
        assert scales[3] == pytest.approx(0.5, rel=1e-4)

        _assert_result_metadata_parity(res_std, res_low)
        _assert_result_metadata_parity(res_std, res_sp)
        _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
        _assert_repmatch_dirs_byte_identical(out_std, out_sp, fmt="gff")

    # Disconnected pairwise graph: Rep 3 has zero matched peaks -> safe legacy fallback
    reps_disc = {
        1: [ReplicatePeak("chr1", 100, 100.0, 20, 1)],
        2: [ReplicatePeak("chr1", 102, 50.0, 20, 2)],
        3: [ReplicatePeak("chr1", 9_000, 400.0, 20, 3)],
    }
    res_disc = match_replicates(reps_disc, distance=10, num_required=2, normalization="deseq")
    res_leg = match_replicates(reps_disc, distance=10, num_required=2, normalization="legacy")
    assert res_disc.global_median == pytest.approx(res_leg.global_median)
    assert res_disc.groups[0].normalized_value == pytest.approx(res_leg.groups[0].normalized_value)


def test_order_independent_invariance_across_all_6_permutations() -> None:
    """Verify order_independent=True yields 100% identical matched groups and orphan
    multisets across all 6 permutations of 3 replicates (for both closest and largest)."""
    import itertools

    raw_reps = [
        # Rep A
        [
            ("chr1", 100, 120.0, 30),
            ("chr1", 130, 60.0, 31),
            ("chr1", 500, 95.0, 25),
            ("chr1", 900, 40.0, 28),
        ],
        # Rep B
        [
            ("chr1", 112, 85.0, 29),
            ("chr1", 142, 150.0, 33),
            ("chr1", 510, 110.0, 26),
            ("chr1", 1200, 55.0, 22),
        ],
        # Rep C
        [
            ("chr1", 118, 75.0, 32),
            ("chr1", 136, 90.0, 34),
            ("chr1", 505, 80.0, 27),
            ("chr1", 908, 45.0, 24),
        ],
    ]

    for method in ("closest", "largest"):
        baseline_groups: list[tuple[str, int, tuple[tuple[int, float, int], ...]]] | None = None
        baseline_orphans: list[tuple[str, int, float, int]] | None = None

        for perm in itertools.permutations([0, 1, 2]):
            rep_dict = {
                rep_id: [
                    ReplicatePeak(chrom, mid, val, dist, rep_id)
                    for chrom, mid, val, dist in raw_reps[src_idx]
                ]
                for rep_id, src_idx in enumerate(perm, start=1)
            }
            res = match_replicates(
                rep_dict,
                method=method,
                distance=20,
                distance_step=10,
                num_required=2,
                order_independent=True,
                max_span=25,
            )
            sig_groups = [
                (
                    g.chrom,
                    g.midpoint,
                    tuple(sorted((p.midpoint, p.value, p.distance) for p in g.peaks.values())),
                )
                for g in res.groups
            ]
            sig_orphans = sorted((o.chrom, o.midpoint, o.value, o.distance) for o in res.orphans)

            if baseline_groups is None:
                baseline_groups = sig_groups
                baseline_orphans = sig_orphans
            else:
                assert sig_groups == baseline_groups
                assert sig_orphans == baseline_orphans


def test_max_span_stops_single_linkage_chaining() -> None:
    """Verify max_span prevents (R-1)*d single-linkage chaining for both sequential
    and order-independent matching."""
    # Chain: 1000 (rep1), 1020 (rep2), 1040 (rep3) with distance=20.
    # Unbounded single-linkage chains all 3 with span 40; max_span=25 must cap span <= 25.
    reps = {
        1: [ReplicatePeak("chr1", 1000, 100.0, 30, 1)],
        2: [ReplicatePeak("chr1", 1020, 90.0, 30, 2)],
        3: [ReplicatePeak("chr1", 1040, 80.0, 30, 3)],
    }

    unbounded = match_replicates(reps, distance=20, num_required=2, max_span=None)
    assert len(unbounded.groups) == 1
    assert unbounded.groups[0].num_replicates == 3
    assert unbounded.groups[0].peakpeak_distance == 40

    for order_indep in (False, True):
        bounded = match_replicates(
            reps,
            distance=20,
            num_required=2,
            max_span=25,
            order_independent=order_indep,
        )
        assert len(bounded.groups) == 1
        assert bounded.groups[0].num_replicates == 2
        assert bounded.groups[0].peakpeak_distance <= 25
        assert len(bounded.orphans) == 1


def test_missing_as_zero_penalizes_sporadic_2_of_5_peaks(tmp_path: Path) -> None:
    """Verify missing_as_zero=True penalizes sporadic 2-of-5 peaks vs reproducible
    5-of-5 peaks identically across standard, compact, and spooled modes."""
    files = [tmp_path / f"mrep{r}.gff" for r in range(1, 6)]
    for r in range(1, 6):
        rows: list[tuple[str, int, float, int]] = [
            # Reproducible 5-of-5 site at 1000 (all raw values = 100.0)
            ("chr1", 1000, 100.0, 30),
        ]
        # Sporadic 2-of-5 site at 2000 (present only in reps 1 and 2, raw values = 100.0)
        if r in (1, 2):
            rows.append(("chr1", 2000, 100.0, 30))
        # Moderate 3-of-5 site at 3000 (present in reps 1, 2, 3 with values 80, 100, 120)
        if r in (1, 2, 3):
            rows.append(("chr1", 3000, {1: 80.0, 2: 100.0, 3: 120.0}[r], 30))
        _write_cwpair_gff(files[r - 1], rows)

    res_default = process_repmatch_files(
        files,
        output_dir=tmp_path / "mz_false",
        distance=10,
        num_required=2,
        missing_as_zero=False,
        generate_plots=False,
        legacy=True,
    )
    by_mid_default = {g.midpoint: g.normalized_value for g in res_default[0].groups}
    assert by_mid_default[1000] == pytest.approx(100.0)
    assert by_mid_default[2000] == pytest.approx(100.0)
    assert by_mid_default[3000] == pytest.approx(100.0)

    out_std = tmp_path / "mz_true_std"
    out_low = tmp_path / "mz_true_low"
    out_sp = tmp_path / "mz_true_sp"
    res_std = process_repmatch_files(
        files,
        output_dir=out_std,
        distance=10,
        num_required=2,
        missing_as_zero=True,
        generate_plots=False,
        low_memory=False,
        legacy=True,
    )
    res_low = process_repmatch_files(
        files,
        output_dir=out_low,
        distance=10,
        num_required=2,
        missing_as_zero=True,
        generate_plots=False,
        low_memory=True,
        spool_threshold=10_000_000,
        legacy=True,
    )
    res_sp = process_repmatch_files(
        files,
        output_dir=out_sp,
        distance=10,
        num_required=2,
        missing_as_zero=True,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
        legacy=True,
    )

    by_mid_mz = {g.midpoint: g.normalized_value for g in res_std[0].groups}
    # 5-of-5: median([100,100,100,100,100]) = 100.0
    assert by_mid_mz[1000] == pytest.approx(100.0)
    # 2-of-5: median([0,0,0,100,100]) = 0.0
    assert by_mid_mz[2000] == pytest.approx(0.0)
    # 3-of-5: median([0,0,80,100,120]) = 80.0
    assert by_mid_mz[3000] == pytest.approx(80.0)

    _assert_result_metadata_parity(res_std, res_low)
    _assert_result_metadata_parity(res_std, res_sp)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_sp, fmt="gff")


def test_empirical_spatial_fdr_tight_clusters_vs_uniform_random(tmp_path: Path) -> None:
    """Verify estimate_fdr=True gives near-0 FDR on tight reproducible clusters
    and high FDR (> 0.5) on dense uniform random coordinates, and writes key.txt fields."""
    # 1. Tight reproducible clusters separated by 5,000 bp -> shifted null produces 0 groups
    tight_reps = {
        1: [ReplicatePeak("chr1", 10_000 + i * 5_000, 100.0, 30, 1) for i in range(40)],
        2: [ReplicatePeak("chr1", 10_002 + i * 5_000, 110.0, 30, 2) for i in range(40)],
        3: [ReplicatePeak("chr1", 9_998 + i * 5_000, 95.0, 30, 3) for i in range(40)],
    }
    res_tight = match_replicates(
        tight_reps, distance=25, num_required=2, estimate_fdr=True, fdr_shift_bp=500
    )
    assert res_tight.null_shifted_groups == 0
    assert res_tight.empirical_fdr == pytest.approx(0.0)

    # Default estimate_fdr=False leaves FDR fields None
    res_off = match_replicates(tight_reps, distance=25, num_required=2, estimate_fdr=False)
    assert res_off.null_shifted_groups is None
    assert res_off.empirical_fdr is None

    # 2. Uniform random coordinates across a 50 kb window -> high chance overlap under shift
    import numpy as np

    rng = np.random.default_rng(42)
    rand_files = [tmp_path / f"rand_rep{r}.gff" for r in range(1, 4)]
    for r in range(1, 4):
        coords = sorted(int(x) for x in rng.integers(1_000, 51_000, size=250))
        _write_cwpair_gff(
            rand_files[r - 1],
            [("chr1", c, 50.0 + (idx % 11), 30) for idx, c in enumerate(coords)],
        )

    out_std = tmp_path / "fdr_std"
    out_low = tmp_path / "fdr_low"
    out_sp = tmp_path / "fdr_sp"
    res_std = process_repmatch_files(
        rand_files,
        output_dir=out_std,
        distance=50,
        num_required=2,
        estimate_fdr=True,
        fdr_shift_bp=500,
        generate_plots=False,
        low_memory=False,
    )
    res_low = process_repmatch_files(
        rand_files,
        output_dir=out_low,
        distance=50,
        num_required=2,
        estimate_fdr=True,
        fdr_shift_bp=500,
        generate_plots=False,
        low_memory=True,
        spool_threshold=10_000_000,
    )
    res_sp = process_repmatch_files(
        rand_files,
        output_dir=out_sp,
        distance=50,
        num_required=2,
        estimate_fdr=True,
        fdr_shift_bp=500,
        generate_plots=False,
        low_memory=True,
        spool_threshold=0,
    )

    assert res_std[0].empirical_fdr is not None
    assert res_std[0].null_shifted_groups is not None
    assert res_std[0].empirical_fdr > 0.5
    key_text = (out_std / "key.txt").read_text(encoding="utf-8")
    assert f"# null_shifted_groups\t{res_std[0].null_shifted_groups}\n" in key_text
    assert f"# empirical_spatial_fdr\t{res_std[0].empirical_fdr:.6f}\n" in key_text

    _assert_result_metadata_parity(res_std, res_low)
    _assert_result_metadata_parity(res_std, res_sp)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff")
    _assert_repmatch_dirs_byte_identical(out_std, out_sp, fmt="gff")


@pytest.mark.parametrize("normalization", ["legacy", "deseq", "shared"])
def test_full_three_mode_and_python_fallback_parity_all_new_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, normalization: str
) -> None:
    """Prove 100% byte-for-byte parity across standard, compact Numba, spooled Numba,
    compact Python fallback, and spooled Python fallback with ALL new options enabled."""
    import genetrack.repmatch as repmatch_mod

    files = [tmp_path / f"allopts_rep{r}.gff" for r in range(1, 4)]
    scales_true = (1.0, 0.5, 2.5)
    offsets = (0, 6, 13)
    for r_idx in range(3):
        lines: list[str] = []
        sc = scales_true[r_idx]
        off = offsets[r_idx]
        # 25 complete 3-way loci across chr1 and chr2, plus partial 2-way loci and orphans
        for i in range(25):
            chrom = "chr1" if i < 15 else "chr2"
            strand = "+" if i % 2 == 0 else "-"
            center = 1_000 + i * 300 + off
            val = (40.0 + (i % 7) * 10.0) * sc
            # Asymmetric start..end with explicit index=center
            lines.append(
                f"{chrom}\tgenetrack\t.\t{center - 15}\t{center + 5}\t{val:.2f}\t"
                f"{strand}\t.\tcw_distance=32;index={center}\n"
            )
        # Single-linkage chain tested against max_span=25
        chain_pos = (50_000, 50_018, 50_036)[r_idx]
        lines.append(
            f"chr1\tgenetrack\t.\t{chain_pos - 5}\t{chain_pos + 5}\t{100.0 * sc:.2f}\t+\t.\tindex={chain_pos}\n"
        )
        # Partial 2-of-3 site
        if r_idx in (0, 2):
            ppos = 60_000 + r_idx * 4
            lines.append(
                f"chr2\tgenetrack\t.\t{ppos}\t{ppos + 1}\t{70.0 * sc:.2f}\t-\t.\tcw_distance=20\n"
            )
        # Orphan
        opos = 80_000 + r_idx * 1_000
        lines.append(
            f"chr2\tgenetrack\t.\t{opos}\t{opos + 1}\t{30.0 * sc:.2f}\t+\t.\tcw_distance=20\n"
        )
        files[r_idx].write_text("".join(lines), encoding="utf-8")

    common_kwargs = dict(
        method="all",
        distance=20,
        distance_step=10,
        num_required=2,
        strand_aware=True,
        strict_gff3=True,
        normalization=normalization,
        order_independent=True,
        max_span=25,
        missing_as_zero=True,
        estimate_fdr=True,
        fdr_shift_bp=500,
        generate_plots=False,
    )

    out_std = tmp_path / f"p_{normalization}_std"
    out_low_nb = tmp_path / f"p_{normalization}_low_nb"
    out_sp_nb = tmp_path / f"p_{normalization}_sp_nb"
    out_low_py = tmp_path / f"p_{normalization}_low_py"
    out_sp_py = tmp_path / f"p_{normalization}_sp_py"
    spool_tmp = tmp_path / f"p_{normalization}_tmp"

    res_std = process_repmatch_files(files, output_dir=out_std, low_memory=False, **common_kwargs)
    res_low_nb = process_repmatch_files(
        files,
        output_dir=out_low_nb,
        low_memory=True,
        spool_threshold=10_000_000,
        **common_kwargs,
    )
    res_sp_nb = process_repmatch_files(
        files,
        output_dir=out_sp_nb,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_tmp,
        **common_kwargs,
    )
    assert list(spool_tmp.iterdir()) == []

    monkeypatch.setattr(repmatch_mod, "_HAS_NUMBA", False)
    res_low_py = process_repmatch_files(
        files,
        output_dir=out_low_py,
        low_memory=True,
        spool_threshold=10_000_000,
        **common_kwargs,
    )
    res_sp_py = process_repmatch_files(
        files,
        output_dir=out_sp_py,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_tmp,
        **common_kwargs,
    )
    assert list(spool_tmp.iterdir()) == []

    for res_other, out_other in (
        (res_low_nb, out_low_nb),
        (res_sp_nb, out_sp_nb),
        (res_low_py, out_low_py),
        (res_sp_py, out_sp_py),
    ):
        _assert_result_metadata_parity(res_std, res_other)
        _assert_repmatch_dirs_byte_identical(
            out_std, out_other, fmt="gff", methods=("closest", "largest")
        )


def test_new_option_argument_validation(tmp_path: Path) -> None:
    reps = {
        1: [ReplicatePeak("chr1", 100, 10.0, 0, 1)],
        2: [ReplicatePeak("chr1", 100, 10.0, 0, 2)],
    }
    with pytest.raises(ValueError, match="Unsupported normalization"):
        match_replicates(reps, normalization="invalid")
    with pytest.raises(ValueError, match="max_span"):
        match_replicates(reps, max_span=-1)
    with pytest.raises(ValueError, match="fdr_shift_bp"):
        match_replicates(reps, fdr_shift_bp=-10)

    f1 = tmp_path / "v1.gff"
    f2 = tmp_path / "v2.gff"
    _write_cwpair_gff(f1, [("chr1", 100, 10.0, 0)])
    _write_cwpair_gff(f2, [("chr1", 100, 10.0, 0)])
    with pytest.raises(ValueError, match="Unsupported normalization"):
        process_repmatch_files([f1, f2], normalization="invalid", generate_plots=False)
    with pytest.raises(ValueError, match="max_span"):
        process_repmatch_files([f1, f2], max_span=-5, generate_plots=False)
    with pytest.raises(ValueError, match="fdr_shift_bp"):
        process_repmatch_files([f1, f2], fdr_shift_bp=-1, generate_plots=False)


# ---------------------------------------------------------------------------
# 10. Modern defaults (legacy=False) vs legacy=True & 3-backend parity
# ---------------------------------------------------------------------------


def test_modern_defaults_deseq_and_order_independence_without_extra_flags(tmp_path: Path) -> None:
    """Verify legacy=False (default) automatically uses DESeq2 normalization and
    input-order-independent matching without any extra flags, while legacy=True
    restores 2011 defaults and explicit overrides are always honored."""
    import itertools

    # Part A: DESeq2 normalization active by default on MNAR shallow-replicate cohort
    f1 = tmp_path / "mnar_r1.gff"
    f2 = tmp_path / "mnar_r2.gff"
    f3 = tmp_path / "mnar_r3.gff"
    rows1: list[tuple[str, int, float, int]] = []
    rows2: list[tuple[str, int, float, int]] = []
    rows3: list[tuple[str, int, float, int]] = []
    for i in range(80):
        pos = 1_000 + i * 200
        val = 18.0 + (i % 5)
        rows1.append(("chr1", pos, val, 30))
        rows3.append(("chr1", pos + 1, val, 30))
    for i in range(20):
        pos = 50_000 + i * 200
        rows1.append(("chr1", pos, 90.0, 30))
        rows2.append(("chr1", pos + 1, 45.0, 30))
        rows3.append(("chr1", pos + 2, 90.0, 30))
    _write_cwpair_gff(f1, rows1)
    _write_cwpair_gff(f2, rows2)
    _write_cwpair_gff(f3, rows3)

    # Default call (no normalization= flag): must automatically use DESeq2 (Rep 2 scale == 2.0)
    out_default = tmp_path / "mnar_default"
    process_repmatch_files(
        [f1, f2, f3], output_dir=out_default, distance=10, num_required=2, generate_plots=False
    )
    default_scales = _parse_key_scales(out_default / "key.txt")
    assert default_scales[1] == pytest.approx(1.0, rel=1e-5)
    assert default_scales[2] == pytest.approx(2.0, rel=1e-5)
    assert default_scales[3] == pytest.approx(1.0, rel=1e-5)

    # Same check for match_replicates() with no extra flags
    reps_mnar = {
        1: parse_replicate_file(f1, 1),
        2: parse_replicate_file(f2, 2),
        3: parse_replicate_file(f3, 3),
    }
    res_mr_default = match_replicates(reps_mnar, distance=10, num_required=2)
    strong_grp = [g for g in res_mr_default.groups if g.num_replicates == 3][0]
    assert strong_grp.normalized_values[2] == pytest.approx(90.0, rel=1e-5)

    # legacy=True restores 2011 median normalization (Rep 2 scale < 0.6)
    out_legacy = tmp_path / "mnar_legacy"
    process_repmatch_files(
        [f1, f2, f3],
        output_dir=out_legacy,
        distance=10,
        num_required=2,
        generate_plots=False,
        legacy=True,
    )
    legacy_scales = _parse_key_scales(out_legacy / "key.txt")
    assert legacy_scales[2] < 0.6

    # Explicit overrides work in both directions
    out_override_leg = tmp_path / "mnar_override_leg"
    process_repmatch_files(
        [f1, f2, f3],
        output_dir=out_override_leg,
        distance=10,
        num_required=2,
        normalization="legacy",
        generate_plots=False,
        legacy=False,
    )
    assert _parse_key_scales(out_override_leg / "key.txt")[2] < 0.6

    for explicit_norm in ("deseq", "shared"):
        out_override_mod = tmp_path / f"mnar_override_{explicit_norm}"
        process_repmatch_files(
            [f1, f2, f3],
            output_dir=out_override_mod,
            distance=10,
            num_required=2,
            normalization=explicit_norm,
            generate_plots=False,
            legacy=True,
        )
        assert _parse_key_scales(out_override_mod / "key.txt")[2] == pytest.approx(2.0, rel=1e-5)

    # Part B: CLI-file-order independence active by default across all 6 permutations
    perm_files = [tmp_path / f"ord_{name}.gff" for name in ("A", "B", "C")]
    _write_cwpair_gff(
        perm_files[0],
        [("chr1", 100, 100.0, 30), ("chr1", 130, 60.0, 31), ("chr1", 500, 95.0, 25)],
    )
    _write_cwpair_gff(
        perm_files[1],
        [("chr1", 105, 20.0, 29), ("chr1", 132, 500.0, 33), ("chr1", 510, 110.0, 26)],
    )
    _write_cwpair_gff(
        perm_files[2],
        [("chr1", 118, 75.0, 32), ("chr1", 136, 90.0, 34), ("chr1", 505, 80.0, 27)],
    )

    baseline_groups: list[tuple[str, int, tuple[tuple[int, float, int], ...]]] | None = None
    baseline_orphans: list[tuple[str, int, float, int]] | None = None
    for idx, perm in enumerate(itertools.permutations([0, 1, 2])):
        ordered = [perm_files[i] for i in perm]
        res_p = process_repmatch_files(
            ordered,
            output_dir=tmp_path / f"perm_{idx}",
            method="closest",
            distance=35,
            num_required=2,
            generate_plots=False,
        )[0]
        sig_groups = [
            (
                g.chrom,
                g.midpoint,
                tuple(sorted((p.midpoint, p.value, p.distance) for p in g.peaks.values())),
            )
            for g in res_p.groups
        ]
        sig_orphans = sorted((o.chrom, o.midpoint, o.value, o.distance) for o in res_p.orphans)
        if baseline_groups is None:
            baseline_groups = sig_groups
            baseline_orphans = sig_orphans
        else:
            assert sig_groups == baseline_groups
            assert sig_orphans == baseline_orphans

    # Explicit order_independent override works in both directions
    order_sensitive = {
        1: [_pk("chr1", 100, 100.0, 1, 30)],
        2: [_pk("chr1", 105, 20.0, 2, 32), _pk("chr1", 130, 500.0, 2, 34)],
    }
    # Default (legacy=False) seeds 500.0 -> matches 130
    assert match_replicates(order_sensitive, method="closest", distance=50).groups[0].peaks[2].midpoint == 130
    # Explicit order_independent=False with legacy=False -> sequential seeding matches 105
    assert (
        match_replicates(
            order_sensitive, method="closest", distance=50, order_independent=False, legacy=False
        )
        .groups[0]
        .peaks[2]
        .midpoint
        == 105
    )
    # Explicit order_independent=True with legacy=True -> order-independent seeding matches 130
    assert (
        match_replicates(
            order_sensitive, method="closest", distance=50, order_independent=True, legacy=True
        )
        .groups[0]
        .peaks[2]
        .midpoint
        == 130
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_legacy_and_modern_default_three_backend_parity(tmp_path: Path, legacy: bool) -> None:
    """Verify 100% parity across match_replicates, standard process_repmatch_files,
    compact (low_memory=True), and disk-spooled (spool_threshold=0) backends under
    both legacy=False (default) and legacy=True."""
    files = [tmp_path / f"par_{legacy}_rep{r}.gff" for r in range(1, 4)]
    rows1: list[tuple[str, int, float, int]] = []
    rows2: list[tuple[str, int, float, int]] = []
    rows3: list[tuple[str, int, float, int]] = []

    # 25 weak 2-of-3 loci (Reps 1 & 3) + 25 strong 3-of-3 loci (Rep 2 at 0.5x depth)
    for i in range(25):
        p_weak = 1_000 + i * 200
        rows1.append(("chr1", p_weak, 20.0 + (i % 5), 30))
        rows3.append(("chr1", p_weak + 2, 20.0 + (i % 5), 30))

        p_strong = 20_000 + i * 200
        chrom = "chr1" if i < 15 else "chr2"
        rows1.append((chrom, p_strong, 100.0 + (i % 7) * 5.0, 32))
        rows2.append((chrom, p_strong + 3, 0.5 * (100.0 + (i % 7) * 5.0), 32))
        rows3.append((chrom, p_strong + 5, 100.0 + (i % 7) * 5.0, 32))

    # Order-sensitive competing peaks on chr2 (differs between legacy=False and legacy=True)
    rows1.append(("chr2", 60_000, 100.0, 30))
    rows2.append(("chr2", 60_005, 25.0, 30))
    rows2.append(("chr2", 60_030, 500.0, 30))

    # Orphans
    rows1.append(("chr2", 90_000, 40.0, 30))
    rows3.append(("chr2", 95_000, 45.0, 30))

    _write_cwpair_gff(files[0], rows1)
    _write_cwpair_gff(files[1], rows2)
    _write_cwpair_gff(files[2], rows3)

    out_std = tmp_path / f"out_std_{legacy}"
    out_low = tmp_path / f"out_low_{legacy}"
    out_sp = tmp_path / f"out_sp_{legacy}"
    spool_tmp = tmp_path / f"spool_tmp_{legacy}"

    common_kwargs = dict(
        method="all",
        distance=40,
        distance_step=10,
        num_required=2,
        generate_plots=False,
        legacy=legacy,
    )
    res_std = process_repmatch_files(files, output_dir=out_std, low_memory=False, **common_kwargs)
    res_low = process_repmatch_files(
        files,
        output_dir=out_low,
        low_memory=True,
        spool_threshold=10_000_000,
        **common_kwargs,
    )
    res_sp = process_repmatch_files(
        files,
        output_dir=out_sp,
        low_memory=True,
        spool_threshold=0,
        temp_dir=spool_tmp,
        **common_kwargs,
    )
    assert list(spool_tmp.iterdir()) == []

    # Verify match_replicates() matches process_repmatch_files(low_memory=False) directly
    reps = {r: parse_replicate_file(files[r - 1], r) for r in (1, 2, 3)}
    for m_idx, m_name in enumerate(("closest", "largest")):
        mr = match_replicates(
            reps,
            method=m_name,
            distance=40,
            distance_step=10,
            num_required=2,
            legacy=legacy,
        )
        assert mr.replicate_count_hist == res_std[m_idx].replicate_count_hist
        assert mr.global_median == pytest.approx(res_std[m_idx].global_median)
        assert mr.global_median_distance == pytest.approx(res_std[m_idx].global_median_distance)
        assert len(mr.groups) == len(res_std[m_idx].groups)
        assert [g.normalized_value for g in mr.groups] == [
            pytest.approx(g.normalized_value) for g in res_std[m_idx].groups
        ]

    # Verify exact metadata and byte-for-byte file parity across standard, compact, and spooled
    _assert_result_metadata_parity(res_std, res_low)
    _assert_result_metadata_parity(res_std, res_sp)
    _assert_repmatch_dirs_byte_identical(out_std, out_low, fmt="gff", methods=("closest", "largest"))
    _assert_repmatch_dirs_byte_identical(out_std, out_sp, fmt="gff", methods=("closest", "largest"))

    # Confirm the legacy flag actually distinguishes modern DESeq2 vs 2011 legacy scales
    scales = _parse_key_scales(out_std / "closest" / "key.txt")
    if legacy:
        assert scales[2] < 1.2
    else:
        assert scales[2] == pytest.approx(2.0, rel=1e-4)






"""Comprehensive tests and regression suite for modernized CWPair (genetrack.cwpair)."""

from __future__ import annotations

import csv
import gc
import gzip
import time
import tracemalloc
import warnings
from pathlib import Path

import pytest

import genetrack.cwpair as cwpair_mod
from genetrack.cwpair import (
    FrequencyDistribution,
    natural_chrom_key,
    pair_peaks,
    parse_peak_file,
    process_cwpair_file,
    write_cwpair_statistics,
)
from genetrack.models import CalledPeak


def _mk_peak(
    chrom: str,
    strand: str,
    start: int,
    end: int,
    value: float,
    stddev: float = 0.0,
) -> CalledPeak:
    return CalledPeak(
        chrom=chrom,
        strand=strand,
        index=(start + end) // 2,
        start=start,
        end=end,
        value=value,
        stddev=stddev,
    )


def _toy_strand_peaks() -> list[CalledPeak]:
    """Toy ChIP-exo dataset where mode, closest, and largest pick distinct Crick peaks.

    Four clean background pairs on chr1 establish a clear mode at cw_distance = +35.
    On chr2, a Watson peak at midpoint 500 has three Crick candidates in [-50, +100]:
      - Crick A at midpoint 510 (d = +10, value = 20)  -> closest (smallest d >= 0)
      - Crick B at midpoint 535 (d = +35, value = 30)  -> mode (matches mode = 35)
      - Crick C at midpoint 580 (d = +80, value = 200) -> largest (highest value)
    Plus one isolated Watson orphan on chr2 at midpoint 2000.
    """
    peaks = [
        # Four clean pairs at cw_distance = +35 on chr1
        _mk_peak("chr1", "+", 90, 110, 50.0),
        _mk_peak("chr1", "-", 125, 145, 45.0),
        _mk_peak("chr1", "+", 490, 510, 60.0),
        _mk_peak("chr1", "-", 525, 545, 55.0),
        _mk_peak("chr1", "+", 990, 1010, 40.0),
        _mk_peak("chr1", "-", 1025, 1045, 38.0),
        _mk_peak("chr1", "+", 1490, 1510, 42.0),
        _mk_peak("chr1", "-", 1525, 1545, 41.0),
        # Distinguishing locus on chr2
        _mk_peak("chr2", "+", 490, 510, 100.0),  # mid = 500
        _mk_peak("chr2", "-", 500, 520, 20.0),   # mid = 510 (d = +10, closest)
        _mk_peak("chr2", "-", 525, 545, 30.0),   # mid = 535 (d = +35, mode)
        _mk_peak("chr2", "-", 570, 590, 200.0),  # mid = 580 (d = +80, largest)
        # Orphan Watson peak on chr2
        _mk_peak("chr2", "+", 1990, 2010, 15.0),
    ]
    return peaks


# ---------------------------------------------------------------------------
# 1. Core Pairing Methods: mode, closest, largest, all
# ---------------------------------------------------------------------------


def test_pairing_methods_mode_closest_largest() -> None:
    peaks = _toy_strand_peaks()

    res_mode = pair_peaks(peaks, method="mode", up_distance=50, down_distance=100)
    res_closest = pair_peaks(peaks, method="closest", up_distance=50, down_distance=100)
    res_largest = pair_peaks(peaks, method="largest", up_distance=50, down_distance=100)

    # All methods pair 5 Watson peaks and leave 3 orphans (2 unused Cricks + 1 orphan Watson)
    for res in (res_mode, res_closest, res_largest):
        assert len(res.pairs) == 5
        assert len(res.orphans) == 3
        assert 2 * len(res.pairs) + len(res.orphans) == len(peaks)
        assert res.preview_mode == 35
        assert isinstance(res.preview_mode, int)

    chr2_mode = [p for p in res_mode.pairs if p.chrom == "chr2"][0]
    chr2_closest = [p for p in res_closest.pairs if p.chrom == "chr2"][0]
    chr2_largest = [p for p in res_largest.pairs if p.chrom == "chr2"][0]

    assert chr2_mode.cw_distance == 35
    assert chr2_mode.crick.midpoint == 535
    assert chr2_closest.cw_distance == 10
    assert chr2_closest.crick.midpoint == 510
    assert chr2_largest.cw_distance == 80
    assert chr2_largest.crick.midpoint == 580


def test_match_closest_prefers_non_negative_before_negative() -> None:
    """Preserve legacy match_closest: d >= 0 preferred over d < 0, then less negative."""
    # Case A: d = -5 vs d = +20 -> must pick +20 (non-negative preferred!)
    peaks_a = [
        _mk_peak("chr1", "+", 90, 110, 50.0),   # mid = 100
        _mk_peak("chr1", "-", 85, 105, 80.0),   # mid = 95  (d = -5)
        _mk_peak("chr1", "-", 110, 130, 40.0),  # mid = 120 (d = +20)
    ]
    res_a = pair_peaks(peaks_a, method="closest", up_distance=50, down_distance=100)
    assert len(res_a.pairs) == 1
    assert res_a.pairs[0].cw_distance == 20
    assert len(res_a.orphans) == 1
    assert res_a.orphans[0].midpoint == 95

    # Case B: only negative distances d = -30 vs d = -5 -> must pick -5 (less negative)
    peaks_b = [
        _mk_peak("chr1", "+", 90, 110, 50.0),  # mid = 100
        _mk_peak("chr1", "-", 60, 80, 90.0),   # mid = 70 (d = -30)
        _mk_peak("chr1", "-", 85, 105, 30.0),  # mid = 95 (d = -5)
    ]
    res_b = pair_peaks(peaks_b, method="closest", up_distance=50, down_distance=100)
    assert len(res_b.pairs) == 1
    assert res_b.pairs[0].cw_distance == -5
    assert res_b.orphans[0].midpoint == 70


def test_process_cwpair_file_method_all(tmp_path: Path) -> None:
    gff = tmp_path / "toy_sample.gff"
    lines = []
    for p in _toy_strand_peaks():
        lines.append(f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\tstddev=1.0")
    gff.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats = process_cwpair_file(gff, method="all", plot_format="png", generate_plots=True)
    assert len(stats) == 3
    assert [s["method"] for s in stats] == ["mode", "closest", "largest"]

    for s in stats:
        out_dir = Path(s["output_dir"])
        assert out_dir.name == f"cwpair_output_{s['method']}_f0u50d100b1"
        assert Path(s["summary_file"]).exists()
        assert Path(s["detail_file"]).exists()
        assert Path(s["orphan_file"]).exists()
        assert Path(s["preview_plot"]).exists()
        assert Path(s["final_plot"]).exists()
        assert Path(s["combined_plot"]).exists()
        assert (out_dir / "statistics.txt").exists()
        assert s["num_pairs"] == 5
        assert s["paired"] == 10
        assert s["orphans"] == 3


def test_pair_peaks_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="process_cwpair_file"):
        pair_peaks([], method="all")
    with pytest.raises(ValueError, match="Unsupported pairing method"):
        pair_peaks([], method="unknown")
    with pytest.raises(ValueError, match="binsize"):
        pair_peaks([], binsize=0)
    with pytest.raises(ValueError, match="threshold"):
        pair_peaks([], threshold=-1.0)
    with pytest.raises(ValueError, match="pair_threshold"):
        pair_peaks([], pair_threshold=-0.5)
    with pytest.raises(ValueError, match="max_qvalue"):
        pair_peaks([], max_qvalue=0.0)
    with pytest.raises(ValueError, match="max_qvalue"):
        pair_peaks([], max_qvalue=1.5)
    with pytest.raises(ValueError, match="sort_chrom"):
        pair_peaks([], sort_chrom="invalid")
    with pytest.raises(ValueError, match="sort_score"):
        pair_peaks([], sort_score="invalid")


# ---------------------------------------------------------------------------
# 2. Regression Test — Bug 1: Headerless Row-1 Retention & Multi-Format Parsing
# ---------------------------------------------------------------------------


def test_bug1_headerless_gff_row1_retained(tmp_path: Path) -> None:
    """Headerless GeneTrack GFF must NOT drop row 1."""
    gff = tmp_path / "headerless.gff"
    gff.write_text(
        "chr1\tgenetrack\t.\t990\t1010\t30\t+\t.\tstddev=1.12;height=8.5\n"
        "chr1\tgenetrack\t.\t1025\t1045\t26\t-\t.\tstddev=1.08\n"
        "chr2\tgenetrack\t.\t1990\t2010\t18\t+\t.\tstddev=0.67\n"
        "chr2\tgenetrack\t.\t2025\t2045\t18\t-\t.\tstddev=0.67\n",
        encoding="utf-8",
    )
    peaks = parse_peak_file(gff)
    assert len(peaks) == 4
    assert peaks[0].chrom == "chr1"
    assert peaks[0].start == 990
    assert peaks[0].end == 1010
    assert peaks[0].value == 30.0
    assert peaks[0].stddev == pytest.approx(1.12)
    assert peaks[0].height == pytest.approx(8.5)

    res = pair_peaks(peaks, method="mode", legacy=True)
    assert len(res.pairs) == 2
    assert len(res.orphans) == 0
    assert res.pairs[0].chrom == "chr1"
    assert res.pairs[0].midpoint == 1017
    assert res.pairs[0].cw_distance == 35


def test_bug1_headers_comments_txt_and_bed_parsing(tmp_path: Path) -> None:
    # Headered + commented GFF
    gff = tmp_path / "with_header.gff"
    gff.write_text(
        "##gff-version 3\n"
        "# comment line\n"
        "\n"
        "chrom\tsource\tfeature\tstart\tend\tscore\tstrand\tframe\tattr\n"
        "chr1\tgenetrack\t.\t90\t110\t50.0\t+\t.\t.\n"
        "chr1\tgenetrack\t.\t125\t145\t45.0\t-\t.\t.\n",
        encoding="utf-8",
    )
    assert len(parse_peak_file(gff)) == 2

    # Headerless and headered 5-col TXT
    txt_no_hdr = tmp_path / "no_header.txt"
    txt_no_hdr.write_text(
        "chr1\t+\t90\t110\t50.0\n"
        "chr1\t-\t125\t145\t45.0\n",
        encoding="utf-8",
    )
    peaks_txt = parse_peak_file(txt_no_hdr)
    assert len(peaks_txt) == 2
    assert peaks_txt[0].start == 90 and peaks_txt[0].strand == "+"

    txt_hdr = tmp_path / "with_header.txt"
    txt_hdr.write_text(
        "chrom\tstrand\tstart\tend\tvalue\n"
        "chr1\t+\t90\t110\t50.0\n"
        "chr1\t-\t125\t145\t45.0\n",
        encoding="utf-8",
    )
    assert len(parse_peak_file(txt_hdr)) == 2

    # 6-col BED (0-based start -> 1-based inclusive start + 1)
    bed = tmp_path / "peaks.bed"
    bed.write_text(
        "track name=peaks\n"
        "chr1\t89\t110\tpeak_w\t50.0\t+\n"
        "chr1\t124\t145\tpeak_c\t45.0\t-\n",
        encoding="utf-8",
    )
    peaks_bed = parse_peak_file(bed)
    assert len(peaks_bed) == 2
    assert peaks_bed[0].start == 90 and peaks_bed[0].end == 110 and peaks_bed[0].midpoint == 100
    assert peaks_bed[1].start == 125 and peaks_bed[1].end == 145 and peaks_bed[1].midpoint == 135
    res_bed = pair_peaks(peaks_bed, method="closest")
    assert len(res_bed.pairs) == 1
    assert res_bed.pairs[0].cw_distance == 35


# ---------------------------------------------------------------------------
# 3. Regression Test — Bug 2: Odd start+end Crick Deletion & Duplicate Midpoints
# ---------------------------------------------------------------------------


def test_bug2_odd_start_plus_end_crick_last_peak_and_adjacent() -> None:
    """Regression for Python 3 `/ 2` vs `// 2` Crick deletion bug.

    In legacy cwpair_v2.py:
    - Matching a Crick peak with odd `start + end` (e.g. 100 + 121 = 221 -> 110.5)
      used `bisect_left(keys, 110.5)` on integer `keys` containing `110`, which
      returned `i + 1`:
      - Deleting the WRONG adjacent peak if another Crick existed after it!
      - Crashing with `IndexError: list assignment index out of range` if it was
        the LAST Crick peak on the chromosome!
    """
    peaks = [
        # Pair 1: Watson mid=75 matches odd Crick (start=100, end=121 -> mid=110)
        _mk_peak("chr1", "+", 65, 85, 100.0),    # mid = 75
        _mk_peak("chr1", "-", 100, 121, 90.0),   # mid = 110 (odd start+end = 221)
        # Pair 2: Adjacent Crick immediately after (mid=111), matched by Watson mid=76
        _mk_peak("chr1", "+", 66, 86, 80.0),     # mid = 76
        _mk_peak("chr1", "-", 101, 121, 70.0),   # mid = 111
        # Pair 3: LAST Crick peak on chromosome ALSO has odd start+end (500+521=1021 -> mid=510)
        _mk_peak("chr1", "+", 465, 485, 60.0),   # mid = 475
        _mk_peak("chr1", "-", 500, 521, 55.0),   # mid = 510 (LAST Crick on chr1!)
    ]

    for method in ("mode", "closest", "largest"):
        res = pair_peaks(peaks, method=method, up_distance=50, down_distance=100)
        assert len(res.pairs) == 3
        assert len(res.orphans) == 0
        # Verify exact distinct Crick peaks were matched (no double-match, no wrong deletion)
        matched_cricks = {(p.crick.start, p.crick.end) for p in res.pairs}
        assert matched_cricks == {(100, 121), (101, 121), (500, 521)}


def test_bug2_duplicate_crick_midpoints_exact_removal() -> None:
    """Multiple Crick peaks sharing the exact same midpoint must be removed one-by-one."""
    peaks = [
        # Two Watson peaks near two Crick peaks that BOTH have midpoint 135
        _mk_peak("chr1", "+", 90, 110, 100.0),  # mid = 100 (stronger Watson matches first)
        _mk_peak("chr1", "+", 95, 115, 50.0),   # mid = 105 (matches second Crick)
        _mk_peak("chr1", "-", 125, 145, 20.0),  # mid = 135, smaller value
        _mk_peak("chr1", "-", 120, 150, 95.0),  # mid = 135, larger value (exact same midpoint!)
    ]
    res = pair_peaks(peaks, method="largest", up_distance=50, down_distance=100)
    assert len(res.pairs) == 2
    assert len(res.orphans) == 0

    by_w_mid = {p.watson.midpoint: p for p in res.pairs}
    # Stronger Watson (100) gets larger Crick (value=95, start=120, end=150)
    assert by_w_mid[100].crick.value == 95.0
    assert (by_w_mid[100].crick.start, by_w_mid[100].crick.end) == (120, 150)
    # Second Watson (105) gets remaining Crick (value=20, start=125, end=145)
    assert by_w_mid[105].crick.value == 20.0
    assert (by_w_mid[105].crick.start, by_w_mid[105].crick.end) == (125, 145)


# ---------------------------------------------------------------------------
# 4. Regression Test — Bug 3: Exact Integer cw_distance & Pair Midpoint
# ---------------------------------------------------------------------------


def test_bug3_integer_cw_distance_and_midpoint(tmp_path: Path) -> None:
    peaks = [
        _mk_peak("chr1", "+", 100, 121, 30.0),  # mid = 110
        _mk_peak("chr1", "-", 135, 156, 25.0),  # mid = 145
    ]
    res = pair_peaks(peaks, method="mode")
    assert len(res.pairs) == 1
    pair = res.pairs[0]
    assert type(pair.cw_distance) is int
    assert pair.cw_distance == 35
    assert type(pair.midpoint) is int
    assert pair.midpoint == (100 + 121 + 135 + 156) // 4  # 512 // 4 = 128

    gff_in = tmp_path / "in.gff"
    gff_in.write_text(
        "chr1\tgenetrack\t.\t100\t121\t30.0\t+\t.\t.\n"
        "chr1\tgenetrack\t.\t135\t156\t25.0\t-\t.\t.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    stats = process_cwpair_file(gff_in, output_dir=out_dir, fmt="gff", generate_plots=False)
    gff_text = Path(stats[0]["summary_file"]).read_text(encoding="utf-8").strip()
    cols = gff_text.split("\t")
    assert len(cols) == 9
    assert cols[3] == "128"
    assert cols[4] == "129"
    assert cols[8] == "cw_distance=35"
    assert "35.0" not in cols[8]


# ---------------------------------------------------------------------------
# 5. Regression Test — Bug 4: FrequencyDistribution binsize=1 vs >1 & Empty Safety
# ---------------------------------------------------------------------------


def test_bug4_frequency_distribution_binsize1_vs_binsize10_and_empty() -> None:
    # binsize=1 -> exact integer bin and exact integer mode (NOT d + 0.5!)
    fd1 = FrequencyDistribution(-50, 100, binsize=1)
    assert fd1.mode() is None
    assert fd1.get_bin(35) == 35
    assert type(fd1.get_bin(35)) is int
    for d in (34, 35, 35, 35, 36):
        fd1.add(d)
    mode1 = fd1.mode()
    assert mode1 == 35
    assert type(mode1) is int

    # binsize=10 -> bin center start + ((x - start) // binsize) * binsize + binsize / 2.0
    fd10 = FrequencyDistribution(-50, 100, binsize=10)
    assert fd10.get_bin(30) == 35.0
    assert fd10.get_bin(35) == 35.0
    assert fd10.get_bin(39) == 35.0
    assert fd10.get_bin(40) == 45.0
    assert fd10.get_bin(-50) == -45.0
    for d in (31, 32, 38, 42):
        fd10.add(d)
    assert fd10.mode() == 35.0

    # End-to-end pair_peaks with binsize=10
    peaks_b10 = [
        _mk_peak("chr1", "+", 90, 110, 50.0),    # mid = 100
        _mk_peak("chr1", "-", 121, 141, 45.0),   # mid = 131 (d = 31 -> bin 35.0)
        _mk_peak("chr1", "+", 490, 510, 60.0),   # mid = 500
        _mk_peak("chr1", "-", 528, 548, 55.0),   # mid = 538 (d = 38 -> bin 35.0)
        _mk_peak("chr1", "+", 990, 1010, 70.0),  # mid = 1000
        _mk_peak("chr1", "-", 1025, 1045, 65.0), # mid = 1035 (d = 35 -> bin 35.0)
        _mk_peak("chr1", "-", 1070, 1090, 99.0), # mid = 1080 (d = 80 -> bin 85.0)
    ]
    res_b10 = pair_peaks(peaks_b10, method="mode", binsize=10)
    assert res_b10.preview_mode == 35.0
    assert res_b10.final_mode == 35.0
    assert len(res_b10.pairs) == 3
    assert len(res_b10.orphans) == 1
    assert res_b10.orphans[0].midpoint == 1080


def test_bug4_empty_inputs_and_no_pairs_in_window(tmp_path: Path) -> None:
    # Completely empty peak list
    res_empty = pair_peaks([], method="mode")
    assert res_empty.pairs == []
    assert res_empty.orphans == []
    assert res_empty.preview_mode is None
    assert res_empty.final_mode is None
    assert res_empty.perc95 == 0.0
    assert res_empty.preview_dist == {}
    assert res_empty.final_dist == {}

    # Peaks exist, but none within distance window -> preview_mode is None (no ValueError!)
    far_peaks = [
        _mk_peak("chr1", "+", 100, 120, 50.0),
        _mk_peak("chr1", "-", 5000, 5020, 50.0),
    ]
    res_far = pair_peaks(far_peaks, method="mode", up_distance=50, down_distance=100)
    assert res_far.pairs == []
    assert len(res_far.orphans) == 2
    assert res_far.preview_mode is None
    assert res_far.final_mode is None

    # Empty file through process_cwpair_file (including plots)
    empty_file = tmp_path / "empty.gff"
    empty_file.write_text("# header only\n", encoding="utf-8")
    stats = process_cwpair_file(
        empty_file, output_dir=tmp_path / "empty_out", plot_format="png", generate_plots=True
    )
    assert stats[0]["num_pairs"] == 0
    assert stats[0]["preview_mode"] is None
    assert stats[0]["final_mode"] is None
    assert stats[0]["perc95"] == 0.0
    assert Path(stats[0]["preview_plot"]).exists()


# ---------------------------------------------------------------------------
# 6. Regression Test — Bug 5: Natural Chrom Sorting & Score Sorting (GFF & TXT)
# ---------------------------------------------------------------------------


def test_bug5_natural_chrom_key_order() -> None:
    chroms = ["chrM", "chr10", "chr2", "chrY", "chr1", "chrX", "chrUn_gl000220", "chr2_random"]
    sorted_chroms = sorted(chroms, key=natural_chrom_key)
    assert sorted_chroms[:6] == ["chr1", "chr2", "chr10", "chrX", "chrY", "chrM"]


@pytest.mark.parametrize("fmt", ["gff", "txt"])
def test_bug5_chrom_and_score_sorting_gff_and_txt(tmp_path: Path, fmt: str) -> None:
    """Sorting by chr* names and score must work cleanly for BOTH gff and txt."""
    peaks = [
        # chr10: pair value = 90
        _mk_peak("chr10", "+", 90, 110, 50.0),
        _mk_peak("chr10", "-", 125, 145, 40.0),
        # chr2: pair value = 30
        _mk_peak("chr2", "+", 90, 110, 15.0),
        _mk_peak("chr2", "-", 125, 145, 15.0),
        # chrX: pair value = 200
        _mk_peak("chrX", "+", 90, 110, 100.0),
        _mk_peak("chrX", "-", 125, 145, 100.0),
        # chr1: pair value = 60
        _mk_peak("chr1", "+", 90, 110, 30.0),
        _mk_peak("chr1", "-", 125, 145, 30.0),
    ]
    in_gff = tmp_path / "chroms.gff"
    in_gff.write_text(
        "\n".join(
            f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\t."
            for p in peaks
        )
        + "\n",
        encoding="utf-8",
    )

    def _read_chroms_and_scores(path: Path) -> tuple[list[str], list[float]]:
        chroms_out: list[str] = []
        scores_out: list[float] = []
        with open(path, "r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            for row in reader:
                if fmt == "txt" and row[0] == "chrom":
                    continue
                chroms_out.append(row[0])
                scores_out.append(float(row[5] if fmt == "gff" else row[3]))
        return chroms_out, scores_out

    # 1) sort_chrom="asc", sort_score="none"
    s_asc = process_cwpair_file(
        in_gff,
        output_dir=tmp_path / f"asc_{fmt}",
        fmt=fmt,
        sort_chrom="asc",
        sort_score="none",
        generate_plots=False,
    )
    chroms_asc, _ = _read_chroms_and_scores(Path(s_asc[0]["summary_file"]))
    assert chroms_asc == ["chr1", "chr2", "chr10", "chrX"]

    # 2) sort_chrom="desc", sort_score="none"
    s_desc = process_cwpair_file(
        in_gff,
        output_dir=tmp_path / f"desc_{fmt}",
        fmt=fmt,
        sort_chrom="desc",
        sort_score="none",
        generate_plots=False,
    )
    chroms_desc, _ = _read_chroms_and_scores(Path(s_desc[0]["summary_file"]))
    assert chroms_desc == ["chrX", "chr10", "chr2", "chr1"]

    # 3) sort_score="desc" (must sort descending by score in BOTH gff and txt!)
    s_score_desc = process_cwpair_file(
        in_gff,
        output_dir=tmp_path / f"score_desc_{fmt}",
        fmt=fmt,
        sort_chrom="asc",
        sort_score="desc",
        generate_plots=False,
    )
    _, scores_desc = _read_chroms_and_scores(Path(s_score_desc[0]["summary_file"]))
    assert scores_desc == [200.0, 90.0, 60.0, 30.0]

    # 4) sort_score="asc"
    s_score_asc = process_cwpair_file(
        in_gff,
        output_dir=tmp_path / f"score_asc_{fmt}",
        fmt=fmt,
        sort_chrom="asc",
        sort_score="asc",
        generate_plots=False,
    )
    _, scores_asc = _read_chroms_and_scores(Path(s_score_asc[0]["summary_file"]))
    assert scores_asc == [30.0, 60.0, 90.0, 200.0]


# ---------------------------------------------------------------------------
# 7. Regression Test — Bug 6: Filtering (-f & -F), Plots, Gzip, Statistics
# ---------------------------------------------------------------------------


def test_bug6_relative_and_absolute_filtering(tmp_path: Path) -> None:
    # 20 peaks (10 pairs) with values 10, 20, ..., 100 (perc95 = 100.0)
    peaks: list[CalledPeak] = []
    for i in range(1, 11):
        val = float(i * 10)
        base = i * 500
        peaks.append(_mk_peak("chr1", "+", base, base + 20, val))
        peaks.append(_mk_peak("chr1", "-", base + 35, base + 55, val))

    # Relative threshold 0.25 -> cutoff = 0.25 * 100.0 = 25.0 -> keeps values 30..100 (8 pairs)
    res_rel = pair_peaks(peaks, threshold=0.25)
    assert res_rel.perc95 == 100.0
    assert len(res_rel.pairs) == 8
    assert min(p.watson.value for p in res_rel.pairs) == 30.0

    # Absolute threshold 50.0 -> keeps values > 50.0 (60..100 -> 5 pairs)
    res_abs = pair_peaks(peaks, threshold=50.0)
    assert len(res_abs.pairs) == 5
    assert min(p.watson.value for p in res_abs.pairs) == 60.0

    # Threshold higher than all peaks -> empty safely (no IndexError / ZeroDivisionError!)
    res_all_filtered = pair_peaks(peaks, threshold=1000.0)
    assert res_all_filtered.pairs == []
    assert res_all_filtered.orphans == []
    assert res_all_filtered.preview_mode is None

    # Verify legacy directory naming tags: f25 vs fa50
    in_gff = tmp_path / "filt.gff"
    in_gff.write_text(
        "\n".join(
            f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\t."
            for p in peaks
        )
        + "\n",
        encoding="utf-8",
    )
    st_rel = process_cwpair_file(in_gff, threshold=0.25, generate_plots=False, legacy=True)
    st_abs = process_cwpair_file(in_gff, threshold=50.0, generate_plots=False, legacy=True)
    assert Path(st_rel[0]["output_dir"]).name == "cwpair_output_mode_f25u50d100b1"
    assert Path(st_abs[0]["output_dir"]).name == "cwpair_output_mode_fa50u50d100b1"


@pytest.mark.parametrize("plot_format", ["pdf", "png", "svg"])
def test_bug6_plot_generation_and_no_figure_leaks(tmp_path: Path, plot_format: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    in_gff = tmp_path / "plot_test.gff"
    in_gff.write_text(
        "\n".join(
            f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\t."
            for p in _toy_strand_peaks()
        )
        + "\n",
        encoding="utf-8",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = process_cwpair_file(
            in_gff,
            output_dir=tmp_path / f"plots_{plot_format}",
            plot_format=plot_format,
            generate_plots=True,
        )

    # Zero Arial missing-font warnings
    font_warnings = [w for w in caught if "Arial" in str(w.message) or "findfont" in str(w.message)]
    assert font_warnings == []

    # All 3 plot files created and non-empty
    for key in ("preview_plot", "final_plot", "combined_plot"):
        p = Path(stats[0][key])
        assert p.exists()
        assert p.suffix == f".{plot_format}"
        assert p.stat().st_size > 0

    # Zero leaked open matplotlib figures
    assert plt.get_fignums() == []


def test_gzip_input_and_output_and_statistics(tmp_path: Path) -> None:
    gz_in = tmp_path / "sample.sorted.gff.gz"
    content = "\n".join(
        f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\t."
        for p in _toy_strand_peaks()
    ) + "\n"
    with gzip.open(gz_in, "wt", encoding="utf-8") as fh:
        fh.write(content)

    out_dir = tmp_path / "gz_out"
    stats1 = process_cwpair_file(
        gz_in,
        output_dir=out_dir,
        fmt="gff",
        gzip_output=True,
        generate_plots=False,
    )
    summary_gz = Path(stats1[0]["summary_file"])
    detail_gz = Path(stats1[0]["detail_file"])
    orphan_gz = Path(stats1[0]["orphan_file"])

    # Multi-dot stem preserved and gzipped
    assert summary_gz.name == "S_sample.sorted.gff.gz"
    assert detail_gz.name == "D_sample.sorted.txt.gz"
    assert orphan_gz.name == "O_sample.sorted.txt.gz"

    with gzip.open(summary_gz, "rt", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    assert len(rows) == 5
    assert all("cw_distance=" in r[8] and "." not in r[8].split("=")[1] for r in rows)

    with gzip.open(detail_gz, "rt", encoding="utf-8") as fh:
        detail_rows = list(csv.reader(fh, delimiter="\t"))
    assert len(detail_rows) == 6  # 1 header + 5 pairs
    assert len(detail_rows[0]) == 13

    with gzip.open(orphan_gz, "rt", encoding="utf-8") as fh:
        orphan_rows = list(csv.reader(fh, delimiter="\t"))
    assert len(orphan_rows) == 4  # 1 header + 3 orphans

    # Multi-file statistics aggregation via write_cwpair_statistics
    stats2 = dict(stats1[0], fname="sample2.gff.gz")
    write_cwpair_statistics([stats1[0], stats2])
    stats_file = out_dir / "statistics.txt"
    with open(stats_file, "r", encoding="utf-8") as fh:
        stat_rows = list(csv.reader(fh, delimiter="\t"))
    assert stat_rows[0] == ["fname", "final_mode", "preview_mode", "perc95", "paired", "orphans"]
    assert len(stat_rows) == 3
    assert stat_rows[1][0] == "sample.sorted.gff.gz"
    assert stat_rows[2][0] == "sample2.gff.gz"


# ---------------------------------------------------------------------------
# 8. Performance Test: 50,000 Peaks (< 1.0 s)
# ---------------------------------------------------------------------------


def test_performance_50000_peaks_under_1s() -> None:
    """Pairing 50,000 peaks (25,000 Watson + 25,000 Crick) must finish in < 1.0 s."""
    peaks: list[CalledPeak] = []
    # 5 chromosomes x 5,000 Watson + 5,000 Crick = 50,000 peaks
    for c_idx in range(1, 6):
        chrom = f"chr{c_idx}"
        for i in range(5000):
            base = (i + 1) * 200
            val = float((i % 100) + 10)
            peaks.append(
                CalledPeak(
                    chrom=chrom,
                    strand="+",
                    index=base,
                    start=base - 10,
                    end=base + 10,
                    value=val,
                )
            )
            peaks.append(
                CalledPeak(
                    chrom=chrom,
                    strand="-",
                    index=base + 35,
                    start=base + 25,
                    end=base + 45,
                    value=val,
                )
            )

    assert len(peaks) == 50_000

    t0 = time.perf_counter()
    res = pair_peaks(peaks, method="mode", up_distance=50, down_distance=100)
    elapsed = time.perf_counter() - t0

    assert len(res.pairs) == 25_000
    assert len(res.orphans) == 0
    assert res.preview_mode == 35
    assert res.final_mode == 35
    assert elapsed < 1.0, f"50,000 peaks took {elapsed:.3f}s (expected < 1.0s)"


# ---------------------------------------------------------------------------
# 9. Low-Memory Columnar Backend Parity & 500,000-Peak Speed/Memory Tests
# ---------------------------------------------------------------------------


def _read_text_maybe_gz(path: Path) -> str:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8")


def _assert_cwpair_outputs_identical(stats_lo: list[dict], stats_hi: list[dict]) -> None:
    """Assert 100% byte-identical S_, D_, O_, statistics.txt, and stat metadata."""
    assert len(stats_lo) == len(stats_hi)
    comparable_keys = (
        "fname",
        "method",
        "final_mode",
        "preview_mode",
        "perc95",
        "paired",
        "orphans",
        "num_pairs",
        "paired_peaks",
        "orphan_peaks",
        "total_peaks",
        "paired_fraction",
        "up_distance",
        "down_distance",
        "binsize",
        "threshold",
    )
    for lo, hi in zip(stats_lo, stats_hi):
        for key in comparable_keys:
            assert lo[key] == hi[key], f"Mismatch for {key}: {lo[key]!r} != {hi[key]!r}"
            assert type(lo[key]) is type(hi[key]), (
                f"Type mismatch for {key}: {type(lo[key])} != {type(hi[key])}"
            )
        for file_key in ("summary_file", "detail_file", "orphan_file", "stats_path"):
            p_lo = Path(lo[file_key])
            p_hi = Path(hi[file_key])
            assert p_lo.name == p_hi.name
            assert _read_text_maybe_gz(p_lo) == _read_text_maybe_gz(p_hi), (
                f"Content mismatch in {file_key} ({p_lo.name})"
            )


def _complex_parity_peaks() -> list[CalledPeak]:
    """Rich multi-chromosome dataset exercising every tie-breaker and edge case."""
    return [
        # chr10: mode anchors (cw_dist = +35), odd start+end, and score ties
        _mk_peak("chr10", "+", 90, 110, 50.0),      # mid=100
        _mk_peak("chr10", "-", 125, 145, 45.0),    # mid=135 (d=+35, sum=95)
        _mk_peak("chr10", "+", 490, 511, 60.0),    # mid=500 (odd start+end)
        _mk_peak("chr10", "-", 525, 546, 35.0),    # mid=535 (odd start+end, d=+35, sum=95)
        _mk_peak("chr10", "+", 990, 1010, 80.0),   # mid=1000
        _mk_peak("chr10", "-", 1025, 1045, 15.0),  # mid=1035 (d=+35, sum=95)
        # Unstranded peak (must be ignored identically in both paths)
        _mk_peak("chr10", ".", 1200, 1220, 999.0),
        # chr2: duplicate Crick midpoints, negative vs positive closest, largest ties
        _mk_peak("chr2", "+", 190, 210, 100.0),    # mid=200 (stronger Watson matches first)
        _mk_peak("chr2", "+", 195, 215, 50.0),     # mid=205
        _mk_peak("chr2", "-", 185, 205, 80.0),     # mid=195 (d=-5 for w=200, d=-10 for w=205)
        _mk_peak("chr2", "-", 200, 220, 40.0),     # mid=210 (d=+10 for w=200, d=+5 for w=205)
        _mk_peak("chr2", "-", 225, 245, 20.0),     # mid=235 (dup mid=235, smaller val)
        _mk_peak("chr2", "-", 220, 250, 90.0),     # mid=235 (dup mid=235, larger val)
        _mk_peak("chr2", "-", 270, 290, 90.0),     # mid=280 (tie in val=90, larger |d|)
        # Tied |d| with +d vs -d for largest tie-breaker (w=1000, c1=980 d=-20, c2=1020 d=+20)
        _mk_peak("chr2", "+", 990, 1010, 75.0),
        _mk_peak("chr2", "-", 970, 990, 60.0),
        _mk_peak("chr2", "-", 1010, 1030, 60.0),
        # Only negative candidates for closest (-30 vs -5, equal val tie)
        _mk_peak("chr2", "+", 1990, 2010, 40.0),
        _mk_peak("chr2", "-", 1960, 1980, 90.0),
        _mk_peak("chr2", "-", 1985, 2005, 30.0),
        # Odd last Crick peak on chr2
        _mk_peak("chr2", "+", 2990, 3010, 25.0),
        _mk_peak("chr2", "-", 3025, 3046, 25.0),
        # chrX: tie in mode distance |d - 35| = 5 (d=30 vs d=40) broken by higher Crick val
        _mk_peak("chrX", "+", 490, 510, 55.0),     # mid=500
        _mk_peak("chrX", "-", 520, 540, 25.0),     # mid=530 (d=+30, |d-35|=5)
        _mk_peak("chrX", "-", 530, 550, 40.0),     # mid=540 (d=+40, |d-35|=5, higher val)
        # chr1: same pair score (95.0) as chr10 to test stable score tie-breaking
        _mk_peak("chr1", "+", 90, 110, 50.0),
        _mk_peak("chr1", "-", 125, 145, 45.0),
        _mk_peak("chr1", "+", 5000, 5020, 12.0),   # orphan Watson
        # chrM: Watson-only chrom (all orphans)
        _mk_peak("chrM", "+", 100, 120, 30.0),
        _mk_peak("chrM", "+", 100, 120, 10.0),     # duplicate orphan coords
        # chrY: Crick-only chrom (all orphans)
        _mk_peak("chrY", "-", 300, 320, 22.0),
    ]


def _write_gff_peaks(path: Path, peaks: list[CalledPeak], *, gz: bool = False) -> None:
    lines = [
        f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\tstddev=1.0"
        for p in peaks
    ]
    text = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("method", ["mode", "closest", "largest", "all"])
@pytest.mark.parametrize("fmt", ["gff", "txt"])
def test_low_memory_parity_methods_and_formats(
    tmp_path: Path, method: str, fmt: str
) -> None:
    gff = tmp_path / "complex.gff"
    _write_gff_peaks(gff, _complex_parity_peaks())

    stats_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"lo_{method}_{fmt}",
        method=method,
        fmt=fmt,
        generate_plots=False,
        low_memory=True,
    )
    stats_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"hi_{method}_{fmt}",
        method=method,
        fmt=fmt,
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(stats_lo, stats_hi)


@pytest.mark.parametrize("sort_chrom", ["asc", "desc", "none"])
@pytest.mark.parametrize("sort_score", ["asc", "desc", "none"])
def test_low_memory_parity_all_sort_combinations(
    tmp_path: Path, sort_chrom: str, sort_score: str
) -> None:
    gff = tmp_path / "sort_parity.gff"
    _write_gff_peaks(gff, _complex_parity_peaks())

    stats_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"lo_{sort_chrom}_{sort_score}",
        method="mode",
        fmt="gff",
        sort_chrom=sort_chrom,
        sort_score=sort_score,
        generate_plots=False,
        low_memory=True,
    )
    stats_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"hi_{sort_chrom}_{sort_score}",
        method="mode",
        fmt="gff",
        sort_chrom=sort_chrom,
        sort_score=sort_score,
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(stats_lo, stats_hi)


@pytest.mark.parametrize("threshold", [0.0, 0.25, 40.0, 10_000.0])
@pytest.mark.parametrize("binsize", [1, 10])
def test_low_memory_parity_thresholds_and_binsize(
    tmp_path: Path, threshold: float, binsize: int
) -> None:
    gff = tmp_path / "thresh_bin.gff"
    _write_gff_peaks(gff, _complex_parity_peaks())

    stats_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"lo_{threshold}_{binsize}",
        method="all",
        threshold=threshold,
        binsize=binsize,
        fmt="txt",
        generate_plots=False,
        low_memory=True,
    )
    stats_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"hi_{threshold}_{binsize}",
        method="all",
        threshold=threshold,
        binsize=binsize,
        fmt="txt",
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(stats_lo, stats_hi)


def test_low_memory_parity_gzip_txt_bed_and_empty_inputs(tmp_path: Path) -> None:
    peaks = _complex_parity_peaks()

    # 1) Gzipped GFF input + gzipped outputs
    gz_in = tmp_path / "sample.multi.gff.gz"
    _write_gff_peaks(gz_in, peaks, gz=True)
    for fmt in ("gff", "txt"):
        st_lo = process_cwpair_file(
            gz_in,
            output_dir=tmp_path / f"gz_lo_{fmt}",
            method="all",
            fmt=fmt,
            gzip_output=True,
            generate_plots=False,
            low_memory=True,
        )
        st_hi = process_cwpair_file(
            gz_in,
            output_dir=tmp_path / f"gz_hi_{fmt}",
            method="all",
            fmt=fmt,
            gzip_output=True,
            generate_plots=False,
            low_memory=False,
        )
        _assert_cwpair_outputs_identical(st_lo, st_hi)

    # 2) Headered & commented 5-col TXT input
    txt_in = tmp_path / "peaks.txt"
    txt_lines = ["# comment", "chrom\tstrand\tstart\tend\tvalue"] + [
        f"{p.chrom}\t{p.strand}\t{p.start}\t{p.end}\t{p.value}" for p in peaks
    ]
    txt_in.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    _assert_cwpair_outputs_identical(
        process_cwpair_file(
            txt_in, output_dir=tmp_path / "txt_lo", method="all", generate_plots=False, low_memory=True
        ),
        process_cwpair_file(
            txt_in, output_dir=tmp_path / "txt_hi", method="all", generate_plots=False, low_memory=False
        ),
    )

    # 3) 6-col BED input with track/browser headers
    bed_in = tmp_path / "peaks.bed"
    bed_lines = ["browser position chr1:1-1000", "track name=test"] + [
        f"{p.chrom}\t{p.start - 1}\t{p.end}\tpeak_{i}\t{p.value}\t{p.strand}"
        for i, p in enumerate(peaks)
    ]
    bed_in.write_text("\n".join(bed_lines) + "\n", encoding="utf-8")
    _assert_cwpair_outputs_identical(
        process_cwpair_file(
            bed_in, output_dir=tmp_path / "bed_lo", method="all", generate_plots=False, low_memory=True
        ),
        process_cwpair_file(
            bed_in, output_dir=tmp_path / "bed_hi", method="all", generate_plots=False, low_memory=False
        ),
    )

    # 4) Empty file and no-pairs-in-window file
    empty_in = tmp_path / "empty.gff"
    empty_in.write_text("# header only\n\n", encoding="utf-8")
    for fmt in ("gff", "txt"):
        _assert_cwpair_outputs_identical(
            process_cwpair_file(
                empty_in,
                output_dir=tmp_path / f"empty_lo_{fmt}",
                method="all",
                fmt=fmt,
                sort_score="desc",
                generate_plots=False,
                low_memory=True,
            ),
            process_cwpair_file(
                empty_in,
                output_dir=tmp_path / f"empty_hi_{fmt}",
                method="all",
                fmt=fmt,
                sort_score="desc",
                generate_plots=False,
                low_memory=False,
            ),
        )

    far_in = tmp_path / "far.gff"
    far_in.write_text(
        "chr1\tgenetrack\t.\t100\t120\t50.0\t+\t.\t.\n"
        "chr1\tgenetrack\t.\t9000\t9020\t45.0\t-\t.\t.\n",
        encoding="utf-8",
    )
    _assert_cwpair_outputs_identical(
        process_cwpair_file(
            far_in, output_dir=tmp_path / "far_lo", method="all", generate_plots=False, low_memory=True
        ),
        process_cwpair_file(
            far_in, output_dir=tmp_path / "far_hi", method="all", generate_plots=False, low_memory=False
        ),
    )


def test_low_memory_numpy_fallback_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure-NumPy/Python fallback (without Numba) must match pair_peaks identically."""
    gff = tmp_path / "fallback.gff"
    _write_gff_peaks(gff, _complex_parity_peaks())

    stats_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / "fb_hi",
        method="all",
        binsize=10,
        sort_chrom="desc",
        sort_score="desc",
        generate_plots=False,
        low_memory=False,
    )

    monkeypatch.setattr(cwpair_mod, "_HAS_NUMBA", False)
    stats_fb = process_cwpair_file(
        gff,
        output_dir=tmp_path / "fb_lo",
        method="all",
        binsize=10,
        sort_chrom="desc",
        sort_score="desc",
        generate_plots=False,
        low_memory=True,
    )
    _assert_cwpair_outputs_identical(stats_fb, stats_hi)


def test_low_memory_500000_peaks_speed_and_ram(tmp_path: Path) -> None:
    """500,000 peaks must run in < 2.0s and low RAM with low_memory=True."""
    # Warm up JIT kernels on a tiny 2-peak file so timing reflects runtime, not cold compile
    warmup_gff = tmp_path / "warmup.gff"
    warmup_gff.write_text(
        "chr1\tgenetrack\t.\t90\t110\t50.0\t+\t.\t.\n"
        "chr1\tgenetrack\t.\t125\t145\t45.0\t-\t.\t.\n",
        encoding="utf-8",
    )
    process_cwpair_file(
        warmup_gff,
        output_dir=tmp_path / "warmup_out",
        method="mode",
        generate_plots=False,
        low_memory=True,
    )

    # Generate 500,000 peaks: 10 chromosomes x 25,000 Watson + 25,000 Crick
    big_gff = tmp_path / "peaks_500k.gff"
    with open(big_gff, "w", encoding="utf-8") as fh:
        for c_idx in range(1, 11):
            chrom = f"chr{c_idx}"
            chunk: list[str] = []
            for i in range(25_000):
                base = (i + 1) * 200
                val = float((i % 100) + 10)
                chunk.append(
                    f"{chrom}\tgenetrack\t.\t{base - 10}\t{base + 10}\t{val}\t+\t.\t.\n"
                    f"{chrom}\tgenetrack\t.\t{base + 25}\t{base + 45}\t{val}\t-\t.\t.\n"
                )
                if len(chunk) >= 5000:
                    fh.write("".join(chunk))
                    chunk.clear()
            if chunk:
                fh.write("".join(chunk))

    out_dir = tmp_path / "out_500k"
    gc.collect()
    # 1) Measure wall-clock runtime without tracemalloc instrumentation overhead
    t0 = time.perf_counter()
    stats = process_cwpair_file(
        big_gff,
        output_dir=out_dir,
        method="mode",
        up_distance=50,
        down_distance=100,
        generate_plots=False,
        low_memory=True,
    )
    elapsed = time.perf_counter() - t0

    assert len(stats) == 1
    st = stats[0]
    assert st["num_pairs"] == 250_000
    assert st["paired"] == 500_000
    assert st["orphans"] == 0
    assert st["preview_mode"] == 35
    assert st["final_mode"] == 35
    assert Path(st["summary_file"]).exists()
    assert Path(st["detail_file"]).exists()
    assert Path(st["orphan_file"]).exists()
    assert (out_dir / "statistics.txt").exists()
    assert elapsed < 2.0, f"500,000 peaks took {elapsed:.3f}s (expected < 2.0s)"

    # 2) Measure peak traced RAM on the full 500,000-peak dataset
    gc.collect()
    tracemalloc.start()
    try:
        stats_mem = process_cwpair_file(
            big_gff,
            output_dir=tmp_path / "out_500k_mem",
            method="mode",
            up_distance=50,
            down_distance=100,
            generate_plots=False,
            low_memory=True,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert stats_mem[0]["num_pairs"] == 250_000
    peak_mb = peak_bytes / (1024 * 1024)
    assert peak_mb < 60.0, f"500,000 peaks peaked at {peak_mb:.1f} MiB traced RAM (expected < 60 MiB)"


# ---------------------------------------------------------------------------
# 10. Summit index= Preservation, 0-Length BED, and Strict GFF3
# ---------------------------------------------------------------------------


def test_gff_index_summit_preservation_asymmetric_clamped_and_legacy_odd(tmp_path: Path) -> None:
    """GFF index= preserves exact summits for asymmetric -u/-d and start=1 clamped peaks,
    while legacy odd-width GFFs without index= retain 100% legacy center2 parity.
    """
    # 1) Asymmetric -u 5 -d 25 peaks WITH index= (zero -(d-u) shift!)
    #    Watson summit 1000 -> [995, 1025] (geometric midpoint would be 1010)
    #    Crick summit 1035  -> [1010, 1040] (geometric midpoint would be 1025; dist would shift 35 -> 15!)
    #    Plus start=1 clamped peak: Watson summit 3 -> [1, 13] (geometric midpoint would be 7),
    #    Crick summit 38 -> [28, 48].
    asym_gff = tmp_path / "asym_index.gff"
    asym_gff.write_text(
        "chr1\tgenetrack\t.\t995\t1025\t50.0\t+\t.\tstddev=1.2;height=12.0;index=1000\n"
        "chr1\tgenetrack\t.\t1010\t1040\t45.0\t-\t.\tstddev=1.1;height=11.0;index=1035\n"
        "chr1\tgenetrack\t.\t1\t13\t60.0\t+\t.\tstddev=0.8;index=3\n"
        "chr1\tgenetrack\t.\t28\t48\t55.0\t-\t.\tstddev=0.9;index=38\n",
        encoding="utf-8",
    )

    peaks = parse_peak_file(asym_gff)
    assert len(peaks) == 4
    assert peaks[0].explicit_index is True
    assert peaks[0].index == 1000
    assert peaks[0].midpoint == 1000
    assert peaks[0].center2 == 2000
    assert peaks[1].midpoint == 1035
    assert peaks[1].center2 == 2070
    assert peaks[2].midpoint == 3
    assert peaks[2].center2 == 6
    assert peaks[3].midpoint == 38
    assert peaks[3].center2 == 76

    res = pair_peaks(peaks, method="mode", up_distance=50, down_distance=100, legacy=True)
    assert res.preview_mode == 35
    assert res.final_mode == 35
    assert len(res.pairs) == 2
    by_mid = {p.watson.index: p for p in res.pairs}
    # Asymmetric pair: cw_distance == 35 (ZERO shift), midpoint == (2000 + 2070) // 4 == 1017
    assert by_mid[1000].cw_distance == 35
    assert by_mid[1000].midpoint == 1017
    # Clamped pair: cw_distance == 35 (ZERO shift), midpoint == (6 + 76) // 4 == 20
    assert by_mid[3].cw_distance == 35
    assert by_mid[3].midpoint == 20

    # Verify low_memory=True and low_memory=False produce byte-identical outputs
    for method in ("mode", "closest", "largest", "optimal"):
        st_lo = process_cwpair_file(
            asym_gff,
            output_dir=tmp_path / f"asym_lo_{method}",
            method=method,
            generate_plots=False,
            low_memory=True,
        )
        st_hi = process_cwpair_file(
            asym_gff,
            output_dir=tmp_path / f"asym_hi_{method}",
            method=method,
            generate_plots=False,
            low_memory=False,
        )
        _assert_cwpair_outputs_identical(st_lo, st_hi)
        assert st_lo[0]["preview_mode"] == 35
        assert st_lo[0]["final_mode"] == 35

    # 2) Legacy odd-width GFF WITHOUT index=: 100..121 and 135..156 -> midpoint must stay 128
    legacy_gff = tmp_path / "legacy_odd.gff"
    legacy_gff.write_text(
        "chr1\tgenetrack\t.\t100\t121\t30.0\t+\t.\tstddev=1.0\n"
        "chr1\tgenetrack\t.\t135\t156\t25.0\t-\t.\tstddev=1.0\n",
        encoding="utf-8",
    )
    leg_peaks = parse_peak_file(legacy_gff)
    assert leg_peaks[0].explicit_index is False
    assert leg_peaks[0].center2 == 221
    assert leg_peaks[1].center2 == 291
    res_leg = pair_peaks(leg_peaks, method="mode")
    assert res_leg.pairs[0].cw_distance == 35
    assert res_leg.pairs[0].midpoint == 128

    _assert_cwpair_outputs_identical(
        process_cwpair_file(
            legacy_gff, output_dir=tmp_path / "leg_lo", generate_plots=False, low_memory=True
        ),
        process_cwpair_file(
            legacy_gff, output_dir=tmp_path / "leg_hi", generate_plots=False, low_memory=False
        ),
    )


def test_zero_length_bed_parsing_and_low_memory_parity(tmp_path: Path) -> None:
    """0-length BED records (end1 <= start0) convert cleanly to 1-based [start0+1, start0+1]."""
    bed = tmp_path / "zero_len.bed"
    bed.write_text(
        "chr1\t99\t99\tpeak_w\t50.0\t+\n"
        "chr1\t134\t134\tpeak_c\t45.0\t-\n"
        "chr2\t499\t499\tpeak_w2\t30.0\t+\n"
        "chr2\t534\t534\tpeak_c2\t25.0\t-\n",
        encoding="utf-8",
    )

    peaks = parse_peak_file(bed)
    assert len(peaks) == 4
    assert (peaks[0].start, peaks[0].end, peaks[0].midpoint, peaks[0].center2) == (100, 100, 100, 200)
    assert (peaks[1].start, peaks[1].end, peaks[1].midpoint, peaks[1].center2) == (135, 135, 135, 270)

    res = pair_peaks(peaks, method="mode", legacy=True)
    assert len(res.pairs) == 2
    assert res.pairs[0].cw_distance == 35
    assert res.pairs[0].midpoint == 117
    assert res.pairs[1].cw_distance == 35
    assert res.pairs[1].midpoint == 517

    _assert_cwpair_outputs_identical(
        process_cwpair_file(
            bed, output_dir=tmp_path / "bed0_lo", method="all", generate_plots=False, low_memory=True
        ),
        process_cwpair_file(
            bed, output_dir=tmp_path / "bed0_hi", method="all", generate_plots=False, low_memory=False
        ),
    )


@pytest.mark.parametrize("sort_score", ["none", "desc"])
def test_strict_gff3_header_and_1bp_closed_coords(tmp_path: Path, sort_score: str) -> None:
    """strict_gff3=True emits ##gff-version 3 header and start == end == midpoint."""
    gff = tmp_path / "strict_in.gff"
    _write_gff_peaks(gff, _toy_strand_peaks())

    st_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"strict_lo_{sort_score}",
        method="mode",
        fmt="gff",
        sort_score=sort_score,
        strict_gff3=True,
        generate_plots=False,
        low_memory=True,
    )
    st_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / f"strict_hi_{sort_score}",
        method="mode",
        fmt="gff",
        sort_score=sort_score,
        strict_gff3=True,
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(st_lo, st_hi)

    lines = Path(st_lo[0]["summary_file"]).read_text(encoding="utf-8").splitlines()
    assert lines[0] == "##gff-version 3"
    assert len(lines) == 6  # 1 header + 5 pairs
    for row_line in lines[1:]:
        cols = row_line.split("\t")
        assert len(cols) == 9
        assert cols[3] == cols[4]  # 1-bp closed GFF3: start == end == midpoint

    # Empty input with strict_gff3=True still writes ##gff-version 3 header identically
    empty_gff = tmp_path / "empty_strict.gff"
    empty_gff.write_text("# empty\n", encoding="utf-8")
    e_lo = process_cwpair_file(
        empty_gff,
        output_dir=tmp_path / f"estrict_lo_{sort_score}",
        sort_score=sort_score,
        strict_gff3=True,
        generate_plots=False,
        low_memory=True,
    )
    e_hi = process_cwpair_file(
        empty_gff,
        output_dir=tmp_path / f"estrict_hi_{sort_score}",
        sort_score=sort_score,
        strict_gff3=True,
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(e_lo, e_hi)
    assert Path(e_lo[0]["summary_file"]).read_text(encoding="utf-8") == "##gff-version 3\n"


# ---------------------------------------------------------------------------
# 11. Statistical & Algorithmic Upgrades: weighted_mode, unbiased_midpoint, optimal
# ---------------------------------------------------------------------------


def test_weighted_mode_recovers_high_signal_mode_under_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """weighted_mode=True weights preview histogram by min(w, c) so low-count noise
    cannot hijack the true high-signal modal spacing.
    """
    peaks: list[CalledPeak] = []
    # 50 low-count noise pairs at cw_distance = +10 (count=50, total weight=100.0)
    for i in range(50):
        base = (i + 1) * 500
        peaks.append(_mk_peak("chr1", "+", base - 10, base + 10, 2.0))
        peaks.append(_mk_peak("chr1", "-", base, base + 20, 2.0))  # d = +10

    # 10 high-signal true binding pairs at cw_distance = +35 (count=10, total weight=1000.0)
    for i in range(10):
        base = 50_000 + (i + 1) * 500
        peaks.append(_mk_peak("chr1", "+", base - 10, base + 10, 120.0))
        peaks.append(_mk_peak("chr1", "-", base + 25, base + 45, 100.0))  # d = +35, min=100.0

    # Distinguishing locus on chr2 with candidates at d=+10 and d=+35
    peaks.append(_mk_peak("chr2", "+", 990, 1010, 80.0))   # mid=1000
    peaks.append(_mk_peak("chr2", "-", 1000, 1020, 50.0))  # mid=1010 (d=+10)
    peaks.append(_mk_peak("chr2", "-", 1025, 1045, 50.0))  # mid=1035 (d=+35)

    res_unweighted = pair_peaks(peaks, method="mode", weighted_mode=False)
    res_weighted = pair_peaks(peaks, method="mode", weighted_mode=True)

    assert res_unweighted.preview_mode == 10
    assert res_weighted.preview_mode == 35

    chr2_unw = [p for p in res_unweighted.pairs if p.chrom == "chr2"][0]
    chr2_w = [p for p in res_weighted.pairs if p.chrom == "chr2"][0]
    assert chr2_unw.cw_distance == 10
    assert chr2_w.cw_distance == 35

    # Verify parity across low_memory=False, low_memory=True (Numba), and NumPy fallback
    gff = tmp_path / "weighted.gff"
    _write_gff_peaks(gff, peaks)
    for binsize in (1, 10):
        st_hi = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"wm_hi_b{binsize}",
            method="mode",
            binsize=binsize,
            weighted_mode=True,
            generate_plots=False,
            low_memory=False,
        )
        st_lo = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"wm_lo_b{binsize}",
            method="mode",
            binsize=binsize,
            weighted_mode=True,
            generate_plots=False,
            low_memory=True,
        )
        _assert_cwpair_outputs_identical(st_lo, st_hi)
        assert st_lo[0]["preview_mode"] == (35 if binsize == 1 else 35.0)

        monkeypatch.setattr(cwpair_mod, "_HAS_NUMBA", False)
        st_fb = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"wm_fb_b{binsize}",
            method="mode",
            binsize=binsize,
            weighted_mode=True,
            generate_plots=False,
            low_memory=True,
        )
        monkeypatch.undo()
        _assert_cwpair_outputs_identical(st_fb, st_hi)


def test_unbiased_midpoint_round_half_to_even_and_zero_bias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """unbiased_midpoint=True uses exact round-half-to-even of sum_c2 / 4, eliminating
    the -0.5 bp floor bias on odd cw_distance pairs.
    """
    # Explicit remainder checks (r = 0, 1, 2-even-q, 2-odd-q, 3):
    #   1) w=100, c=134 -> sum_c2 = 468 (117.00, r=0) -> 117
    #   2) w=100..121 (c2=221), c=134..154 (c2=288) -> sum_c2 = 509 (127.25, r=1) -> 127
    #   3) w=500, c=533 -> sum_c2 = 2066 (516.50, r=2, q=516 even) -> 516
    #   4) w=1000, c=1035 -> sum_c2 = 4070 (1017.50, r=2, q=1017 odd) -> 1018 (legacy: 1017)
    #   5) w=1500..1521 (c2=3021), c=1535..1555 (c2=3090) -> sum_c2 = 6111 (1527.75, r=3) -> 1528 (legacy: 1527)
    peaks = [
        _mk_peak("chr1", "+", 90, 110, 50.0),      # c2=200
        _mk_peak("chr1", "-", 124, 144, 50.0),     # c2=268 -> 468/4 = 117.00
        _mk_peak("chr2", "+", 100, 121, 50.0),     # c2=221
        _mk_peak("chr2", "-", 134, 154, 50.0),     # c2=288 -> 509/4 = 127.25
        _mk_peak("chr3", "+", 490, 510, 50.0),     # c2=1000
        _mk_peak("chr3", "-", 523, 543, 50.0),     # c2=1066 -> 2066/4 = 516.50 -> 516
        _mk_peak("chr4", "+", 990, 1010, 50.0),    # c2=2000
        _mk_peak("chr4", "-", 1025, 1045, 50.0),   # c2=2070 -> 4070/4 = 1017.50 -> 1018
        _mk_peak("chr5", "+", 1500, 1521, 50.0),   # c2=3021
        _mk_peak("chr5", "-", 1535, 1555, 50.0),   # c2=3090 -> 6111/4 = 1527.75 -> 1528
    ]
    res_legacy = pair_peaks(peaks, method="closest", unbiased_midpoint=False)
    res_unbiased = pair_peaks(peaks, method="closest", unbiased_midpoint=True)

    mids_legacy = {p.chrom: p.midpoint for p in res_legacy.pairs}
    mids_unbiased = {p.chrom: p.midpoint for p in res_unbiased.pairs}
    assert mids_legacy == {"chr1": 117, "chr2": 127, "chr3": 516, "chr4": 1017, "chr5": 1527}
    assert mids_unbiased == {"chr1": 117, "chr2": 127, "chr3": 516, "chr4": 1018, "chr5": 1528}

    # Zero mean bias over 100 consecutive odd-distance (d = +35) pairs
    run_peaks: list[CalledPeak] = []
    for i in range(100):
        w = 1000 + i * 201  # alternates even and odd w -> alternates even and odd q!
        c = w + 35
        run_peaks.append(_mk_peak("chr1", "+", w - 5, w + 5, 40.0))
        run_peaks.append(_mk_peak("chr1", "-", c - 5, c + 5, 40.0))

    r_floor = pair_peaks(run_peaks, method="mode", unbiased_midpoint=False)
    r_even = pair_peaks(run_peaks, method="mode", unbiased_midpoint=True)
    mean_bias_floor = sum(p.midpoint - (p.watson.midpoint + p.crick.midpoint) / 2.0 for p in r_floor.pairs) / len(r_floor.pairs)
    mean_bias_even = sum(p.midpoint - (p.watson.midpoint + p.crick.midpoint) / 2.0 for p in r_even.pairs) / len(r_even.pairs)
    assert mean_bias_floor == pytest.approx(-0.5)
    assert mean_bias_even == pytest.approx(0.0)

    # Low-memory parity (Numba + NumPy fallback) for all methods
    gff = tmp_path / "unbiased.gff"
    _write_gff_peaks(gff, peaks)
    for method in ("mode", "closest", "largest", "optimal"):
        st_hi = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"ub_hi_{method}",
            method=method,
            unbiased_midpoint=True,
            generate_plots=False,
            low_memory=False,
        )
        st_lo = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"ub_lo_{method}",
            method=method,
            unbiased_midpoint=True,
            generate_plots=False,
            low_memory=True,
        )
        _assert_cwpair_outputs_identical(st_lo, st_hi)

        monkeypatch.setattr(cwpair_mod, "_HAS_NUMBA", False)
        st_fb = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"ub_fb_{method}",
            method=method,
            unbiased_midpoint=True,
            generate_plots=False,
            low_memory=True,
        )
        monkeypatch.undo()
        _assert_cwpair_outputs_identical(st_fb, st_hi)


def test_optimal_method_eliminates_greedy_partner_stealing() -> None:
    """method='optimal' resolves both cardinality and total-error greedy partner-stealing."""
    # Case 1: Cardinality stealing (u=10, d=50, mode=+35).
    # Background anchors set preview_mode = +35.
    # At chr2:
    #   W1=100 (val=100, stronger), W2=120 (val=50, weaker)
    #   C2=105 (val=50): valid ONLY for W1 (d=+5), invalid for W2 (d=-15 < -10)
    #   C1=135 (val=50): valid for BOTH W1 (d=+35) and W2 (d=+15)
    # Greedy 'mode' lets W1 steal C1 -> only 1 pair on chr2 (2 orphans).
    # 'optimal' pairs (W1, C2) and (W2, C1) -> 2 pairs on chr2 (0 orphans)!
    anchors = []
    for i in range(5):
        base = (i + 1) * 500
        anchors.append(_mk_peak("chr1", "+", base - 5, base + 5, 50.0))
        anchors.append(_mk_peak("chr1", "-", base + 30, base + 40, 50.0))  # d=+35

    peaks_card = anchors + [
        _mk_peak("chr2", "+", 95, 105, 100.0),   # W1=100
        _mk_peak("chr2", "+", 115, 125, 50.0),  # W2=120
        _mk_peak("chr2", "-", 100, 110, 50.0),  # C2=105
        _mk_peak("chr2", "-", 130, 140, 50.0),  # C1=135
    ]
    res_greedy = pair_peaks(peaks_card, method="mode", up_distance=10, down_distance=50)
    res_opt = pair_peaks(peaks_card, method="optimal", up_distance=10, down_distance=50)

    chr2_greedy = [p for p in res_greedy.pairs if p.chrom == "chr2"]
    chr2_opt = [p for p in res_opt.pairs if p.chrom == "chr2"]
    assert len(chr2_greedy) == 1
    assert len([o for o in res_greedy.orphans if o.chrom == "chr2"]) == 2
    assert len(chr2_opt) == 2
    assert len([o for o in res_opt.orphans if o.chrom == "chr2"]) == 0
    assert {(p.watson.midpoint, p.crick.midpoint) for p in chr2_opt} == {(100, 105), (120, 135)}

    # Case 2: Total distance-error stealing (u=50, d=100, mode=+35).
    # W1=100 (val=100), W2=130 (val=50), C1=136 (val=50), C2=128 (val=50)
    # Greedy: (W1, C1) d=36 err=1 + (W2, C2) d=-2 err=37 -> total err = 38.
    # Optimal: (W1, C2) d=28 err=7 + (W2, C1) d=6 err=29 -> total err = 36!
    peaks_err = anchors + [
        _mk_peak("chr2", "+", 95, 105, 100.0),   # W1=100
        _mk_peak("chr2", "+", 125, 135, 50.0),  # W2=130
        _mk_peak("chr2", "-", 123, 133, 50.0),  # C2=128
        _mk_peak("chr2", "-", 131, 141, 50.0),  # C1=136
    ]
    res_g_err = pair_peaks(peaks_err, method="mode", up_distance=50, down_distance=100)
    res_o_err = pair_peaks(peaks_err, method="optimal", up_distance=50, down_distance=100)
    chr2_g_err = [p for p in res_g_err.pairs if p.chrom == "chr2"]
    chr2_o_err = [p for p in res_o_err.pairs if p.chrom == "chr2"]
    assert sum(abs(p.cw_distance - 35) for p in chr2_g_err) == 38
    assert sum(abs(p.cw_distance - 35) for p in chr2_o_err) == 36
    assert {(p.watson.midpoint, p.crick.midpoint) for p in chr2_o_err} == {(100, 128), (130, 136)}


def test_optimal_method_exact_reverse_complement_invariance_and_parity(tmp_path: Path) -> None:
    """method='optimal' + unbiased_midpoint=True is 100% invariant under reverse-complementing
    a chromosome, and maintains 100% parity between low_memory=True and low_memory=False.
    """
    chrom_len = 10_001  # L + 1 = 10_002 (even) -> half-to-even midpoint is strictly exact under x -> L+1-x

    def _revcomp_peak(p: CalledPeak) -> CalledPeak:
        new_strand = "-" if p.strand == "+" else "+"
        new_start = chrom_len + 1 - p.end
        new_end = chrom_len + 1 - p.start
        new_index = chrom_len + 1 - p.index
        return CalledPeak(
            chrom=p.chrom,
            strand=new_strand,
            index=new_index,
            start=new_start,
            end=new_end,
            value=p.value,
            explicit_index=p.explicit_index,
        )

    peaks: list[CalledPeak] = [
        # Leading orphan Crick & orphan Watson
        _mk_peak("chr1", "-", 45, 55, 12.0),
        _mk_peak("chr1", "+", 295, 305, 14.0),
        # Clean 1x1 anchor pairs at d = +35 (odd distance!) and d = +36 (even distance)
        _mk_peak("chr1", "+", 995, 1005, 80.0),
        _mk_peak("chr1", "-", 1030, 1040, 75.0),  # d=+35
        _mk_peak("chr1", "+", 1495, 1505, 82.0),
        _mk_peak("chr1", "-", 1530, 1540, 78.0),  # d=+35
        _mk_peak("chr1", "+", 1995, 2005, 84.0),
        _mk_peak("chr1", "-", 2030, 2040, 76.0),  # d=+35
        _mk_peak("chr1", "+", 2495, 2505, 60.0),
        _mk_peak("chr1", "-", 2531, 2541, 62.0),  # d=+36
        # 1x3 component (including exact error & value tie broken symmetrically by d)
        _mk_peak("chr1", "+", 3495, 3505, 70.0),  # W=3500
        _mk_peak("chr1", "-", 3525, 3535, 40.0),  # C=3530 (d=30, err=5)
        _mk_peak("chr1", "-", 3535, 3545, 40.0),  # C=3540 (d=40, err=5, tie!)
        _mk_peak("chr1", "-", 3565, 3575, 90.0),  # C=3570 (d=70, err=35)
        # 3x1 component
        _mk_peak("chr1", "+", 4465, 4475, 95.0),  # W=4470 (d=65)
        _mk_peak("chr1", "+", 4495, 4505, 50.0),  # W=4500 (d=35, err=0)
        _mk_peak("chr1", "+", 4510, 4520, 85.0),  # W=4515 (d=20, err=15)
        _mk_peak("chr1", "-", 4530, 4540, 65.0),  # C=4535
        # Dense 3x2 asymmetric cluster (breaks greedy revcomp symmetry, invariant under optimal!)
        _mk_peak("chr1", "+", 5995, 6005, 110.0),  # W=6000
        _mk_peak("chr1", "+", 6015, 6025, 45.0),   # W=6020
        _mk_peak("chr1", "+", 6045, 6055, 30.0),   # W=6050
        _mk_peak("chr1", "-", 6030, 6040, 55.0),   # C=6035
        _mk_peak("chr1", "-", 6053, 6063, 95.0),   # C=6058
        # Dense 2x3 asymmetric cluster
        _mk_peak("chr1", "+", 7495, 7505, 90.0),   # W=7500
        _mk_peak("chr1", "+", 7520, 7530, 60.0),   # W=7525
        _mk_peak("chr1", "-", 7523, 7533, 50.0),   # C=7528
        _mk_peak("chr1", "-", 7536, 7546, 85.0),   # C=7541
        _mk_peak("chr1", "-", 7557, 7567, 70.0),   # C=7562
        # Trailing orphan Watson
        _mk_peak("chr1", "+", 9500, 9510, 19.0),
    ]
    rev_peaks = [_revcomp_peak(p) for p in peaks]

    res_fwd = pair_peaks(
        peaks,
        method="optimal",
        up_distance=50,
        down_distance=100,
        weighted_mode=True,
        unbiased_midpoint=True,
    )
    res_rev = pair_peaks(
        rev_peaks,
        method="optimal",
        up_distance=50,
        down_distance=100,
        weighted_mode=True,
        unbiased_midpoint=True,
    )

    assert res_fwd.preview_mode == res_rev.preview_mode == 35
    assert res_fwd.final_mode == res_rev.final_mode
    assert len(res_fwd.pairs) == len(res_rev.pairs)
    assert len(res_fwd.orphans) == len(res_rev.orphans)

    fwd_sig = sorted((p.midpoint, p.cw_distance, p.value) for p in res_fwd.pairs)
    rev_sig_mapped = sorted(
        (chrom_len + 1 - p.midpoint, p.cw_distance, p.value) for p in res_rev.pairs
    )
    assert fwd_sig == rev_sig_mapped

    fwd_edges = sorted((p.watson.midpoint, p.crick.midpoint) for p in res_fwd.pairs)
    rev_edges_mapped = sorted(
        (chrom_len + 1 - p.crick.midpoint, chrom_len + 1 - p.watson.midpoint)
        for p in res_rev.pairs
    )
    assert fwd_edges == rev_edges_mapped

    fwd_orphans = sorted((o.strand, o.midpoint, o.value) for o in res_fwd.orphans)
    rev_orphans_mapped = sorted(
        (("-" if o.strand == "+" else "+"), chrom_len + 1 - o.midpoint, o.value)
        for o in res_rev.orphans
    )
    assert fwd_orphans == rev_orphans_mapped

    # Verify 100% low_memory=True vs low_memory=False parity for method="optimal"
    gff = tmp_path / "optimal_parity.gff"
    _write_gff_peaks(gff, peaks)
    for fmt in ("gff", "txt"):
        for sort_score in ("none", "desc"):
            st_lo = process_cwpair_file(
                gff,
                output_dir=tmp_path / f"opt_lo_{fmt}_{sort_score}",
                method="optimal",
                fmt=fmt,
                sort_score=sort_score,
                strict_gff3=(fmt == "gff"),
                weighted_mode=True,
                unbiased_midpoint=True,
                generate_plots=False,
                low_memory=True,
            )
            st_hi = process_cwpair_file(
                gff,
                output_dir=tmp_path / f"opt_hi_{fmt}_{sort_score}",
                method="optimal",
                fmt=fmt,
                sort_score=sort_score,
                strict_gff3=(fmt == "gff"),
                weighted_mode=True,
                unbiased_midpoint=True,
                generate_plots=False,
                low_memory=False,
            )
            _assert_cwpair_outputs_identical(st_lo, st_hi)


def test_optimal_method_l1_degenerate_and_tie_rc_invariance(tmp_path: Path) -> None:
    """method='optimal' breaks L1-degenerate >=2x2 crossing, balance, and signed-d ties RC-invariantly."""
    chrom_len = 20_001  # L + 1 even -> exact round-half-to-even midpoint under RC

    def _revcomp_peak(p: CalledPeak) -> CalledPeak:
        return CalledPeak(
            chrom=p.chrom,
            strand="-" if p.strand == "+" else "+",
            index=chrom_len + 1 - p.index,
            start=chrom_len + 1 - p.end,
            end=chrom_len + 1 - p.start,
            value=p.value,
            explicit_index=p.explicit_index,
        )

    # Anchors to lock preview_mode = 25
    peaks: list[CalledPeak] = []
    for i in range(8):
        base = 500 + i * 500
        peaks.append(_mk_peak("chr1", "+", base - 5, base + 5, 50.0))
        peaks.append(_mk_peak("chr1", "-", base + 20, base + 30, 50.0))  # d=+25

    # 1) L1-degenerate 2x2 component (modeled directly on Reb1 12141 chr1):
    #    W = (5016, 5039), C = (5065, 5083), target = 25:
    #    - Non-crossing (5016, 5065) d=49 err=24 + (5039, 5083) d=44 err=19 -> L1=43, L2=937
    #    - Crossing     (5016, 5083) d=67 err=42 + (5039, 5065) d=26 err=1  -> L1=43, L2=1765
    #    Strictly convex L2 tier uniquely selects non-crossing {(5016, 5065), (5039, 5083)}.
    peaks.extend(
        [
            _mk_peak("chr1", "+", 5011, 5021, 18.0),  # W=5016
            _mk_peak("chr1", "+", 5034, 5044, 23.0),  # W=5039
            _mk_peak("chr1", "-", 5060, 5070, 7.0),   # C=5065
            _mk_peak("chr1", "-", 5078, 5088, 6.0),   # C=5083
        ]
    )

    # 2) Equal-value L1-degenerate 2x2 component (both W=2.0, both C=3.0):
    #    W = (7002, 7015), C = (7071, 7088), target = 25 -> all d > 25, L1=92 for both matchings:
    #    - Non-crossing (7002, 7071) d=69 err=44 + (7015, 7088) d=73 err=48 -> L2=4240
    #    - Crossing     (7002, 7088) d=86 err=61 + (7015, 7071) d=56 err=31 -> L2=4682
    peaks.extend(
        [
            _mk_peak("chr1", "+", 6997, 7007, 2.0),  # W=7002
            _mk_peak("chr1", "+", 7010, 7020, 2.0),  # W=7015
            _mk_peak("chr1", "-", 7066, 7076, 3.0),  # C=7071
            _mk_peak("chr1", "-", 7083, 7093, 3.0),  # C=7088
        ]
    )

    # 3) 2x3 component tied on cardinality, L1=10, val_sum=60, AND L2=50,
    #    broken RC-invariantly by strand balance |w_val - c_val| (beats smaller sum_d!):
    #    W = (10000 v=20, 10010 v=10), C = (10020 v=10, 10030 v=20, 10040 v=10)
    #    - {C1, C2}: d=(20, 20) err=(5,5) val=60 L2=50 bal=10+10=20 sum_d=40
    #    - {C2, C3}: d=(30, 30) err=(5,5) val=60 L2=50 bal=0+0=0   sum_d=60 (wins on fwd & RC!)
    #    - {C1, C3}: val=50 < 60
    peaks.extend(
        [
            _mk_peak("chr1", "+", 9995, 10005, 20.0),   # W=10000
            _mk_peak("chr1", "+", 10005, 10015, 10.0),  # W=10010
            _mk_peak("chr1", "-", 10015, 10025, 10.0),  # C=10020
            _mk_peak("chr1", "-", 10025, 10035, 20.0),  # C=10030
            _mk_peak("chr1", "-", 10035, 10045, 10.0),  # C=10040
        ]
    )

    # 4) 2x3 component tied on cardinality, L1, val_sum, L2, AND balance,
    #    broken RC-invariantly by smaller signed d (target=25 -> d=15 beats d=35):
    #    W = (14000 v=10, 14010 v=10), C = (14015 v=10, 14025 v=10, 14045 v=10)
    #    - (14000,14015) d=15 err=10 + (14010,14025) d=15 err=10 -> L1=20, L2=200, sum_d=30
    #    - (14000,14025) d=25 err=0  + (14010,14045) d=35 err=10 -> wait make symmetric around 25:
    #    Use W=(14000, 14020) v=10, C=(14015, 14035, 14055) v=10:
    #    - {C1, C2}: (14000,14015) d=15 err=10 + (14020,14035) d=15 err=10 -> L1=20, L2=200, sum_d=30
    #    - {C2, C3}: (14000,14035) d=35 err=10 + (14020,14055) d=35 err=10 -> L1=20, L2=200, sum_d=70
    peaks.extend(
        [
            _mk_peak("chr1", "+", 13995, 14005, 10.0),  # W=14000
            _mk_peak("chr1", "+", 14015, 14025, 10.0),  # W=14020
            _mk_peak("chr1", "-", 14010, 14020, 10.0),  # C=14015
            _mk_peak("chr1", "-", 14030, 14040, 10.0),  # C=14035
            _mk_peak("chr1", "-", 14050, 14060, 10.0),  # C=14055
        ]
    )

    rev_peaks = [_revcomp_peak(p) for p in peaks]
    res_f = pair_peaks(
        peaks, method="optimal", up_distance=50, down_distance=100, unbiased_midpoint=True
    )
    res_r = pair_peaks(
        rev_peaks, method="optimal", up_distance=50, down_distance=100, unbiased_midpoint=True
    )

    assert res_f.preview_mode == res_r.preview_mode == 25
    assert res_f.final_mode == res_r.final_mode

    edges_f = {(p.watson.midpoint, p.crick.midpoint) for p in res_f.pairs}
    edges_r_mapped = {
        (chrom_len + 1 - p.crick.midpoint, chrom_len + 1 - p.watson.midpoint)
        for p in res_r.pairs
    }
    assert edges_f == edges_r_mapped

    # Verify exact expected non-crossing / balanced / smaller-d selections
    assert {(5016, 5065), (5039, 5083)}.issubset(edges_f)
    assert {(7002, 7071), (7015, 7088)}.issubset(edges_f)
    assert {(10000, 10030), (10010, 10040)}.issubset(edges_f)
    assert {(14000, 14015), (14020, 14035)}.issubset(edges_f)

    sig_f = sorted((p.midpoint, p.cw_distance, p.value) for p in res_f.pairs)
    sig_r_mapped = sorted(
        (chrom_len + 1 - p.midpoint, p.cw_distance, p.value) for p in res_r.pairs
    )
    assert sig_f == sig_r_mapped

    # Verify low_memory=True vs low_memory=False byte-identical parity
    gff = tmp_path / "l1_degen.gff"
    _write_gff_peaks(gff, peaks)
    st_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / "degen_lo",
        method="optimal",
        fmt="gff",
        unbiased_midpoint=True,
        generate_plots=False,
        low_memory=True,
    )
    st_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / "degen_hi",
        method="optimal",
        fmt="gff",
        unbiased_midpoint=True,
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(st_lo, st_hi)


# ---------------------------------------------------------------------------
# 12. Modern Defaults, legacy=True Parity, bg= Parsing, and Post-Pairing Filtering
# ---------------------------------------------------------------------------


def test_modern_defaults_and_legacy_flag(tmp_path: Path) -> None:
    """Default pair_peaks/process_cwpair_file uses optimal + weighted_mode + unbiased_midpoint;
    legacy=True reverts cleanly to 2011 defaults (mode, unweighted, floor midpoint).
    """
    peaks: list[CalledPeak] = []
    # 30 low-count noise pairs at cw_distance = +10 (unweighted mode=10, weight=60)
    for i in range(30):
        base = 500 + i * 500
        peaks.append(_mk_peak("chr1", "+", base - 10, base + 10, 2.0))
        peaks.append(_mk_peak("chr1", "-", base, base + 20, 2.0))  # d = +10

    # 8 high-signal anchor pairs at cw_distance = +35 (weighted mode=35, weight=800)
    # First pair at W=20_000, C=20_035 -> sum_c2 = 80_070 -> /4 = 20017.5 -> 20018 (unbiased) vs 20017 (legacy)
    for i in range(8):
        base = 20_000 + i * 500
        peaks.append(_mk_peak("chr1", "+", base - 10, base + 10, 100.0))
        peaks.append(_mk_peak("chr1", "-", base + 25, base + 45, 100.0))  # d = +35

    # Cardinality-stealing locus on chr2 (u=10, d=50):
    # W1=100 (val=100), W2=120 (val=50), C2=105 (val=50, only valid for W1), C1=135 (val=50, valid for both)
    peaks.extend(
        [
            _mk_peak("chr2", "+", 95, 105, 100.0),   # W1=100
            _mk_peak("chr2", "+", 115, 125, 50.0),  # W2=120
            _mk_peak("chr2", "-", 100, 110, 50.0),  # C2=105
            _mk_peak("chr2", "-", 130, 140, 50.0),  # C1=135
        ]
    )

    # 1) Modern defaults (no method/weighted_mode/unbiased_midpoint kwargs!)
    res_modern = pair_peaks(peaks, up_distance=10, down_distance=50)
    assert res_modern.method == "optimal"
    assert res_modern.preview_mode == 35  # weighted_mode=True
    anchor_modern = [p for p in res_modern.pairs if p.chrom == "chr1" and p.watson.midpoint == 20_000][0]
    assert anchor_modern.midpoint == 20_018  # unbiased_midpoint=True (round half-to-even)
    chr2_modern = [p for p in res_modern.pairs if p.chrom == "chr2"]
    assert len(chr2_modern) == 2  # optimal avoids greedy stealing
    assert {(p.watson.midpoint, p.crick.midpoint) for p in chr2_modern} == {(100, 105), (120, 135)}

    # 2) legacy=True reverts to mode + unweighted + floor midpoint
    res_legacy = pair_peaks(peaks, up_distance=10, down_distance=50, legacy=True)
    assert res_legacy.method == "mode"
    assert res_legacy.preview_mode == 10  # weighted_mode=False
    anchor_legacy = [p for p in res_legacy.pairs if p.chrom == "chr1" and p.watson.midpoint == 20_000][0]
    assert anchor_legacy.midpoint == 20_017  # unbiased_midpoint=False (floor)

    # 3) Explicit overrides are honored under both legacy=False and legacy=True
    res_override_modern = pair_peaks(
        peaks,
        method="closest",
        up_distance=10,
        down_distance=50,
        weighted_mode=False,
        unbiased_midpoint=False,
    )
    assert res_override_modern.method == "closest"
    assert res_override_modern.preview_mode == 10
    anchor_ov = [p for p in res_override_modern.pairs if p.chrom == "chr1" and p.watson.midpoint == 20_000][0]
    assert anchor_ov.midpoint == 20_017

    res_override_legacy = pair_peaks(
        peaks,
        method="optimal",
        up_distance=10,
        down_distance=50,
        weighted_mode=True,
        unbiased_midpoint=True,
        legacy=True,
    )
    assert res_override_legacy.method == "optimal"
    assert res_override_legacy.preview_mode == 35
    assert [p.midpoint for p in res_override_legacy.pairs] == [p.midpoint for p in res_modern.pairs]

    # 4) process_cwpair_file default output dir & low_memory parity for modern vs legacy
    gff = tmp_path / "defaults.gff"
    _write_gff_peaks(gff, peaks)
    st_mod_lo = process_cwpair_file(
        gff, up_distance=10, down_distance=50, generate_plots=False, low_memory=True
    )
    assert Path(st_mod_lo[0]["output_dir"]).name == "cwpair_output_optimal_f0u10d50b1"
    st_mod_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / "mod_hi",
        up_distance=10,
        down_distance=50,
        generate_plots=False,
        low_memory=False,
    )
    st_mod_lo2 = process_cwpair_file(
        gff,
        output_dir=tmp_path / "mod_lo",
        up_distance=10,
        down_distance=50,
        generate_plots=False,
        low_memory=True,
    )
    _assert_cwpair_outputs_identical(st_mod_lo2, st_mod_hi)

    st_leg_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / "leg_lo",
        up_distance=10,
        down_distance=50,
        generate_plots=False,
        low_memory=True,
        legacy=True,
    )
    st_leg_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / "leg_hi",
        up_distance=10,
        down_distance=50,
        generate_plots=False,
        low_memory=False,
        legacy=True,
    )
    _assert_cwpair_outputs_identical(st_leg_lo, st_leg_hi)
    assert st_leg_lo[0]["method"] == "mode"
    assert st_leg_lo[0]["preview_mode"] == 10


def test_gff_bg_parsing_and_compact_preservation(tmp_path: Path) -> None:
    """Optional bg=<float> in GFF column 9 parses into CalledPeak.local_bg and
    is preserved through compact columnar loading and threshold filtering.
    """
    gff = tmp_path / "with_bg.gff"
    gff.write_text(
        "chr1\tgenetrack\t.\t90\t110\t50.0\t+\t.\tstddev=1.1;height=9.2;index=100;bg=0.5000\n"
        "chr1\tgenetrack\t.\t125\t145\t40.0\t-\t.\tstddev=1.0;index=135;BG=0.75\n"
        "chr1\tgenetrack\t.\t490\t510\t10.0\t+\t.\tstddev=0.5\n"
        "chr1\tgenetrack\t.\t525\t545\t12.0\t-\t.\tbg=1.25;stddev=0.6\n",
        encoding="utf-8",
    )

    peaks = parse_peak_file(gff)
    assert len(peaks) == 4
    assert peaks[0].local_bg == pytest.approx(0.5)
    assert peaks[1].local_bg == pytest.approx(0.75)
    assert peaks[2].local_bg == -1.0
    assert peaks[3].local_bg == pytest.approx(1.25)

    cols, order = cwpair_mod._load_compact_peak_columns(gff)
    assert order == ["chr1"]
    w_s, w_e, w_c2, w_v, w_bg, c_s, c_e, c_c2, c_v, c_bg = cols["chr1"]
    assert w_bg.tolist() == pytest.approx([0.5, -1.0])
    assert c_bg.tolist() == pytest.approx([0.75, 1.25])

    filt, filt_order = cwpair_mod._filter_compact_columns(cols, order, threshold=20.0, perc95=50.0)
    assert filt_order == ["chr1"]
    _, _, _, fw_v, fw_bg, _, _, _, fc_v, fc_bg = filt["chr1"]
    assert fw_v.tolist() == [50.0]
    assert fw_bg.tolist() == pytest.approx([0.5])
    assert fc_v.tolist() == [40.0]
    assert fc_bg.tolist() == pytest.approx([0.75])


def _mk_bg_peak(
    chrom: str,
    strand: str,
    mid: int,
    value: float,
    local_bg: float = -1.0,
    half_width: int = 10,
) -> CalledPeak:
    return CalledPeak(
        chrom=chrom,
        strand=strand,
        index=mid,
        start=max(1, mid - half_width),
        end=mid + half_width,
        value=value,
        explicit_index=True,
        local_bg=local_bg,
    )


def _write_gff_with_bg(path: Path, peaks: list[CalledPeak]) -> None:
    lines = []
    for p in peaks:
        attr = f"stddev=1.0;index={p.index}"
        if p.local_bg >= 0.0:
            attr += f";bg={p.local_bg:.6f}"
        lines.append(
            f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{p.value}\t{p.strand}\t.\t{attr}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cross_strand_imbalance_rescue_post_pairing_filtering(tmp_path: Path) -> None:
    """Strongly imbalanced (45 +, 2 -) pair amidst 30 (2 +, 2 -) noise pairs:
    pre-pairing threshold=5 destroys it, whereas post-pairing pair_threshold=10
    AND post-pairing max_qvalue=0.01 both recover it while eliminating all noise pairs.
    """
    peaks: list[CalledPeak] = [
        # True strongly imbalanced pair at distance 35 bp on chr1
        _mk_bg_peak("chr1", "+", 5000, 45.0, local_bg=0.5),
        _mk_bg_peak("chr1", "-", 5035, 2.0, local_bg=0.5),
    ]
    # 30 random (2 +, 2 -) noise pairs across chr1 and chr2 at varied distances
    noise_offsets = [10, 12, 15, 18, 20, 22, 25, 28, 30, 40, 42, 45, 50, 55, 60]
    for i in range(30):
        chrom = "chr1" if i < 15 else "chr2"
        base = 10_000 + (i + 1) * 400
        d = noise_offsets[i % len(noise_offsets)]
        peaks.append(_mk_bg_peak(chrom, "+", base, 2.0, local_bg=0.5))
        peaks.append(_mk_bg_peak(chrom, "-", base + d, 2.0, local_bg=0.5))

    # 1) Pre-pairing single-strand threshold=5 destroys the (45, 2) pair (Crick 2 <= 5 dropped!)
    res_pre = pair_peaks(peaks, threshold=5.0, up_distance=50, down_distance=100)
    assert len(res_pre.pairs) == 0
    assert len(res_pre.orphans) == 1
    assert res_pre.orphans[0].value == 45.0

    # 2) Permissive Stage-1 + post-pairing absolute pair_threshold=10 recovers (45, 2)
    res_pt = pair_peaks(peaks, threshold=0.0, pair_threshold=10.0, up_distance=50, down_distance=100)
    assert len(res_pt.pairs) == 1
    assert res_pt.pairs[0].watson.value == 45.0
    assert res_pt.pairs[0].crick.value == 2.0
    assert res_pt.pairs[0].value == 47.0
    assert res_pt.pairs[0].cw_distance == 35
    # Sub-threshold rejected pairs are discarded, NOT added to orphans!
    assert res_pt.orphans == []
    assert res_pt.final_dist == {35: 1}
    assert res_pt.final_mode == 35

    # 3) Post-pairing relative pair_threshold=0.5 (with 2 strong pairs so pair_perc95 = 47.0 -> cutoff 23.5)
    rel_peaks = peaks + [
        _mk_bg_peak("chr2", "+", 5000, 45.0, local_bg=0.5),
        _mk_bg_peak("chr2", "-", 5035, 2.0, local_bg=0.5),
    ]
    res_pt_rel = pair_peaks(
        rel_peaks, threshold=0.0, pair_threshold=0.5, up_distance=50, down_distance=100
    )
    assert len(res_pt_rel.pairs) == 2
    assert all(p.value == 47.0 for p in res_pt_rel.pairs)
    assert res_pt_rel.orphans == []
    assert res_pt_rel.final_mode == 35

    # 4) Post-pairing max_qvalue=0.01 recovers (45, 2) while eliminating all 30 (2, 2) noise pairs
    res_q = pair_peaks(peaks, threshold=0.0, max_qvalue=0.01, up_distance=50, down_distance=100)
    assert len(res_q.pairs) == 1
    p_true = res_q.pairs[0]
    assert p_true.value == 47.0
    assert p_true.cw_distance == 35
    assert p_true.neg_log10_pvalue > 50.0
    assert p_true.neg_log10_qvalue > 50.0
    assert res_q.orphans == []
    assert res_q.final_dist == {35: 1}
    assert res_q.final_mode == 35

    # 5) GFF summary formatting: ;pvalue=...;qvalue=... appended ONLY when stats are active
    gff = tmp_path / "imbalance.gff"
    _write_gff_with_bg(gff, peaks)

    st_nostats = process_cwpair_file(
        gff,
        output_dir=tmp_path / "nostats",
        pair_threshold=10.0,
        generate_plots=False,
        low_memory=True,
    )
    nostats_line = Path(st_nostats[0]["summary_file"]).read_text(encoding="utf-8").strip()
    assert nostats_line.split("\t")[8] == "cw_distance=35"

    st_q_lo = process_cwpair_file(
        gff,
        output_dir=tmp_path / "q_lo",
        max_qvalue=0.01,
        generate_plots=False,
        low_memory=True,
    )
    st_q_hi = process_cwpair_file(
        gff,
        output_dir=tmp_path / "q_hi",
        max_qvalue=0.01,
        generate_plots=False,
        low_memory=False,
    )
    _assert_cwpair_outputs_identical(st_q_lo, st_q_hi)
    q_attr = Path(st_q_lo[0]["summary_file"]).read_text(encoding="utf-8").strip().split("\t")[8]
    assert q_attr == (
        f"cw_distance=35;pvalue={p_true.neg_log10_pvalue:.4f};qvalue={p_true.neg_log10_qvalue:.4f}"
    )


def test_fallback_peak_density_background_and_low_memory_parity(tmp_path: Path) -> None:
    """When bg= is absent, multi-scale 1kb/5kb/10kb flanking + chrom baseline estimates
    background cleanly (without self-inflation), and low_memory=True matches low_memory=False
    byte-for-byte across pair_threshold, compute_stats, max_qvalue, sort orders, and formats.
    """
    peaks: list[CalledPeak] = []
    # Dense local noise background on chr1: 40 pairs of (2 +, 2 -) every 200 bp (8 kb span)
    # -> 1 kb flanking window has ~4 pairs (~8 reads / 980 bp * 21 bp ~= 0.17 per strand)
    # -> 5 kb / 10 kb windows include the dense background; plus a true (45 +, 2 -) pair at 4000
    for i in range(40):
        mid = 500 + i * 200
        if mid == 4100:
            continue  # leave clean room for the true imbalanced pair at 4100
        d = 20 if i % 2 == 0 else 45
        peaks.append(_mk_bg_peak("chr1", "+", mid, 2.0, local_bg=-1.0))
        peaks.append(_mk_bg_peak("chr1", "-", mid + d, 2.0, local_bg=-1.0))

    # True strongly imbalanced pair on chr1 (45 +, 2 -) at d=+35 (NO bg=!)
    peaks.append(_mk_bg_peak("chr1", "+", 4100, 45.0, local_bg=-1.0))
    peaks.append(_mk_bg_peak("chr1", "-", 4135, 2.0, local_bg=-1.0))
    # Unpaired orphan on chr1 (must remain an orphan regardless of post-filtering)
    peaks.append(_mk_bg_peak("chr1", "+", 25_000, 12.0, local_bg=-1.0))

    # chr2: 20 noise (2 +, 2 -) pairs + 1 strong (30 +, 30 -) true pair at d=+35 (NO bg=!)
    for i in range(20):
        mid = 1000 + i * 120
        peaks.append(_mk_bg_peak("chr2", "+", mid, 2.0, local_bg=-1.0))
        peaks.append(_mk_bg_peak("chr2", "-", mid + 15, 2.0, local_bg=-1.0))
    peaks.append(_mk_bg_peak("chr2", "+", 15_000, 30.0, local_bg=-1.0))
    peaks.append(_mk_bg_peak("chr2", "-", 15_035, 30.0, local_bg=-1.0))

    # Verify fallback stats on pair_peaks
    res_stats = pair_peaks(peaks, compute_stats=True)
    assert len(res_stats.pairs) == 61
    assert len(res_stats.orphans) == 1
    assert all(p.neg_log10_pvalue >= 0.0 and p.neg_log10_qvalue >= 0.0 for p in res_stats.pairs)

    true_pairs = [p for p in res_stats.pairs if p.value >= 40.0]
    noise_pairs = [p for p in res_stats.pairs if p.value < 10.0]
    assert len(true_pairs) == 2
    assert len(noise_pairs) == 59
    # True pairs have vastly stronger significance than noise pairs (self-reads excluded from flank!)
    assert min(p.neg_log10_qvalue for p in true_pairs) > 40.0
    assert max(p.neg_log10_qvalue for p in noise_pairs) < 4.0

    # Verify max_qvalue filtering cleanly isolates the 2 true pairs and recomputes final_mode=35
    res_q = pair_peaks(peaks, max_qvalue=1e-4)
    assert len(res_q.pairs) == 2
    assert {p.value for p in res_q.pairs} == {47.0, 60.0}
    assert len(res_q.orphans) == 1  # rejected noise pairs NOT added to orphans!
    assert res_q.final_dist == {35: 2}
    assert res_q.final_mode == 35

    # Verify exact byte-for-byte parity between low_memory=True and low_memory=False
    gff = tmp_path / "fallback_bg.gff"
    _write_gff_with_bg(gff, peaks)

    cases: list[dict] = [
        {"pair_threshold": 10.0, "compute_stats": False, "max_qvalue": None, "fmt": "gff", "sort_score": "none", "sort_chrom": "asc"},
        {"pair_threshold": 0.5, "compute_stats": False, "max_qvalue": None, "fmt": "gff", "sort_score": "desc", "sort_chrom": "asc"},
        {"pair_threshold": 1000.0, "compute_stats": True, "max_qvalue": None, "fmt": "gff", "sort_score": "none", "sort_chrom": "asc"},
        {"pair_threshold": 0.0, "compute_stats": True, "max_qvalue": None, "fmt": "gff", "sort_score": "none", "sort_chrom": "desc"},
        {"pair_threshold": 0.0, "compute_stats": True, "max_qvalue": None, "fmt": "gff", "sort_score": "desc", "sort_chrom": "none", "strict_gff3": True},
        {"pair_threshold": 0.0, "compute_stats": False, "max_qvalue": 1e-4, "fmt": "gff", "sort_score": "none", "sort_chrom": "asc"},
        {"pair_threshold": 0.0, "compute_stats": False, "max_qvalue": 1e-4, "fmt": "txt", "sort_score": "asc", "sort_chrom": "asc"},
        {"threshold": 1.0, "pair_threshold": 10.0, "compute_stats": True, "max_qvalue": 1e-4, "fmt": "gff", "sort_score": "desc", "sort_chrom": "asc", "method": "all"},
    ]
    for idx, kwargs in enumerate(cases):
        st_lo = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"par_lo_{idx}",
            generate_plots=False,
            low_memory=True,
            **kwargs,
        )
        st_hi = process_cwpair_file(
            gff,
            output_dir=tmp_path / f"par_hi_{idx}",
            generate_plots=False,
            low_memory=False,
            **kwargs,
        )
        _assert_cwpair_outputs_identical(st_lo, st_hi)




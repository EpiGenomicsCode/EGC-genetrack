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

    res = pair_peaks(peaks, method="mode")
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
    st_rel = process_cwpair_file(in_gff, threshold=0.25, generate_plots=False)
    st_abs = process_cwpair_file(in_gff, threshold=50.0, generate_plots=False)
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

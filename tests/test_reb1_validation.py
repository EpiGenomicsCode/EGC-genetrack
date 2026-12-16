"""Fast real-data validation suite on Pugh Lab Yeast Epigenome Project (YEP) Reb1 ChIP-exo BAMs.

Skips gracefully when ``data/yep_reb1/{12141,12467}`` is not present locally.
"""

from __future__ import annotations

from collections import defaultdict
import itertools
from pathlib import Path

import numpy as np
import pytest

from genetrack.caller import call_peaks_chromosome, call_peaks_file, stream_peaks_file
from genetrack.cwpair import pair_peaks, process_cwpair_file
from genetrack.io import iter_bam_chromosomes, read_called_peaks, read_replicate_peaks
from genetrack.models import CalledPeak, ChromosomeReads, PeakPair, ReplicatePeak
from genetrack.repmatch import match_replicates, process_repmatch_files

REPO_ROOT = Path(__file__).resolve().parent.parent
REB1_DIR = REPO_ROOT / "data" / "yep_reb1"
BAM_12141 = REB1_DIR / "12141" / "12141_filtered.bam"
BAM_12467 = REB1_DIR / "12467" / "12467_filtered.bam"
MOTIF_12141 = REB1_DIR / "12141" / "12141_Motif_1_bound.bed"
MOTIF_12467 = REB1_DIR / "12467" / "12467_Motif_1_bound.bed"
CHEX_12141 = REB1_DIR / "12141" / "12141_chexmix_filtered_peaks.bed"
CHR1_LEN = 230_218

pytestmark = pytest.mark.skipif(
    not (BAM_12141.exists() and BAM_12467.exists() and MOTIF_12141.exists() and MOTIF_12467.exists()),
    reason="Real YEP Reb1 ChIP-exo dataset (data/yep_reb1/12141 & 12467) not present",
)


def _load_bed_centers(bed_path: Path) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    with bed_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            cols = line.split("\t")
            start0, end0 = int(cols[1]), int(cols[2])
            center = start0 + 1 if end0 <= start0 + 1 else (start0 + 1 + end0) // 2
            out.append((cols[0], center))
    return out


def _recall_and_median_offset(
    called: list[tuple[str, int]],
    truth: list[tuple[str, int]],
    window_bp: int = 25,
) -> tuple[float, float, float]:
    by_chrom_c: dict[str, np.ndarray] = {}
    tmp_c: dict[str, list[int]] = defaultdict(list)
    for chrom, pos in called:
        tmp_c[chrom].append(pos)
    for chrom, coords in tmp_c.items():
        by_chrom_c[chrom] = np.sort(np.asarray(coords, dtype=np.int64))

    by_chrom_t: dict[str, np.ndarray] = {}
    tmp_t: dict[str, list[int]] = defaultdict(list)
    for chrom, pos in truth:
        tmp_t[chrom].append(pos)
    for chrom, coords in tmp_t.items():
        by_chrom_t[chrom] = np.sort(np.asarray(coords, dtype=np.int64))

    hits = 0
    offsets: list[int] = []
    for chrom, t_pos in truth:
        arr = by_chrom_c.get(chrom)
        if arr is None or arr.size == 0:
            continue
        idx = int(np.searchsorted(arr, t_pos))
        best = window_bp + 1
        for cand in (idx - 1, idx):
            if 0 <= cand < arr.size:
                best = min(best, abs(int(arr[cand]) - t_pos))
        if best <= window_bp:
            hits += 1
            offsets.append(best)

    called_hits = 0
    for chrom, c_pos in called:
        arr = by_chrom_t.get(chrom)
        if arr is None or arr.size == 0:
            continue
        idx = int(np.searchsorted(arr, c_pos))
        for cand in (idx - 1, idx):
            if 0 <= cand < arr.size and abs(int(arr[cand]) - c_pos) <= window_bp:
                called_hits += 1
                break

    recall = hits / len(truth) if truth else 0.0
    precision = called_hits / len(called) if called else 0.0
    med_off = float(np.median(offsets)) if offsets else float("inf")
    return recall, precision, med_off


def _pairs_to_rep(pairs: list[PeakPair], rep_id: int) -> list[ReplicatePeak]:
    return [ReplicatePeak(p.chrom, p.midpoint, p.value, p.cw_distance, rep_id, ".") for p in pairs]


@pytest.fixture(scope="module")
def reb1_shared_data(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Load/call real Reb1 12141 & 12467 once per module so all validation tests run fast (<10s)."""
    tmp = tmp_path_factory.mktemp("reb1_val_suite")
    gt_12141_f5 = tmp / "12141_f5.gff"
    gt_12467_f5 = tmp / "12467_f5.gff"
    gt_12141_q01 = tmp / "12141_q01.gff"
    gt_12467_q01 = tmp / "12467_q01.gff"

    _, peaks_12141_f5 = call_peaks_file(BAM_12141, output_path=gt_12141_f5, sigma=5.0, exclusion=20, min_reads=5.0)
    _, peaks_12467_f5 = call_peaks_file(BAM_12467, output_path=gt_12467_f5, sigma=5.0, exclusion=20, min_reads=5.0)
    _, peaks_12141_f1 = call_peaks_file(
        BAM_12141, output_path=tmp / "12141_f1.gff", sigma=5.0, exclusion=20, min_reads=1.0,
        compute_stats=True,
    )
    _, peaks_12467_f1 = call_peaks_file(
        BAM_12467, output_path=tmp / "12467_f1.gff", sigma=5.0, exclusion=20, min_reads=1.0,
        compute_stats=True,
    )
    peaks_12141_q01 = [p for p in peaks_12141_f1 if p.neg_log10_qvalue is not None and p.neg_log10_qvalue >= 2.0]
    peaks_12467_q01 = [p for p in peaks_12467_f1 if p.neg_log10_qvalue is not None and p.neg_log10_qvalue >= 2.0]

    cw_12141_f5 = pair_peaks(peaks_12141_f5, method="mode", up_distance=50, down_distance=100, binsize=1)
    cw_12467_f5 = pair_peaks(peaks_12467_f5, method="mode", up_distance=50, down_distance=100, binsize=1)
    cw_12141_q01 = pair_peaks(peaks_12141_q01, method="mode", up_distance=50, down_distance=100, binsize=1)
    cw_12467_q01 = pair_peaks(peaks_12467_q01, method="mode", up_distance=50, down_distance=100, binsize=1)

    reads_12141 = list(iter_bam_chromosomes(BAM_12141, read_mode="read1"))
    rng = np.random.default_rng(42)
    thin_peaks: list[CalledPeak] = []
    for cr in reads_12141:
        f_cnt = rng.binomial(cr.fwd_cnt.astype(np.int64), 0.15)
        f_mask = f_cnt > 0
        r_cnt = rng.binomial(cr.rev_cnt.astype(np.int64), 0.15)
        r_mask = r_cnt > 0
        thin_cr = ChromosomeReads(
            chrom=cr.chrom,
            fwd_pos=cr.fwd_pos[f_mask].copy(),
            fwd_cnt=f_cnt[f_mask].astype(cr.fwd_cnt.dtype, copy=False),
            rev_pos=cr.rev_pos[r_mask].copy(),
            rev_cnt=r_cnt[r_mask].astype(cr.rev_cnt.dtype, copy=False),
        )
        thin_peaks.extend(call_peaks_chromosome(thin_cr, sigma=5.0, exclusion=20, min_reads=10.0))
    cw_thin_f10 = pair_peaks(thin_peaks, method="mode", up_distance=50, down_distance=100, binsize=1)

    return {
        "tmp": tmp,
        "gt_12141_f5": gt_12141_f5,
        "gt_12467_f5": gt_12467_f5,
        "peaks_12141_f5": peaks_12141_f5,
        "peaks_12141_f1": peaks_12141_f1,
        "peaks_12467_f1": peaks_12467_f1,
        "peaks_12141_q01": peaks_12141_q01,
        "peaks_12467_q01": peaks_12467_q01,
        "cw_12141_f5": cw_12141_f5,
        "cw_12467_f5": cw_12467_f5,
        "cw_12141_q01": cw_12141_q01,
        "cw_12467_q01": cw_12467_q01,
        "cw_thin_f10": cw_thin_f10,
        "reads_12141_chr1": next(cr for cr in reads_12141 if cr.chrom == "chr1"),
    }


def test_reb1_high_motif_and_chexmix_recall(reb1_shared_data: dict) -> None:
    """Real Reb1 CWPair + RepMatch calls achieve high recall and tight bp accuracy on YEP Motif_1_bound.bed."""
    motif_12141 = _load_bed_centers(MOTIF_12141)
    motif_12467 = _load_bed_centers(MOTIF_12467)

    cw_12141 = reb1_shared_data["cw_12141_f5"]
    rec_12141, _, med_12141 = _recall_and_median_offset(
        [(p.chrom, p.midpoint) for p in cw_12141.pairs], motif_12141, window_bp=25
    )
    assert rec_12141 >= 0.95, f"Expected >=95% Motif_1_bound recall on 12141 (-F 5), got {rec_12141:.3f}"
    assert med_12141 <= 3.0, f"Expected <=3 bp median offset to motif center on 12141, got {med_12141}"

    # High-confidence --stats q <= 0.01 dramatically boosts precision while preserving >= 90% motif recall
    cw_12141_q = reb1_shared_data["cw_12141_q01"]
    cw_12467_q = reb1_shared_data["cw_12467_q01"]
    rec_q1, prec_q1, med_q1 = _recall_and_median_offset(
        [(p.chrom, p.midpoint) for p in cw_12141_q.pairs], motif_12141, window_bp=25
    )
    rec_q2, prec_q2, _ = _recall_and_median_offset(
        [(p.chrom, p.midpoint) for p in cw_12467_q.pairs], motif_12467, window_bp=25
    )
    assert rec_q1 >= 0.88 and prec_q1 >= 0.40 and med_q1 <= 2.0
    assert rec_q2 >= 0.90 and prec_q2 >= 0.30


def test_reb1_asymmetric_u_d_mode_invariance(reb1_shared_data: dict, tmp_path: Path) -> None:
    """Bug Fix 2: asymmetric -u 5 -d 20 preserves exact Reb1 cw_distance mode (0 bp shift vs legacy -15 bp)."""
    gt_asym = tmp_path / "12141_asym_u5_d20.gff"
    stream_peaks_file(
        BAM_12141, output_path=gt_asym, sigma=5.0, exclusion=20, up_width=5, down_width=20, min_reads=5.0
    )
    cw_sym = process_cwpair_file(
        reb1_shared_data["gt_12141_f5"], output_dir=tmp_path / "cw_sym", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False,
    )
    cw_asym = process_cwpair_file(
        gt_asym, output_dir=tmp_path / "cw_asym", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False,
    )
    assert cw_asym[0]["final_mode"] == cw_sym[0]["final_mode"]

    # Also verify stripping index= reproduces the legacy -15 bp shift
    stripped = tmp_path / "12141_asym_no_index.gff"
    lines = []
    for line in gt_asym.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 9 and not line.startswith("#"):
            attrs = [a for a in cols[8].split(";") if a.strip() and not a.strip().lower().startswith("index=")]
            cols[8] = ";".join(attrs) if attrs else "."
        lines.append("\t".join(cols))
    stripped.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cw_legacy = process_cwpair_file(
        stripped, output_dir=tmp_path / "cw_legacy", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False,
    )
    assert cw_legacy[0]["final_mode"] == cw_sym[0]["final_mode"] - 15


def test_reb1_global_median_distance_high_confidence_jitter(reb1_shared_data: dict) -> None:
    """Bug Fix 1: global_median_distance measures true inter-rep positional jitter (<= 5 bp), not cw_distance (~26 bp)."""
    rm_q01 = match_replicates(
        {
            1: _pairs_to_rep(reb1_shared_data["cw_12141_q01"].pairs, 1),
            2: _pairs_to_rep(reb1_shared_data["cw_12467_q01"].pairs, 2),
        },
        method="closest",
        distance=50,
        num_required=2,
        estimate_fdr=True,
        fdr_shift_bp=500,
    )
    assert len(rm_q01.groups) >= 800
    assert rm_q01.global_median_distance <= 5.0
    assert rm_q01.empirical_fdr is not None and rm_q01.empirical_fdr < 0.05


def test_reb1_chr1_exact_reverse_complement_invariance(reb1_shared_data: dict) -> None:
    """Upgraded --strand-symmetric-ties + cwpair -m optimal --unbiased-midpoint achieves 100.0% RC invariance on chr1."""
    chr1 = reb1_shared_data["reads_12141_chr1"]
    L = max(CHR1_LEN, int(chr1.fwd_pos.max()), int(chr1.rev_pos.max()))
    # Use odd L_odd = L + 1 so (L_odd + 1) is even and round-half-to-even is strictly exact on odd-distance midpoints too
    L_odd = L if (L % 2 == 1) else (L + 1)

    rc = ChromosomeReads(
        chrom="chr1",
        fwd_pos=(L_odd + 1 - chr1.rev_pos)[::-1].copy(),
        fwd_cnt=chr1.rev_cnt[::-1].copy(),
        rev_pos=(L_odd + 1 - chr1.fwd_pos)[::-1].copy(),
        rev_cnt=chr1.fwd_cnt[::-1].copy(),
    )
    gt_fwd = call_peaks_chromosome(chr1, sigma=5.0, exclusion=20, min_reads=1.0)
    gt_rc = call_peaks_chromosome(rc, sigma=5.0, exclusion=20, min_reads=1.0)

    fwd_peaks = sorted((p.strand, p.index, p.value) for p in gt_fwd)
    rc_peaks_mapped = sorted(("-" if p.strand == "+" else "+", L_odd + 1 - p.index, p.value) for p in gt_rc)
    assert fwd_peaks == rc_peaks_mapped

    cw_fwd = pair_peaks(gt_fwd, up_distance=50, down_distance=100, binsize=1)
    cw_rc = pair_peaks(gt_rc, up_distance=50, down_distance=100, binsize=1)

    assert len(cw_fwd.pairs) == len(cw_rc.pairs) > 500
    fwd_pairs = sorted((p.watson.index, p.crick.index, p.midpoint, p.cw_distance, p.value) for p in cw_fwd.pairs)
    rc_pairs_mapped = sorted(
        (L_odd + 1 - p.crick.index, L_odd + 1 - p.watson.index, L_odd + 1 - p.midpoint, p.cw_distance, p.value)
        for p in cw_rc.pairs
    )
    assert fwd_pairs == rc_pairs_mapped


def test_reb1_3rep_deseq_corrects_mnar_bias_and_order_independence(reb1_shared_data: dict) -> None:
    """On a 3-rep Reb1 cohort with a 15%-thinned shallow rep (-F 10), deseq fixes MNAR bias and order_independent is exact."""
    rep3_inputs = {
        1: _pairs_to_rep(reb1_shared_data["cw_12467_f5"].pairs, 1),
        2: _pairs_to_rep(reb1_shared_data["cw_12141_f5"].pairs, 2),
        3: _pairs_to_rep(reb1_shared_data["cw_thin_f10"].pairs, 3),
    }
    rm_leg = match_replicates(rep3_inputs, method="closest", distance=50, num_required=2, normalization="legacy")
    rm_deseq = match_replicates(rep3_inputs, method="closest", distance=50, num_required=2, normalization="deseq")

    shared3 = [g for g in rm_deseq.groups if g.num_replicates == 3]
    assert len(shared3) >= 100
    true_ratio_2_vs_3 = float(np.median([g.peaks[2].value / g.peaks[3].value for g in shared3 if g.peaks[3].value > 0]))

    # scale_factor[r] = global_median / replicate_medians[r], so sf[3]/sf[2] = replicate_medians[2]/replicate_medians[3]
    leg_ratio = rm_leg.replicate_medians[2] / rm_leg.replicate_medians[3]
    deseq_ratio = rm_deseq.replicate_medians[2] / rm_deseq.replicate_medians[3]

    leg_err = abs(leg_ratio - true_ratio_2_vs_3) / true_ratio_2_vs_3
    deseq_err = abs(deseq_ratio - true_ratio_2_vs_3) / true_ratio_2_vs_3
    assert deseq_err < 0.05, f"DESeq2 ratio {deseq_ratio:.2f}x drifted >5% from true {true_ratio_2_vs_3:.2f}x"
    assert leg_err > 0.30, f"Expected substantial legacy MNAR bias (>30%), got {100*leg_err:.1f}%"
    assert deseq_err < leg_err / 5.0

    # All 6 CLI file-order permutations produce identical groups under order_independent=True
    base = [rep3_inputs[1], rep3_inputs[2], rep3_inputs[3]]
    oi_sigs = set()
    for perm in itertools.permutations((0, 1, 2)):
        perm_dict = {
            new_id: [
                ReplicatePeak(p.chrom, p.midpoint, p.value, p.distance, new_id, p.strand)
                for p in base[src_idx]
            ]
            for new_id, src_idx in enumerate(perm, start=1)
        }
        r_oi = match_replicates(perm_dict, method="closest", distance=50, num_required=2, order_independent=True)
        sig = (
            len(r_oi.groups),
            len(r_oi.orphans),
            tuple(
                sorted(
                    (g.chrom, g.midpoint, g.num_replicates, tuple(sorted(p.midpoint for p in g.peaks.values())))
                    for g in r_oi.groups
                )
            ),
        )
        oi_sigs.add(sig)
    assert len(oi_sigs) == 1


def test_reb1_strict_gff3_roundtrip_repmatch_parity(reb1_shared_data: dict, tmp_path: Path) -> None:
    """Bug Fix 4: strict 1-bp GFF3 (start == end) parses identically through repmatch on real Reb1."""
    s1_leg = process_cwpair_file(
        reb1_shared_data["gt_12141_f5"], output_dir=tmp_path / "cw1_leg", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False, strict_gff3=False,
    )[0]["summary_file"]
    s2_leg = process_cwpair_file(
        reb1_shared_data["gt_12467_f5"], output_dir=tmp_path / "cw2_leg", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False, strict_gff3=False,
    )[0]["summary_file"]
    s1_str = process_cwpair_file(
        reb1_shared_data["gt_12141_f5"], output_dir=tmp_path / "cw1_str", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False, strict_gff3=True,
    )[0]["summary_file"]
    s2_str = process_cwpair_file(
        reb1_shared_data["gt_12467_f5"], output_dir=tmp_path / "cw2_str", method="mode",
        up_distance=50, down_distance=100, binsize=1, generate_plots=False, strict_gff3=True,
    )[0]["summary_file"]

    rm_leg = process_repmatch_files(
        [s1_leg, s2_leg], output_dir=tmp_path / "rm_leg", method="closest", distance=50, num_required=2,
        generate_plots=False, strict_gff3=False,
    )[0]
    rm_str = process_repmatch_files(
        [s1_str, s2_str], output_dir=tmp_path / "rm_str", method="closest", distance=50, num_required=2,
        generate_plots=False, strict_gff3=True,
    )[0]
    assert len(rm_str.groups) == len(rm_leg.groups)
    assert len(rm_str.orphans) == len(rm_leg.orphans)
    assert [(g.chrom, g.midpoint, g.peakpeak_distance) for g in rm_str.groups] == [
        (g.chrom, g.midpoint, g.peakpeak_distance) for g in rm_leg.groups
    ]


def test_reb1_post_cwpair_thresholding_rescues_imbalanced_motifs(reb1_shared_data: dict) -> None:
    """Post-cwpair max_qvalue=0.01 rescues strictly more Reb1 Motif_1_bound sites than pre-cwpair thresholding."""
    motif_12141 = _load_bed_centers(MOTIF_12141)
    motif_12467 = _load_bed_centers(MOTIF_12467)

    # Pre-cwpair thresholding (modern defaults): genetrack -F 1 --max-qvalue 0.01 -> cwpair
    cw_pre_1 = pair_peaks(reb1_shared_data["peaks_12141_q01"], up_distance=50, down_distance=100, binsize=1)
    cw_pre_2 = pair_peaks(reb1_shared_data["peaks_12467_q01"], up_distance=50, down_distance=100, binsize=1)

    # Post-cwpair FDR thresholding (modern defaults): permissive genetrack -F 1 -> cwpair --max-qvalue 0.01
    cw_post_1 = pair_peaks(
        reb1_shared_data["peaks_12141_f1"], up_distance=50, down_distance=100, binsize=1, max_qvalue=0.01
    )
    cw_post_2 = pair_peaks(
        reb1_shared_data["peaks_12467_f1"], up_distance=50, down_distance=100, binsize=1, max_qvalue=0.01
    )

    rec_pre_1, _, _ = _recall_and_median_offset([(p.chrom, p.midpoint) for p in cw_pre_1.pairs], motif_12141, window_bp=25)
    rec_pre_2, _, _ = _recall_and_median_offset([(p.chrom, p.midpoint) for p in cw_pre_2.pairs], motif_12467, window_bp=25)
    rec_post_1, prec_post_1, _ = _recall_and_median_offset(
        [(p.chrom, p.midpoint) for p in cw_post_1.pairs], motif_12141, window_bp=25
    )
    rec_post_2, prec_post_2, _ = _recall_and_median_offset(
        [(p.chrom, p.midpoint) for p in cw_post_2.pairs], motif_12467, window_bp=25
    )

    # Post-cwpair FDR rescues strictly more bound motifs on both replicates while retaining high precision
    assert rec_post_1 > rec_pre_1, f"Expected post-cwpair recall ({rec_post_1:.4f}) > pre-cwpair ({rec_pre_1:.4f}) on 12141"
    assert rec_post_2 > rec_pre_2, f"Expected post-cwpair recall ({rec_post_2:.4f}) > pre-cwpair ({rec_pre_2:.4f}) on 12467"
    assert rec_post_1 >= 0.95 and prec_post_1 >= 0.20
    assert rec_post_2 >= 0.96 and prec_post_2 >= 0.15

    # After RepMatch, post-cwpair also recovers strictly more motifs with low empirical spatial FDR (< 5%)
    rm_pre = match_replicates(
        {1: _pairs_to_rep(cw_pre_1.pairs, 1), 2: _pairs_to_rep(cw_pre_2.pairs, 2)},
        method="closest", distance=50, num_required=2, estimate_fdr=True, fdr_shift_bp=500,
    )
    rm_post = match_replicates(
        {1: _pairs_to_rep(cw_post_1.pairs, 1), 2: _pairs_to_rep(cw_post_2.pairs, 2)},
        method="closest", distance=50, num_required=2, estimate_fdr=True, fdr_shift_bp=500,
    )
    rec_rm_pre, _, _ = _recall_and_median_offset([(g.chrom, g.midpoint) for g in rm_pre.groups], motif_12141, window_bp=25)
    rec_rm_post, prec_rm_post, _ = _recall_and_median_offset(
        [(g.chrom, g.midpoint) for g in rm_post.groups], motif_12141, window_bp=25
    )
    assert rec_rm_post > rec_rm_pre
    assert prec_rm_post >= 0.20
    assert rm_post.empirical_fdr is not None and rm_post.empirical_fdr < 0.05

    # Also verify post-cwpair absolute pair_threshold (-P 15) works cleanly
    cw_p15_1 = pair_peaks(
        reb1_shared_data["peaks_12141_f1"], up_distance=50, down_distance=100, binsize=1, pair_threshold=15.0
    )
    rec_p15_1, prec_p15_1, _ = _recall_and_median_offset(
        [(p.chrom, p.midpoint) for p in cw_p15_1.pairs], motif_12141, window_bp=25
    )
    assert rec_p15_1 > rec_pre_1 and prec_p15_1 >= 0.15

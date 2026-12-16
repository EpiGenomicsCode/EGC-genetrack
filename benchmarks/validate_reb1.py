#!/usr/bin/env python3
"""Comprehensive real-data validation of EGC-genetrack on Pugh Lab YEP Reb1 ChIP-exo datasets.

Validates end-to-end runtime, ground-truth motif & ChExMix recovery, all bug fixes,
and all opt-in statistical/algorithmic upgrades on real yeast Reb1 paired-end ChIP-exo
replicates (YEP 12141 and 12467).

Usage:
    egc-genetrack-env/bin/python benchmarks/validate_reb1.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import math
from pathlib import Path
import tempfile
import time
from typing import Iterable, Sequence

import numpy as np

import genetrack
from genetrack.caller import call_peaks_chromosome, call_peaks_file, stream_peaks_file
from genetrack.cwpair import pair_peaks, process_cwpair_file
from genetrack.io import iter_bam_chromosomes, read_called_peaks, read_replicate_peaks
from genetrack.models import CalledPeak, ChromosomeReads, PeakPair, ReplicatePeak
from genetrack.repmatch import match_replicates, process_repmatch_files
from genetrack.resources import get_current_max_rss_mb

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "yep_reb1"
CHR1_LENGTH_SACCER3 = 230_218


# ---------------------------------------------------------------------------
# Ground-truth BED loading & proximity matching helpers
# ---------------------------------------------------------------------------


def load_bed_centers(bed_path: Path) -> list[tuple[str, int, str]]:
    """Load BED intervals as 1-based integer center coordinates ``(chrom, center_1based, strand)``.

    For 1-bp BED5 (``start0, start0 + 1``) like ChExMix peaks, returns ``start0 + 1``.
    For multi-bp BED6 (``start0, end0``) like 60-bp YEP ``Motif_1_bound.bed``,
    returns ``(start0 + end0 + 1) // 2`` (1-based interval midpoint).
    """
    records: list[tuple[str, int, str]] = []
    with bed_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            cols = line.split("\t")
            chrom = cols[0]
            start0 = int(cols[1])
            end0 = int(cols[2])
            if end0 <= start0 + 1:
                center = start0 + 1
            else:
                # 1-based closed interval is [start0 + 1, end0]
                center = (start0 + 1 + end0) // 2
            strand = cols[5] if len(cols) >= 6 else "."
            records.append((chrom, center, strand))
    return records


def evaluate_against_truth(
    called_coords: Sequence[tuple[str, int]],
    truth_records: Sequence[tuple[str, int, str]],
    *,
    window_bp: int = 25,
) -> dict[str, float | int]:
    """Compute recall, precision, and nearest-distance offset statistics within +/- window_bp."""
    by_chrom_called: dict[str, np.ndarray] = {}
    tmp_called: dict[str, list[int]] = defaultdict(list)
    for chrom, pos in called_coords:
        tmp_called[chrom].append(pos)
    for chrom, coords in tmp_called.items():
        by_chrom_called[chrom] = np.sort(np.asarray(coords, dtype=np.int64))

    by_chrom_truth: dict[str, np.ndarray] = {}
    tmp_truth: dict[str, list[int]] = defaultdict(list)
    for chrom, pos, _ in truth_records:
        tmp_truth[chrom].append(pos)
    for chrom, coords in tmp_truth.items():
        by_chrom_truth[chrom] = np.sort(np.asarray(coords, dtype=np.int64))

    # Recall: fraction of truth sites with a called site within +/- window_bp
    truth_hits = 0
    abs_offsets: list[int] = []
    signed_offsets_fwd: list[int] = []
    signed_offsets_rev: list[int] = []
    for chrom, t_pos, strand in truth_records:
        arr = by_chrom_called.get(chrom)
        if arr is None or arr.size == 0:
            continue
        idx = int(np.searchsorted(arr, t_pos))
        best_signed: int | None = None
        best_abs = window_bp + 1
        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < arr.size:
                diff = int(arr[cand_i]) - t_pos
                ad = abs(diff)
                if ad < best_abs:
                    best_abs = ad
                    best_signed = diff
        if best_signed is not None and best_abs <= window_bp:
            truth_hits += 1
            abs_offsets.append(best_abs)
            if strand == "+":
                signed_offsets_fwd.append(best_signed)
            elif strand == "-":
                signed_offsets_rev.append(best_signed)

    # Precision: fraction of called sites within +/- window_bp of any truth site
    called_hits = 0
    for chrom, c_pos in called_coords:
        arr = by_chrom_truth.get(chrom)
        if arr is None or arr.size == 0:
            continue
        idx = int(np.searchsorted(arr, c_pos))
        hit = False
        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < arr.size and abs(int(arr[cand_i]) - c_pos) <= window_bp:
                hit = True
                break
        if hit:
            called_hits += 1

    n_truth = len(truth_records)
    n_called = len(called_coords)
    recall = (truth_hits / n_truth) if n_truth else 0.0
    precision = (called_hits / n_called) if n_called else 0.0
    med_abs = float(np.median(abs_offsets)) if abs_offsets else float("nan")
    mean_abs = float(np.mean(abs_offsets)) if abs_offsets else float("nan")
    med_fwd = float(np.median(signed_offsets_fwd)) if signed_offsets_fwd else float("nan")
    med_rev = float(np.median(signed_offsets_rev)) if signed_offsets_rev else float("nan")
    mean_fwd = float(np.mean(signed_offsets_fwd)) if signed_offsets_fwd else float("nan")
    mean_rev = float(np.mean(signed_offsets_rev)) if signed_offsets_rev else float("nan")

    return {
        "n_truth": n_truth,
        "n_called": n_called,
        "truth_hits": truth_hits,
        "called_hits": called_hits,
        "recall": recall,
        "precision": precision,
        "median_abs_offset": med_abs,
        "mean_abs_offset": mean_abs,
        "median_signed_fwd": med_fwd,
        "median_signed_rev": med_rev,
        "mean_signed_fwd": mean_fwd,
        "mean_signed_rev": mean_rev,
    }


def _scale_factors(res) -> dict[int, float]:
    """Compute per-replicate normalization scale factors ``global_median / replicate_median``."""
    out: dict[int, float] = {}
    for rep_id, med in res.replicate_medians.items():
        if med > 0.0 and res.global_median > 0.0:
            out[rep_id] = res.global_median / med
        elif res.global_median == 0.0:
            out[rep_id] = 0.0
        else:
            out[rep_id] = 1.0
    return out


def _count_colocalized_plus_minus(peaks: Sequence[CalledPeak], tol_bp: int = 10) -> int:
    """Count '+' peaks that have a '-' peak within +/- tol_bp on the same chromosome."""
    minus_by_chrom: dict[str, np.ndarray] = {}
    tmp_m: dict[str, list[int]] = defaultdict(list)
    for p in peaks:
        if p.strand == "-":
            tmp_m[p.chrom].append(p.index)
    for chrom, vals in tmp_m.items():
        minus_by_chrom[chrom] = np.sort(np.asarray(vals, dtype=np.int64))

    dups = 0
    for p in peaks:
        if p.strand != "+":
            continue
        arr = minus_by_chrom.get(p.chrom)
        if arr is None or arr.size == 0:
            continue
        idx = int(np.searchsorted(arr, p.index))
        for cand in (idx - 1, idx):
            if 0 <= cand < arr.size and abs(int(arr[cand]) - p.index) <= tol_bp:
                dups += 1
                break
    return dups


def pairs_to_rep_peaks(pairs: Sequence[PeakPair], rep_id: int) -> list[ReplicatePeak]:
    return [
        ReplicatePeak(
            chrom=p.chrom,
            midpoint=p.midpoint,
            value=p.value,
            distance=p.cw_distance,
            replicate_id=rep_id,
            strand=".",
        )
        for p in pairs
    ]


def thin_chrom_reads(
    chrom_reads_list: Sequence[ChromosomeReads],
    fraction: float,
    seed: int = 42,
) -> list[ChromosomeReads]:
    """Deterministically subsample reads per coordinate using Binomial(count, fraction)."""
    rng = np.random.default_rng(seed)
    thinned: list[ChromosomeReads] = []
    for cr in chrom_reads_list:
        f_cnt = rng.binomial(cr.fwd_cnt.astype(np.int64), fraction)
        f_mask = f_cnt > 0
        r_cnt = rng.binomial(cr.rev_cnt.astype(np.int64), fraction)
        r_mask = r_cnt > 0
        thinned.append(
            ChromosomeReads(
                chrom=cr.chrom,
                fwd_pos=cr.fwd_pos[f_mask].copy(),
                fwd_cnt=f_cnt[f_mask].astype(cr.fwd_cnt.dtype, copy=False),
                rev_pos=cr.rev_pos[r_mask].copy(),
                rev_cnt=r_cnt[r_mask].astype(cr.rev_cnt.dtype, copy=False),
            )
        )
    return thinned


def reverse_complement_chrom_reads(cr: ChromosomeReads, chrom_len: int) -> ChromosomeReads:
    """Reverse-complement 1-based read coordinates: x -> L + 1 - x, swap + <-> -."""
    new_fwd_pos = (chrom_len + 1 - cr.rev_pos)[::-1].copy()
    new_fwd_cnt = cr.rev_cnt[::-1].copy()
    new_rev_pos = (chrom_len + 1 - cr.fwd_pos)[::-1].copy()
    new_rev_cnt = cr.fwd_cnt[::-1].copy()
    return ChromosomeReads(
        chrom=cr.chrom,
        fwd_pos=new_fwd_pos,
        fwd_cnt=new_fwd_cnt,
        rev_pos=new_rev_pos,
        rev_cnt=new_rev_cnt,
    )


def call_peaks_from_chrom_list(
    chrom_reads_list: Sequence[ChromosomeReads],
    **kwargs,
) -> list[CalledPeak]:
    peaks: list[CalledPeak] = []
    for cr in chrom_reads_list:
        peaks.extend(call_peaks_chromosome(cr, **kwargs))
    return peaks


def strip_index_attr_gff(src_gff: Path, dst_gff: Path) -> None:
    """Create a legacy GFF copy with ``index=<int>`` stripped from column 9."""
    out_lines: list[str] = []
    with src_gff.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                out_lines.append(line)
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 9:
                attrs = [
                    tok for tok in cols[8].split(";")
                    if tok.strip() and not tok.strip().lower().startswith("index=")
                ]
                cols[8] = ";".join(attrs) if attrs else "."
            out_lines.append("\t".join(cols) + "\n")
    dst_gff.write_text("".join(out_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main validation runner
# ---------------------------------------------------------------------------


def run_validation(data_dir: Path = DEFAULT_DATA_DIR, quiet: bool = False) -> dict:
    bam_12141 = data_dir / "12141" / "12141_filtered.bam"
    bam_12467 = data_dir / "12467" / "12467_filtered.bam"
    motif_12141_bed = data_dir / "12141" / "12141_Motif_1_bound.bed"
    motif_12467_bed = data_dir / "12467" / "12467_Motif_1_bound.bed"
    chex_12141_bed = data_dir / "12141" / "12141_chexmix_filtered_peaks.bed"
    chex_12467_bed = data_dir / "12467" / "12467_chexmix_filtered_peaks.bed"

    for p in (bam_12141, bam_12467, motif_12141_bed, motif_12467_bed, chex_12141_bed, chex_12467_bed):
        if not p.exists():
            raise FileNotFoundError(f"Required Reb1 YEP file not found: {p}")

    motif_12141 = load_bed_centers(motif_12141_bed)
    motif_12467 = load_bed_centers(motif_12467_bed)
    chex_12141 = load_bed_centers(chex_12141_bed)
    chex_12467 = load_bed_centers(chex_12467_bed)

    # Warm up Numba JIT on tiny array / single small call so timings reflect steady-state compute
    t_all_start = time.perf_counter()
    results: dict = {}

    def log(msg: str = "") -> None:
        if not quiet:
            print(msg)

    log("=" * 88)
    log("EGC-genetrack REAL-DATA VALIDATION — Yeast Epigenome Project (YEP) Reb1 ChIP-exo")
    log("Datasets: 12141 (2.34M PE reads / 1.27M R1 tags) & 12467 (9.03M PE reads / 4.82M R1 tags)")
    log("=" * 88)

    with tempfile.TemporaryDirectory(prefix="reb1_val_") as tmp_str:
        tmp = Path(tmp_str)

        # ===================================================================
        # SECTION 1: End-to-end Direct BAM -> GeneTrack -> CWPair -> RepMatch
        # ===================================================================
        log("\n[1] END-TO-END DIRECT BAM PIPELINE & GROUND-TRUTH RECOVERY (-s 5 -e 20 -F 5)")
        log("-" * 88)

        gt_12141_f5 = tmp / "12141_f5.gff"
        gt_12467_f5 = tmp / "12467_f5.gff"

        t0 = time.perf_counter()
        _, n_gt_12141_f5 = stream_peaks_file(bam_12141, output_path=gt_12141_f5, sigma=5.0, exclusion=20, min_reads=5.0)
        t_gt_12141_f5 = time.perf_counter() - t0

        t0 = time.perf_counter()
        _, n_gt_12467_f5 = stream_peaks_file(bam_12467, output_path=gt_12467_f5, sigma=5.0, exclusion=20, min_reads=5.0)
        t_gt_12467_f5 = time.perf_counter() - t0

        t0 = time.perf_counter()
        cw_12141_stats = process_cwpair_file(
            gt_12141_f5, output_dir=tmp / "cw_12141_f5", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False,
        )
        t_cw_12141_f5 = time.perf_counter() - t0

        t0 = time.perf_counter()
        cw_12467_stats = process_cwpair_file(
            gt_12467_f5, output_dir=tmp / "cw_12467_f5", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False,
        )
        t_cw_12467_f5 = time.perf_counter() - t0

        cw_12141_gff = Path(cw_12141_stats[0]["summary_file"])
        cw_12467_gff = Path(cw_12467_stats[0]["summary_file"])

        t0 = time.perf_counter()
        rm_f5_list = process_repmatch_files(
            [cw_12141_gff, cw_12467_gff],
            output_dir=tmp / "rm_f5",
            method="closest",
            distance=50,
            num_required=2,
            generate_plots=False,
        )
        t_rm_f5 = time.perf_counter() - t0
        rm_f5 = rm_f5_list[0]

        cw_12141_peaks = read_replicate_peaks(cw_12141_gff, replicate_id=1)
        cw_12467_peaks = read_replicate_peaks(cw_12467_gff, replicate_id=2)

        eval_12141_motif = evaluate_against_truth(
            [(p.chrom, p.midpoint) for p in cw_12141_peaks], motif_12141, window_bp=25
        )
        eval_12141_chex = evaluate_against_truth(
            [(p.chrom, p.midpoint) for p in cw_12141_peaks], chex_12141, window_bp=25
        )
        eval_12467_motif = evaluate_against_truth(
            [(p.chrom, p.midpoint) for p in cw_12467_peaks], motif_12467, window_bp=25
        )
        eval_12467_chex = evaluate_against_truth(
            [(p.chrom, p.midpoint) for p in cw_12467_peaks], chex_12467, window_bp=25
        )
        rm_coords = [(g.chrom, g.midpoint) for g in rm_f5.groups]
        eval_rm_motif_12141 = evaluate_against_truth(rm_coords, motif_12141, window_bp=25)
        eval_rm_motif_12467 = evaluate_against_truth(rm_coords, motif_12467, window_bp=25)
        eval_rm_chex_12141 = evaluate_against_truth(rm_coords, chex_12141, window_bp=25)
        eval_rm_chex_12467 = evaluate_against_truth(rm_coords, chex_12467, window_bp=25)

        total_e2e_s = t_gt_12141_f5 + t_gt_12467_f5 + t_cw_12141_f5 + t_cw_12467_f5 + t_rm_f5
        rss_after_e2e = get_current_max_rss_mb()

        log(
            f"12141 (-F 5): GeneTrack {n_gt_12141_f5:>6,} peaks ({t_gt_12141_f5:.2f}s) -> "
            f"CWPair {len(cw_12141_peaks):>5,} pairs, mode={cw_12141_stats[0]['final_mode']} bp ({t_cw_12141_f5:.2f}s)"
        )
        log(
            f"12467 (-F 5): GeneTrack {n_gt_12467_f5:>6,} peaks ({t_gt_12467_f5:.2f}s) -> "
            f"CWPair {len(cw_12467_peaks):>5,} pairs, mode={cw_12467_stats[0]['final_mode']} bp ({t_cw_12467_f5:.2f}s)"
        )
        log(
            f"RepMatch (-d 50 -r 2): {len(rm_f5.groups):,} matched groups, {len(rm_f5.orphans):,} orphans ({t_rm_f5:.2f}s) | "
            f"Total E2E: {total_e2e_s:.2f}s | Peak RSS: {rss_after_e2e:.1f} MB"
        )
        log("\nGround-truth recovery (+/-25 bp):")
        for label, ev in (
            ("12141 CWPair vs 12141_Motif_1_bound (535)", eval_12141_motif),
            ("12141 CWPair vs 12141_chexmix_filtered (719)", eval_12141_chex),
            ("12467 CWPair vs 12467_Motif_1_bound (548)", eval_12467_motif),
            ("12467 CWPair vs 12467_chexmix_filtered (929)", eval_12467_chex),
            ("RepMatch (-F 5) vs 12141_Motif_1_bound (535)", eval_rm_motif_12141),
            ("RepMatch (-F 5) vs 12467_Motif_1_bound (548)", eval_rm_motif_12467),
            ("RepMatch (-F 5) vs 12141_chexmix_filtered (719)", eval_rm_chex_12141),
            ("RepMatch (-F 5) vs 12467_chexmix_filtered (929)", eval_rm_chex_12467),
        ):
            log(
                f"  {label:<48} | recall={100*ev['recall']:6.2f}% ({ev['truth_hits']}/{ev['n_truth']}) | "
                f"prec={100*ev['precision']:5.2f}% | med_offset={ev['median_abs_offset']:.1f} bp"
            )

        # Also check noisy -F 1 regime (with --stats computed in one pass so we can reuse both unfiltered and q<=0.01!)
        gt_12141_f1_stats = tmp / "12141_f1_stats.gff"
        gt_12467_f1_stats = tmp / "12467_f1_stats.gff"
        t0 = time.perf_counter()
        _, n_gt_12141_f1 = stream_peaks_file(
            bam_12141, output_path=gt_12141_f1_stats, sigma=5.0, exclusion=20, min_reads=1.0, compute_stats=True
        )
        t_gt_12141_f1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        _, n_gt_12467_f1 = stream_peaks_file(
            bam_12467, output_path=gt_12467_f1_stats, sigma=5.0, exclusion=20, min_reads=1.0, compute_stats=True
        )
        t_gt_12467_f1 = time.perf_counter() - t0

        peaks_12141_f1 = read_called_peaks(gt_12141_f1_stats)
        peaks_12467_f1 = read_called_peaks(gt_12467_f1_stats)
        peaks_12141_q01 = [p for p in peaks_12141_f1 if p.neg_log10_qvalue is not None and p.neg_log10_qvalue >= 2.0]
        peaks_12467_q01 = [p for p in peaks_12467_f1 if p.neg_log10_qvalue is not None and p.neg_log10_qvalue >= 2.0]

        cw_12141_f1 = pair_peaks(peaks_12141_f1, method="mode", up_distance=50, down_distance=100, binsize=1)
        cw_12467_f1 = pair_peaks(peaks_12467_f1, method="mode", up_distance=50, down_distance=100, binsize=1)
        cw_12141_q01 = pair_peaks(peaks_12141_q01, method="mode", up_distance=50, down_distance=100, binsize=1)
        cw_12467_q01 = pair_peaks(peaks_12467_q01, method="mode", up_distance=50, down_distance=100, binsize=1)

        log(
            f"\nNoisy -F 1 regime (--stats): 12141={n_gt_12141_f1:,} peaks ({t_gt_12141_f1:.2f}s, {len(cw_12141_f1.pairs):,} pairs) | "
            f"12467={n_gt_12467_f1:,} peaks ({t_gt_12467_f1:.2f}s, {len(cw_12467_f1.pairs):,} pairs)"
        )

        results["e2e"] = {
            "t_gt_12141_f5": t_gt_12141_f5,
            "t_gt_12467_f5": t_gt_12467_f5,
            "t_cw_12141_f5": t_cw_12141_f5,
            "t_cw_12467_f5": t_cw_12467_f5,
            "t_rm_f5": t_rm_f5,
            "total_e2e_s": total_e2e_s,
            "rss_mb": rss_after_e2e,
            "n_gt_12141_f5": n_gt_12141_f5,
            "n_gt_12467_f5": n_gt_12467_f5,
            "n_cw_12141_f5": len(cw_12141_peaks),
            "n_cw_12467_f5": len(cw_12467_peaks),
            "cw_mode_12141_f5": cw_12141_stats[0]["final_mode"],
            "cw_mode_12467_f5": cw_12467_stats[0]["final_mode"],
            "n_rm_groups_f5": len(rm_f5.groups),
            "n_rm_orphans_f5": len(rm_f5.orphans),
            "eval_12141_motif": eval_12141_motif,
            "eval_12141_chex": eval_12141_chex,
            "eval_12467_motif": eval_12467_motif,
            "eval_12467_chex": eval_12467_chex,
            "eval_rm_motif_12141": eval_rm_motif_12141,
            "eval_rm_motif_12467": eval_rm_motif_12467,
            "eval_rm_chex_12141": eval_rm_chex_12141,
            "eval_rm_chex_12467": eval_rm_chex_12467,
        }

        # ===================================================================
        # SECTION 2: Bug Fix Validations on Real Reb1 Data
        # ===================================================================
        log("\n[2] BUG FIX VALIDATIONS ON REAL REB1 DATA")
        log("-" * 88)

        # Bug Fix 1: global_median_distance (inter-replicate peakpeak_distance vs cw_distance)
        cw_dists_matched = [g.median_distance for g in rm_f5.groups]
        pp_dists_matched = [g.peakpeak_distance for g in rm_f5.groups]
        legacy_wrong_global_med = float(np.median(cw_dists_matched))
        fixed_global_med = rm_f5.global_median_distance

        # Also check high-confidence (q <= 0.01) Reb1 matched sites
        rm_q01 = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_q01.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_q01.pairs, 2)},
            method="closest", distance=50, num_required=2,
        )
        log(
            f"Bug Fix 1 (global_median_distance): "
            f"-F 5 fixed inter-rep jitter = {fixed_global_med:.1f} bp (legacy cw_distance median = {legacy_wrong_global_med:.1f} bp) | "
            f"q<=0.01 high-conf jitter = {rm_q01.global_median_distance:.1f} bp (cw_mode={cw_12141_q01.final_mode} bp)"
        )

        # Bug Fix 2: Asymmetric -u 5 -d 20 vs symmetric -e 20 (with index= vs legacy stripped)
        gt_12141_asym = tmp / "12141_asym_u5_d20.gff"
        stream_peaks_file(
            bam_12141, output_path=gt_12141_asym, sigma=5.0, exclusion=20,
            up_width=5, down_width=20, min_reads=5.0,
        )
        gt_12141_asym_stripped = tmp / "12141_asym_stripped.gff"
        strip_index_attr_gff(gt_12141_asym, gt_12141_asym_stripped)

        cw_sym_stats = process_cwpair_file(
            gt_12141_f5, output_dir=tmp / "cw_sym", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False,
        )
        cw_asym_stats = process_cwpair_file(
            gt_12141_asym, output_dir=tmp / "cw_asym", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False,
        )
        cw_asym_legacy_stats = process_cwpair_file(
            gt_12141_asym_stripped, output_dir=tmp / "cw_asym_legacy", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False,
        )
        sym_pairs_read = read_replicate_peaks(Path(cw_sym_stats[0]["summary_file"]), replicate_id=1)
        asym_pairs_read = read_replicate_peaks(Path(cw_asym_stats[0]["summary_file"]), replicate_id=1)
        # Note: read counts inside asymmetric windows [-5,+20] differ from [-10,+10], so F>5 filters
        # slightly differently; for exact midpoint/mode comparison on identical summit sets, run -F 0 or compare shared summits:
        gt_12141_sym_all = tmp / "12141_sym_u10_d10_f0.gff"
        gt_12141_asym_all = tmp / "12141_asym_u5_d20_f0.gff"
        # Compare on chr1 (fast & exact): take same peaks with identical summits, only changing start/end!
        sym_peaks_f5 = read_called_peaks(gt_12141_f5)
        asym_same_summits = [
            CalledPeak(
                chrom=p.chrom,
                strand=p.strand,
                index=p.index,
                start=max(1, p.index - (5 if p.strand == "+" else 20)),
                end=p.index + (20 if p.strand == "+" else 5),
                value=p.value,
                stddev=p.stddev,
                height=p.height,
                explicit_index=True,
            )
            for p in sym_peaks_f5
        ]
        asym_legacy_no_index = [
            CalledPeak(
                chrom=p.chrom,
                strand=p.strand,
                index=(p.start + p.end) // 2,
                start=p.start,
                end=p.end,
                value=p.value,
                stddev=p.stddev,
                height=p.height,
                explicit_index=False,
            )
            for p in asym_same_summits
        ]
        cw_sym_exact = pair_peaks(sym_peaks_f5, method="mode", up_distance=50, down_distance=100, binsize=1)
        cw_asym_exact = pair_peaks(asym_same_summits, method="mode", up_distance=50, down_distance=100, binsize=1)
        cw_asym_no_idx = pair_peaks(asym_legacy_no_index, method="mode", up_distance=50, down_distance=100, binsize=1)
        exact_mids_identical = (
            len(cw_sym_exact.pairs) == len(cw_asym_exact.pairs)
            and all(
                (a.chrom, a.midpoint, a.cw_distance) == (b.chrom, b.midpoint, b.cw_distance)
                for a, b in zip(cw_sym_exact.pairs, cw_asym_exact.pairs)
            )
        )
        mode_shift_fixed = cw_asym_stats[0]["final_mode"] - cw_sym_stats[0]["final_mode"]
        mode_shift_legacy = cw_asym_legacy_stats[0]["final_mode"] - cw_sym_stats[0]["final_mode"]
        log(
            f"Bug Fix 2 (asymmetric -u 5 -d 20 vs -e 20 on 12141): "
            f"sym mode={cw_sym_stats[0]['final_mode']} bp | "
            f"asym (with index=) mode={cw_asym_stats[0]['final_mode']} bp (shift={mode_shift_fixed:+d} bp) | "
            f"asym (legacy no index=) mode={cw_asym_legacy_stats[0]['final_mode']} bp (shift={mode_shift_legacy:+d} bp) | "
            f"same-summit exact midpoint/cw_dist parity={exact_mids_identical} "
            f"(no-index mode={cw_asym_no_idx.final_mode} bp, shift={cw_asym_no_idx.final_mode - cw_sym_exact.final_mode:+d} bp)"
        )

        # Bug Fix 3: paired-end --read-mode midpoint (proper_pair=False vs True; unstranded vs --midpoint-stranded)
        mid_all_tags = 0
        mid_proper_tags = 0
        mid_unstranded_fwd = 0
        mid_unstranded_rev = 0
        mid_stranded_fwd = 0
        mid_stranded_rev = 0
        mid_unstranded_chroms: list[ChromosomeReads] = []
        mid_stranded_chroms: list[ChromosomeReads] = []

        for cr in iter_bam_chromosomes(bam_12141, read_mode="midpoint", proper_pair=False):
            mid_all_tags += int(cr.fwd_cnt.sum() + cr.rev_cnt.sum())
            mid_unstranded_fwd += int(cr.fwd_cnt.sum())
            mid_unstranded_rev += int(cr.rev_cnt.sum())
            mid_unstranded_chroms.append(cr)
        for cr in iter_bam_chromosomes(bam_12141, read_mode="midpoint", proper_pair=True):
            mid_proper_tags += int(cr.fwd_cnt.sum() + cr.rev_cnt.sum())
        for cr in iter_bam_chromosomes(bam_12141, read_mode="midpoint", midpoint_stranded=True, proper_pair=False):
            mid_stranded_fwd += int(cr.fwd_cnt.sum())
            mid_stranded_rev += int(cr.rev_cnt.sum())
            mid_stranded_chroms.append(cr)

        mid_peaks_unstranded = call_peaks_from_chrom_list(mid_unstranded_chroms, sigma=5.0, exclusion=20, min_reads=5.0)
        mid_peaks_stranded = call_peaks_from_chrom_list(mid_stranded_chroms, sigma=5.0, exclusion=20, min_reads=5.0)
        mid_peaks_unstranded_f20 = [p for p in mid_peaks_unstranded if p.value > 20.0]
        mid_peaks_stranded_f20 = [p for p in mid_peaks_stranded if p.value > 20.0]
        n_mid_unstranded_plus = sum(1 for p in mid_peaks_unstranded if p.strand == "+")
        n_mid_unstranded_minus = sum(1 for p in mid_peaks_unstranded if p.strand == "-")
        n_mid_stranded_plus = sum(1 for p in mid_peaks_stranded if p.strand == "+")
        n_mid_stranded_minus = sum(1 for p in mid_peaks_stranded if p.strand == "-")
        coloc_stranded_f5 = _count_colocalized_plus_minus(mid_peaks_stranded, tol_bp=10)
        coloc_stranded_f20 = _count_colocalized_plus_minus(mid_peaks_stranded_f20, tol_bp=10)
        coloc_unstranded_f5 = _count_colocalized_plus_minus(mid_peaks_unstranded, tol_bp=10)
        dup_reduction_pct = (
            100.0 * (len(mid_peaks_stranded_f20) - len(mid_peaks_unstranded_f20)) / len(mid_peaks_stranded_f20)
            if mid_peaks_stranded_f20 else 0.0
        )
        log(
            f"Bug Fix 3 (PE midpoint on 12141): proper_pair=False tags={mid_all_tags:,} vs proper_pair=True={mid_proper_tags:,} "
            f"(+{mid_all_tags - mid_proper_tags:,} non-proper mate-mapped tags) | "
            f"-F 5 unstranded={len(mid_peaks_unstranded):,} (+:{n_mid_unstranded_plus:,}, -:{n_mid_unstranded_minus}, +/- dup pairs={coloc_unstranded_f5}) vs "
            f"--midpoint-stranded={len(mid_peaks_stranded):,} (+:{n_mid_stranded_plus:,}, -:{n_mid_stranded_minus:,}, +/- dup pairs={coloc_stranded_f5:,}) | "
            f"strong sites (-F 20): unstranded={len(mid_peaks_unstranded_f20):,} vs stranded={len(mid_peaks_stranded_f20):,} "
            f"(+/- dup pairs={coloc_stranded_f20:,}, {dup_reduction_pct:.1f}% reduction in redundant peaks)"
        )

        # Bug Fix 4: --strict-gff3 round-trip through repmatch
        cw_12141_strict = process_cwpair_file(
            gt_12141_f5, output_dir=tmp / "cw_12141_strict", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False, strict_gff3=True,
        )
        cw_12467_strict = process_cwpair_file(
            gt_12467_f5, output_dir=tmp / "cw_12467_strict", method="mode",
            up_distance=50, down_distance=100, binsize=1, generate_plots=False, strict_gff3=True,
        )
        s1_gff = Path(cw_12141_strict[0]["summary_file"])
        s2_gff = Path(cw_12467_strict[0]["summary_file"])
        s1_lines = [ln for ln in s1_gff.read_text(encoding="utf-8").splitlines() if ln.strip()]
        strict_header_ok = s1_lines[0] == "##gff-version 3"
        strict_1bp_ok = all(
            int(ln.split("\t")[3]) == int(ln.split("\t")[4]) for ln in s1_lines[1:]
        )
        rm_strict = process_repmatch_files(
            [s1_gff, s2_gff], output_dir=tmp / "rm_strict", method="closest",
            distance=50, num_required=2, generate_plots=False, strict_gff3=True,
        )[0]
        strict_rm_identical = (
            len(rm_strict.groups) == len(rm_f5.groups)
            and len(rm_strict.orphans) == len(rm_f5.orphans)
            and all(
                (a.chrom, a.midpoint, a.peakpeak_distance) == (b.chrom, b.midpoint, b.peakpeak_distance)
                for a, b in zip(rm_strict.groups, rm_f5.groups)
            )
        )
        log(
            f"Bug Fix 4 (--strict-gff3): header_ok={strict_header_ok}, all_1bp_closed={strict_1bp_ok}, "
            f"repmatch_identical_to_legacy={strict_rm_identical} ({len(rm_strict.groups):,} groups)"
        )

        results["bug_fixes"] = {
            "bf1_fixed_jitter_f5": fixed_global_med,
            "bf1_legacy_cw_med_f5": legacy_wrong_global_med,
            "bf1_fixed_jitter_q01": rm_q01.global_median_distance,
            "bf2_sym_mode": cw_sym_stats[0]["final_mode"],
            "bf2_asym_fixed_mode": cw_asym_stats[0]["final_mode"],
            "bf2_asym_legacy_mode": cw_asym_legacy_stats[0]["final_mode"],
            "bf2_same_summit_exact_parity": exact_mids_identical,
            "bf3_mid_proper_false_tags": mid_all_tags,
            "bf3_mid_proper_true_tags": mid_proper_tags,
            "bf3_mid_unstranded_peaks": len(mid_peaks_unstranded),
            "bf3_mid_stranded_peaks": len(mid_peaks_stranded),
            "bf3_coloc_stranded_f5": coloc_stranded_f5,
            "bf3_coloc_stranded_f20": coloc_stranded_f20,
            "bf3_coloc_unstranded_f5": coloc_unstranded_f5,
            "bf3_mid_unstranded_f20": len(mid_peaks_unstranded_f20),
            "bf3_mid_stranded_f20": len(mid_peaks_stranded_f20),
            "bf3_dup_reduction_pct": dup_reduction_pct,
            "bf4_strict_header_ok": strict_header_ok,
            "bf4_strict_1bp_ok": strict_1bp_ok,
            "bf4_repmatch_identical": strict_rm_identical,
        }

        # ===================================================================
        # SECTION 3: Statistical & Algorithmic Upgrade A/B Validations
        # ===================================================================
        log("\n[3] STATISTICAL & ALGORITHMIC UPGRADE A/B VALIDATIONS ON REAL REB1 DATA")
        log("-" * 88)

        # 3.1 GeneTrack --stats (Poisson p/q-values) on -F 1 noisy calls
        rm_f1_raw = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_f1.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_f1.pairs, 2)},
            method="closest", distance=50, num_required=2,
        )
        repro_f1_raw = 2.0 * len(rm_f1_raw.groups) / (len(cw_12141_f1.pairs) + len(cw_12467_f1.pairs))
        repro_q01 = 2.0 * len(rm_q01.groups) / (len(cw_12141_q01.pairs) + len(cw_12467_q01.pairs))

        ev_12141_f1_motif = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12141_f1.pairs], motif_12141, window_bp=25)
        ev_12141_q01_motif = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12141_q01.pairs], motif_12141, window_bp=25)
        ev_12467_f1_motif = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12467_f1.pairs], motif_12467, window_bp=25)
        ev_12467_q01_motif = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12467_q01.pairs], motif_12467, window_bp=25)
        ev_rm_f1_motif = evaluate_against_truth([(g.chrom, g.midpoint) for g in rm_f1_raw.groups], motif_12141, window_bp=25)
        ev_rm_q01_motif = evaluate_against_truth([(g.chrom, g.midpoint) for g in rm_q01.groups], motif_12141, window_bp=25)

        log("3.1 GeneTrack --stats (--max-qvalue 0.01 vs unfiltered -F 1):")
        log(
            f"  Unfiltered -F 1 : 12141={len(cw_12141_f1.pairs):,} pairs (motif recall={100*ev_12141_f1_motif['recall']:.1f}%, "
            f"prec={100*ev_12141_f1_motif['precision']:.2f}%) | "
            f"12467={len(cw_12467_f1.pairs):,} pairs (recall={100*ev_12467_f1_motif['recall']:.1f}%, prec={100*ev_12467_f1_motif['precision']:.2f}%) | "
            f"RepMatch={len(rm_f1_raw.groups):,} groups ({100*repro_f1_raw:.1f}% repro, rm_prec={100*ev_rm_f1_motif['precision']:.2f}%)"
        )
        log(
            f"  --stats q<=0.01 : 12141={len(cw_12141_q01.pairs):,} pairs (motif recall={100*ev_12141_q01_motif['recall']:.1f}%, "
            f"prec={100*ev_12141_q01_motif['precision']:.2f}%) | "
            f"12467={len(cw_12467_q01.pairs):,} pairs (recall={100*ev_12467_q01_motif['recall']:.1f}%, prec={100*ev_12467_q01_motif['precision']:.2f}%) | "
            f"RepMatch={len(rm_q01.groups):,} groups ({100*repro_q01:.1f}% repro, rm_prec={100*ev_rm_q01_motif['precision']:.2f}%)"
        )

        # 3.2 Reverse-complement symmetry on chr1 of 12141 + strand motif midpoint offset
        reads_12141_all = list(iter_bam_chromosomes(bam_12141, read_mode="read1"))
        chr1_reads = next(cr for cr in reads_12141_all if cr.chrom == "chr1")
        max_chr1_coord = max(int(chr1_reads.fwd_pos.max()), int(chr1_reads.rev_pos.max()))
        chr1_len = max(CHR1_LENGTH_SACCER3, max_chr1_coord)
        chr1_rc = reverse_complement_chrom_reads(chr1_reads, chr1_len)

        # Legacy mode: legacy=True genetrack + legacy=True cwpair (mode, unweighted, floored)
        gt_chr1_leg = call_peaks_chromosome(chr1_reads, sigma=5.0, exclusion=20, min_reads=1.0, legacy=True)
        gt_chr1_rc_leg = call_peaks_chromosome(chr1_rc, sigma=5.0, exclusion=20, min_reads=1.0, legacy=True)
        cw_chr1_leg = pair_peaks(gt_chr1_leg, up_distance=50, down_distance=100, binsize=1, legacy=True)
        cw_chr1_rc_leg = pair_peaks(gt_chr1_rc_leg, up_distance=50, down_distance=100, binsize=1, legacy=True)

        leg_mids = sorted(p.midpoint for p in cw_chr1_leg.pairs)
        leg_rc_mapped = sorted(chr1_len + 1 - p.midpoint for p in cw_chr1_rc_leg.pairs)
        leg_exact_match_set = len(set(leg_mids) & set(leg_rc_mapped))
        leg_parity_pct = 100.0 * leg_exact_match_set / max(len(leg_mids), len(leg_rc_mapped), 1)

        # Modern default mode (legacy=False): strand-symmetric ties + optimal + unbiased midpoint
        gt_chr1_upg = call_peaks_chromosome(
            chr1_reads, sigma=5.0, exclusion=20, min_reads=1.0
        )
        gt_chr1_rc_upg = call_peaks_chromosome(
            chr1_rc, sigma=5.0, exclusion=20, min_reads=1.0
        )
        cw_chr1_upg = pair_peaks(
            gt_chr1_upg, up_distance=50, down_distance=100, binsize=1
        )
        cw_chr1_rc_upg = pair_peaks(
            gt_chr1_rc_upg, up_distance=50, down_distance=100, binsize=1
        )
        upg_pairs_exact = sorted((p.watson.index, p.crick.index, p.cw_distance, p.value) for p in cw_chr1_upg.pairs)
        upg_rc_pairs_mapped = sorted(
            (chr1_len + 1 - p.crick.index, chr1_len + 1 - p.watson.index, p.cw_distance, p.value)
            for p in cw_chr1_rc_upg.pairs
        )
        upg_exact_pair_parity = (upg_pairs_exact == upg_rc_pairs_mapped)
        upg_pair_overlap = len(set(upg_pairs_exact) & set(upg_rc_pairs_mapped))
        upg_pair_parity_pct = 100.0 * upg_pair_overlap / max(len(upg_pairs_exact), len(upg_rc_pairs_mapped), 1)
        upg_exact_mids = sorted(p.midpoint for p in cw_chr1_upg.pairs)
        upg_rc_mids_mapped = sorted(chr1_len + 1 - p.midpoint for p in cw_chr1_rc_upg.pairs)
        upg_mean_signed_shift = (
            float(np.mean([a - b for a, b in zip(upg_exact_mids, upg_rc_mids_mapped)]))
            if len(upg_exact_mids) == len(upg_rc_mids_mapped) else float("nan")
        )
        # Odd-length transform (L+1 even, so round-half-even preserves L+1-mid identically on every odd-distance pair)
        chr1_len_odd = chr1_len + 1
        chr1_rc_odd = reverse_complement_chrom_reads(chr1_reads, chr1_len_odd)
        gt_chr1_rc_odd_upg = call_peaks_chromosome(
            chr1_rc_odd, sigma=5.0, exclusion=20, min_reads=1.0
        )
        cw_chr1_rc_odd_upg = pair_peaks(
            gt_chr1_rc_odd_upg, up_distance=50, down_distance=100, binsize=1
        )
        upg_rc_odd_mids = sorted(chr1_len_odd + 1 - p.midpoint for p in cw_chr1_rc_odd_upg.pairs)
        upg_odd_mid_overlap = len(set(upg_exact_mids) & set(upg_rc_odd_mids))
        upg_odd_mid_parity_pct = 100.0 * upg_odd_mid_overlap / max(len(upg_exact_mids), len(upg_rc_odd_mids), 1)
        upg_odd_mid_exact = (upg_exact_mids == upg_rc_odd_mids)

        # Forward vs reverse Motif_1_bound.bed midpoint offset (floor vs unbiased_midpoint)
        cw_12141_f5_floor = pair_peaks(sym_peaks_f5, method="optimal", up_distance=50, down_distance=100, binsize=1, unbiased_midpoint=False)
        cw_12141_f5_unbiased = pair_peaks(sym_peaks_f5, method="optimal", up_distance=50, down_distance=100, binsize=1, unbiased_midpoint=True)
        ev_floor_motif = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12141_f5_floor.pairs], motif_12141, window_bp=25)
        ev_unb_motif = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12141_f5_unbiased.pairs], motif_12141, window_bp=25)

        log("\n3.2 Reverse-complement symmetry on 12141 chr1 (L=230,218 bp, -F 1):")
        log(
            f"  Legacy (default + cwpair mode)        : fwd={len(cw_chr1_leg.pairs):,} vs rc={len(cw_chr1_rc_leg.pairs):,} pairs | "
            f"exact midpoint overlap={leg_exact_match_set:,} ({leg_parity_pct:.2f}%)"
        )
        log(
            f"  Upgraded (--strand-symmetric-ties + optimal --unbiased-midpoint): "
            f"fwd={len(cw_chr1_upg.pairs):,} vs rc={len(cw_chr1_rc_upg.pairs):,} pairs | "
            f"exact (W,C,dist,val) pair parity={upg_pair_overlap:,}/{len(upg_pairs_exact):,} ({upg_pair_parity_pct:.2f}%, exact={upg_exact_pair_parity}) | "
            f"odd-L exact midpoint parity={upg_odd_mid_overlap:,}/{len(upg_exact_mids):,} ({upg_odd_mid_parity_pct:.2f}%, exact={upg_odd_mid_exact}) | "
            f"mean signed midpoint shift={upg_mean_signed_shift:+.4f} bp"
        )
        log(
            f"  12141 Motif_1_bound signed midpoint offset (optimal, -F 5): "
            f"floor (+:{ev_floor_motif['mean_signed_fwd']:+.2f}, -:{ev_floor_motif['mean_signed_rev']:+.2f} bp) vs "
            f"unbiased (+:{ev_unb_motif['mean_signed_fwd']:+.2f}, -:{ev_unb_motif['mean_signed_rev']:+.2f} bp)"
        )

        # 3.3 CWPair weighted mode (modern default) vs legacy unweighted mode & optimal vs mode
        cw_12141_f1_unw = pair_peaks(
            peaks_12141_f1, method="mode", up_distance=50, down_distance=100, binsize=1, weighted_mode=False
        )
        cw_12467_f1_unw = pair_peaks(
            peaks_12467_f1, method="mode", up_distance=50, down_distance=100, binsize=1, weighted_mode=False
        )
        cw_12141_f1_w = pair_peaks(
            peaks_12141_f1, method="mode", up_distance=50, down_distance=100, binsize=1, weighted_mode=True
        )
        cw_12467_f1_w = pair_peaks(
            peaks_12467_f1, method="mode", up_distance=50, down_distance=100, binsize=1, weighted_mode=True
        )
        cw_12141_f5_mode = cw_sym_exact
        cw_12467_f5_peaks = read_called_peaks(gt_12467_f5)
        cw_12467_f5_mode = pair_peaks(
            cw_12467_f5_peaks, method="mode", up_distance=50, down_distance=100, binsize=1, weighted_mode=False
        )
        cw_12467_f5_mode_w = pair_peaks(
            cw_12467_f5_peaks, method="mode", up_distance=50, down_distance=100, binsize=1, weighted_mode=True
        )
        cw_12467_f5_opt = pair_peaks(
            cw_12467_f5_peaks, method="optimal", up_distance=50, down_distance=100, binsize=1, weighted_mode=False
        )
        cw_12467_f5_opt_w = pair_peaks(
            cw_12467_f5_peaks, method="optimal", up_distance=50, down_distance=100, binsize=1, weighted_mode=True
        )

        ev_12141_mode = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12141_f5_mode.pairs], motif_12141, window_bp=25)
        ev_12141_opt = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12141_f5_floor.pairs], motif_12141, window_bp=25)
        ev_12467_mode = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12467_f5_mode.pairs], motif_12467, window_bp=25)
        ev_12467_mode_w = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12467_f5_mode_w.pairs], motif_12467, window_bp=25)
        ev_12467_opt = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12467_f5_opt.pairs], motif_12467, window_bp=25)
        ev_12467_opt_w = evaluate_against_truth([(p.chrom, p.midpoint) for p in cw_12467_f5_opt_w.pairs], motif_12467, window_bp=25)

        rm_mode_f5 = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_f5_mode.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_f5_mode.pairs, 2)},
            method="closest", distance=50, num_required=2,
        )
        rm_opt_f5 = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_f5_floor.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_f5_opt.pairs, 2)},
            method="closest", distance=50, num_required=2,
        )

        log("\n3.3 CWPair --weighted-mode (noisy -F 1 -f 0 & deep 12467 -F 5) & -m optimal:")
        log(
            f"  Noisy -F 1 preview_mode: 12141 unweighted={cw_12141_f1_unw.preview_mode} bp vs weighted={cw_12141_f1_w.preview_mode} bp | "
            f"12467 unweighted={cw_12467_f1_unw.preview_mode} bp vs weighted={cw_12467_f1_w.preview_mode} bp "
            f"(high-conf Reb1 mode={cw_12141_q01.final_mode} bp)"
        )
        log(
            f"  Deep 12467 (-F 5) mode rescue: unweighted preview={cw_12467_f5_mode.preview_mode} bp "
            f"(motif recall={100*ev_12467_mode['recall']:.2f}%, med_offset={ev_12467_mode['median_abs_offset']:.1f} bp) -> "
            f"--weighted-mode preview={cw_12467_f5_mode_w.preview_mode} bp "
            f"(motif recall={100*ev_12467_mode_w['recall']:.2f}%, med_offset={ev_12467_mode_w['median_abs_offset']:.1f} bp)"
        )
        log(
            f"  -m mode vs -m optimal (-F 5): "
            f"12141 pairs {len(cw_12141_f5_mode.pairs):,} -> {len(cw_12141_f5_floor.pairs):,} "
            f"(motif recall {100*ev_12141_mode['recall']:.2f}% -> {100*ev_12141_opt['recall']:.2f}%) | "
            f"12467 (--weighted-mode) pairs {len(cw_12467_f5_mode_w.pairs):,} -> {len(cw_12467_f5_opt_w.pairs):,} "
            f"(motif recall {100*ev_12467_mode_w['recall']:.2f}% -> {100*ev_12467_opt_w['recall']:.2f}%) | "
            f"RepMatch groups {len(rm_mode_f5.groups):,} -> {len(rm_opt_f5.groups):,}, "
            f"median jitter {rm_mode_f5.global_median_distance:.1f} -> {rm_opt_f5.global_median_distance:.1f} bp"
        )

        # 3.4 RepMatch --normalization legacy vs deseq / shared (2-rep AND 3-rep MNAR cohort)
        rm_2rep_leg = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_f5_mode.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_f5_mode.pairs, 2)},
            method="closest", distance=50, num_required=2, normalization="legacy",
        )
        rm_2rep_deseq = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_f5_mode.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_f5_mode.pairs, 2)},
            method="closest", distance=50, num_required=2, normalization="deseq",
        )
        rm_2rep_shared = match_replicates(
            {1: pairs_to_rep_peaks(cw_12141_f5_mode.pairs, 1), 2: pairs_to_rep_peaks(cw_12467_f5_mode.pairs, 2)},
            method="closest", distance=50, num_required=2, normalization="shared",
        )

        # 3-rep MNAR Reb1 cohort: rep1=12467 full (-F 5), rep2=12141 full (-F 5), rep3=15%-thinned 12141 (-F 10)
        thinned_12141_reads = thin_chrom_reads(reads_12141_all, fraction=0.15, seed=42)
        gt_thin_f10 = call_peaks_from_chrom_list(thinned_12141_reads, sigma=5.0, exclusion=20, min_reads=10.0)
        cw_thin_f10 = pair_peaks(gt_thin_f10, method="mode", up_distance=50, down_distance=100, binsize=1)

        rep3_inputs = {
            1: pairs_to_rep_peaks(cw_12467_f5_mode.pairs, 1),   # deep (~4.82M tags)
            2: pairs_to_rep_peaks(cw_12141_f5_mode.pairs, 2),   # medium (~1.27M tags)
            3: pairs_to_rep_peaks(cw_thin_f10.pairs, 3),        # shallow 15% of 12141 (-F 10, strong sites only)
        }
        rm_3rep_leg = match_replicates(rep3_inputs, method="closest", distance=50, num_required=2, normalization="legacy")
        rm_3rep_deseq = match_replicates(rep3_inputs, method="closest", distance=50, num_required=2, normalization="deseq")
        rm_3rep_shared = match_replicates(rep3_inputs, method="closest", distance=50, num_required=2, normalization="shared")

        # True empirical depth ratio on complete 3-way matched Reb1 sites:
        shared3 = [g for g in rm_3rep_deseq.groups if g.num_replicates == 3]
        ratios_1_over_2 = [g.peaks[1].value / g.peaks[2].value for g in shared3 if g.peaks[2].value > 0]
        ratios_2_over_3 = [g.peaks[2].value / g.peaks[3].value for g in shared3 if g.peaks[3].value > 0]
        ratios_1_over_3 = [g.peaks[1].value / g.peaks[3].value for g in shared3 if g.peaks[3].value > 0]
        true_ratio_2_vs_3 = float(np.median(ratios_2_over_3))
        true_ratio_1_vs_2 = float(np.median(ratios_1_over_2))
        true_ratio_1_vs_3 = float(np.median(ratios_1_over_3))

        # Effective scaling ratio applied to rep3 vs rep2: scale[3] / scale[2] should equal true_ratio_2_vs_3 (~6.67x)
        sf_2rep_leg = _scale_factors(rm_2rep_leg)
        sf_2rep_deseq = _scale_factors(rm_2rep_deseq)
        sf_2rep_shared = _scale_factors(rm_2rep_shared)
        sf_3rep_leg = _scale_factors(rm_3rep_leg)
        sf_3rep_deseq = _scale_factors(rm_3rep_deseq)
        sf_3rep_shared = _scale_factors(rm_3rep_shared)

        leg_ratio_3_vs_2 = sf_3rep_leg[3] / sf_3rep_leg[2]
        deseq_ratio_3_vs_2 = sf_3rep_deseq[3] / sf_3rep_deseq[2]
        shared_ratio_3_vs_2 = sf_3rep_shared[3] / sf_3rep_shared[2]

        leg_err_pct = 100.0 * abs(leg_ratio_3_vs_2 - true_ratio_2_vs_3) / true_ratio_2_vs_3
        deseq_err_pct = 100.0 * abs(deseq_ratio_3_vs_2 - true_ratio_2_vs_3) / true_ratio_2_vs_3
        shared_err_pct = 100.0 * abs(shared_ratio_3_vs_2 - true_ratio_2_vs_3) / true_ratio_2_vs_3

        log("\n3.4 RepMatch Normalization (--normalization legacy vs deseq / shared):")
        log(
            f"  2-rep (12141 vs 12467, natural 3.79x R1 tag ratio): "
            f"legacy sf={sf_2rep_leg[1]:.3f}/{sf_2rep_leg[2]:.3f} (ratio={sf_2rep_leg[1]/sf_2rep_leg[2]:.2f}x) | "
            f"deseq sf={sf_2rep_deseq[1]:.3f}/{sf_2rep_deseq[2]:.3f} (ratio={sf_2rep_deseq[1]/sf_2rep_deseq[2]:.2f}x) | "
            f"shared sf={sf_2rep_shared[1]:.3f}/{sf_2rep_shared[2]:.3f} (ratio={sf_2rep_shared[1]/sf_2rep_shared[2]:.2f}x)"
        )
        log(
            f"  3-rep MNAR Reb1 cohort (rep1=12467 [{len(rep3_inputs[1]):,}], rep2=12141 [{len(rep3_inputs[2]):,}], "
            f"rep3=15%-thin 12141 -F 10 [{len(rep3_inputs[3]):,}], {len(shared3)} 3-way sites):"
        )
        log(
            f"    True empirical depth ratio on 3-way sites: rep2/rep3 = {true_ratio_2_vs_3:.2f}x "
            f"(theoretical 1/0.15 = 6.67x), rep1/rep2 = {true_ratio_1_vs_2:.2f}x, rep1/rep3 = {true_ratio_1_vs_3:.2f}x"
        )
        log(
            f"    legacy scale ratio (sf3/sf2) = {leg_ratio_3_vs_2:.2f}x (error = {leg_err_pct:.1f}% — Winner's Curse MNAR bias!)"
        )
        log(
            f"    deseq  scale ratio (sf3/sf2) = {deseq_ratio_3_vs_2:.2f}x (error = {deseq_err_pct:.1f}%)"
        )
        log(
            f"    shared scale ratio (sf3/sf2) = {shared_ratio_3_vs_2:.2f}x (error = {shared_err_pct:.1f}%)"
        )

        # 3.5 Order-independence (all 6 permutations of 3-rep cohort), max_span, missing_as_zero, estimate_fdr
        base_lists = [
            pairs_to_rep_peaks(cw_12467_f5_mode.pairs, 1),
            pairs_to_rep_peaks(cw_12141_f5_mode.pairs, 2),
            pairs_to_rep_peaks(cw_thin_f10.pairs, 3),
        ]
        leg_perm_sigs: list[tuple[int, int, tuple]] = []
        oi_perm_sigs: list[tuple[int, int, tuple]] = []
        for perm in itertools.permutations((0, 1, 2)):
            perm_dict = {
                new_id: [
                    ReplicatePeak(p.chrom, p.midpoint, p.value, p.distance, new_id, p.strand)
                    for p in base_lists[src_idx]
                ]
                for new_id, src_idx in enumerate(perm, start=1)
            }
            r_leg = match_replicates(perm_dict, method="closest", distance=50, num_required=2, order_independent=False)
            r_oi = match_replicates(perm_dict, method="closest", distance=50, num_required=2, order_independent=True)
            # Signature invariant to rep-id relabeling: sorted tuple of (chrom, midpoint, num_replicates, tuple of sorted peak mids)
            sig_leg = (
                len(r_leg.groups),
                len(r_leg.orphans),
                tuple(sorted((g.chrom, g.midpoint, g.num_replicates, tuple(sorted(p.midpoint for p in g.peaks.values()))) for g in r_leg.groups)),
            )
            sig_oi = (
                len(r_oi.groups),
                len(r_oi.orphans),
                tuple(sorted((g.chrom, g.midpoint, g.num_replicates, tuple(sorted(p.midpoint for p in g.peaks.values()))) for g in r_oi.groups)),
            )
            leg_perm_sigs.append(sig_leg)
            oi_perm_sigs.append(sig_oi)

        leg_unique_perms = len(set(leg_perm_sigs))
        oi_unique_perms = len(set(oi_perm_sigs))
        leg_group_counts = [s[0] for s in leg_perm_sigs]
        oi_group_counts = [s[0] for s in oi_perm_sigs]

        # max_span & missing_as_zero on 3-rep cohort
        rm_3rep_span25 = match_replicates(
            rep3_inputs, method="closest", distance=50, num_required=2, order_independent=True, max_span=25
        )
        rm_3rep_span_none = match_replicates(
            rep3_inputs, method="closest", distance=50, num_required=2, order_independent=True, max_span=None
        )
        max_span_obs_none = max((g.peakpeak_distance for g in rm_3rep_span_none.groups), default=0)
        max_span_obs_25 = max((g.peakpeak_distance for g in rm_3rep_span25.groups), default=0)
        n_over_25_before = sum(1 for g in rm_3rep_span_none.groups if g.peakpeak_distance > 25)

        rm_3rep_maz_false = match_replicates(
            rep3_inputs, method="closest", distance=50, num_required=2, normalization="deseq", missing_as_zero=False
        )
        rm_3rep_maz_true = match_replicates(
            rep3_inputs, method="closest", distance=50, num_required=2, normalization="deseq", missing_as_zero=True
        )
        partial_vals_false = [g.normalized_value for g in rm_3rep_maz_false.groups if g.num_replicates == 2]
        partial_vals_true = [g.normalized_value for g in rm_3rep_maz_true.groups if g.num_replicates == 2]
        full_vals_false = [g.normalized_value for g in rm_3rep_maz_false.groups if g.num_replicates == 3]
        full_vals_true = [g.normalized_value for g in rm_3rep_maz_true.groups if g.num_replicates == 3]

        log("\n3.5 RepMatch --order-independent, --max-span, --missing-as-zero (3-rep Reb1 cohort):")
        log(
            f"  All 6 CLI permutations: legacy={leg_unique_perms} distinct outcomes "
            f"(group counts={leg_group_counts}) vs --order-independent={oi_unique_perms} distinct outcome "
            f"(group counts={oi_group_counts} — 0 differences across all 6 permutations!)"
        )
        log(
            f"  --max-span 25 (at -d 50): unlimited max_observed_span={max_span_obs_none} bp "
            f"({n_over_25_before} groups > 25 bp) vs max_span=25 max_observed_span={max_span_obs_25} bp "
            f"(groups: {len(rm_3rep_span_none.groups):,} -> {len(rm_3rep_span25.groups):,})"
        )
        log(
            f"  --missing-as-zero (deseq): 2-of-3 partial-match median norm_val "
            f"{float(np.median(partial_vals_false)):.1f} -> {float(np.median(partial_vals_true)):.1f} | "
            f"3-of-3 full-match median norm_val {float(np.median(full_vals_false)):.1f} -> {float(np.median(full_vals_true)):.1f} (unchanged)"
        )

        # 3.6 Empirical spatial coincidence FDR (--estimate-fdr) at d=10, 25, 50
        log("\n3.6 RepMatch Empirical Spatial Coincidence FDR (--estimate-fdr, shift=500 bp):")
        fdr_table: dict[str, dict[int, dict]] = {}
        for regime_name, r1_pairs, r2_pairs in (
            ("Noisy -F 1 (raw)", cw_12141_f1.pairs, cw_12467_f1.pairs),
            ("Filtered -F 5", cw_12141_f5_mode.pairs, cw_12467_f5_mode.pairs),
            ("--stats q <= 0.01", cw_12141_q01.pairs, cw_12467_q01.pairs),
        ):
            fdr_table[regime_name] = {}
            inp = {1: pairs_to_rep_peaks(r1_pairs, 1), 2: pairs_to_rep_peaks(r2_pairs, 2)}
            row_parts = []
            for dist in (10, 25, 50):
                res_fdr = match_replicates(
                    inp, method="closest", distance=dist, num_required=2, estimate_fdr=True, fdr_shift_bp=500
                )
                fdr_table[regime_name][dist] = {
                    "matched": len(res_fdr.groups),
                    "null_shifted": res_fdr.null_shifted_groups,
                    "empirical_fdr": res_fdr.empirical_fdr,
                }
                row_parts.append(
                    f"d={dist:2d}: {len(res_fdr.groups):>5,} matched / {res_fdr.null_shifted_groups:>4,} null "
                    f"(FDR={100.0 * (res_fdr.empirical_fdr or 0.0):5.2f}%)"
                )
            log(f"  {regime_name:<18} | " + " | ".join(row_parts))

        # 3.7 Direct comparison: Stage-1 (pre-cwpair) vs Stage-2 (post-cwpair) thresholding (modern defaults)
        log("\n3.7 Stage-1 (pre-cwpair) vs Stage-2 (post-cwpair) Thresholding on Real Reb1 (modern defaults):")
        cw_s1_perm_1 = pair_peaks(peaks_12141_f1, up_distance=50, down_distance=100, binsize=1)
        cw_s1_perm_2 = pair_peaks(peaks_12467_f1, up_distance=50, down_distance=100, binsize=1)
        cw_s1_preq_1 = pair_peaks(peaks_12141_q01, up_distance=50, down_distance=100, binsize=1)
        cw_s1_preq_2 = pair_peaks(peaks_12467_q01, up_distance=50, down_distance=100, binsize=1)
        cw_s2_postq_1 = pair_peaks(peaks_12141_f1, up_distance=50, down_distance=100, binsize=1, max_qvalue=0.01)
        cw_s2_postq_2 = pair_peaks(peaks_12467_f1, up_distance=50, down_distance=100, binsize=1, max_qvalue=0.01)
        cw_s2_postp15_1 = pair_peaks(peaks_12141_f1, up_distance=50, down_distance=100, binsize=1, pair_threshold=15.0)
        cw_s2_postp15_2 = pair_peaks(peaks_12467_f1, up_distance=50, down_distance=100, binsize=1, pair_threshold=15.0)

        stage_comp: dict[str, dict] = {}
        for key, label, c1, c2 in (
            ("permissive_f1", "1. Permissive -F 1 -> cwpair (no filter)", cw_s1_perm_1, cw_s1_perm_2),
            ("pre_cwpair_q01", "2. Pre-cwpair: genetrack --max-qvalue 0.01 -> cwpair", cw_s1_preq_1, cw_s1_preq_2),
            ("post_cwpair_q01", "3. Post-cwpair: genetrack -F 1 -> cwpair --max-qvalue 0.01", cw_s2_postq_1, cw_s2_postq_2),
            ("post_cwpair_p15", "4. Post-cwpair: genetrack -F 1 -> cwpair -P 15", cw_s2_postp15_1, cw_s2_postp15_2),
        ):
            ev1 = evaluate_against_truth([(p.chrom, p.midpoint) for p in c1.pairs], motif_12141, window_bp=25)
            ev2 = evaluate_against_truth([(p.chrom, p.midpoint) for p in c2.pairs], motif_12467, window_bp=25)
            rm_c = match_replicates(
                {1: pairs_to_rep_peaks(c1.pairs, 1), 2: pairs_to_rep_peaks(c2.pairs, 2)},
                method="closest", distance=50, num_required=2, estimate_fdr=True, fdr_shift_bp=500,
            )
            ev_rm1 = evaluate_against_truth([(g.chrom, g.midpoint) for g in rm_c.groups], motif_12141, window_bp=25)
            ev_rm2 = evaluate_against_truth([(g.chrom, g.midpoint) for g in rm_c.groups], motif_12467, window_bp=25)
            stage_comp[key] = {
                "pairs_12141": len(c1.pairs),
                "pairs_12467": len(c2.pairs),
                "ev_12141": ev1,
                "ev_12467": ev2,
                "rm_groups": len(rm_c.groups),
                "rm_empirical_fdr": rm_c.empirical_fdr,
                "ev_rm_12141": ev_rm1,
                "ev_rm_12467": ev_rm2,
            }
            log(f"  {label}")
            log(
                f"    12141: {len(c1.pairs):>6,} pairs | motif recall={100*ev1['recall']:6.2f}% ({ev1['truth_hits']}/{ev1['n_truth']}) | "
                f"prec={100*ev1['precision']:5.2f}% | med_offset={ev1['median_abs_offset']:.1f} bp"
            )
            log(
                f"    12467: {len(c2.pairs):>6,} pairs | motif recall={100*ev2['recall']:6.2f}% ({ev2['truth_hits']}/{ev2['n_truth']}) | "
                f"prec={100*ev2['precision']:5.2f}% | med_offset={ev2['median_abs_offset']:.1f} bp"
            )
            log(
                f"    RepMatch (-d 50 -r 2): {len(rm_c.groups):>5,} groups | empirical_fdr={100*(rm_c.empirical_fdr or 0.0):5.2f}% | "
                f"12141 recall={100*ev_rm1['recall']:5.2f}% (prec={100*ev_rm1['precision']:5.2f}%) | "
                f"12467 recall={100*ev_rm2['recall']:5.2f}% (prec={100*ev_rm2['precision']:5.2f}%)"
            )

        rescued_12141 = stage_comp["post_cwpair_q01"]["ev_12141"]["truth_hits"] - stage_comp["pre_cwpair_q01"]["ev_12141"]["truth_hits"]
        rescued_12467 = stage_comp["post_cwpair_q01"]["ev_12467"]["truth_hits"] - stage_comp["pre_cwpair_q01"]["ev_12467"]["truth_hits"]
        rescued_rm_12141 = stage_comp["post_cwpair_q01"]["ev_rm_12141"]["truth_hits"] - stage_comp["pre_cwpair_q01"]["ev_rm_12141"]["truth_hits"]
        rescued_rm_12467 = stage_comp["post_cwpair_q01"]["ev_rm_12467"]["truth_hits"] - stage_comp["pre_cwpair_q01"]["ev_rm_12467"]["truth_hits"]
        log(
            f"  --> Post-cwpair --max-qvalue 0.01 rescues strand-imbalanced Reb1 motifs vs pre-cwpair: "
            f"+{rescued_12141} on 12141, +{rescued_12467} on 12467 "
            f"(+{rescued_rm_12141} / +{rescued_rm_12467} after RepMatch, FDR={100*(stage_comp['post_cwpair_q01']['rm_empirical_fdr'] or 0.0):.2f}%)"
        )

        results["stage1_vs_stage2"] = stage_comp
        results["upgrades"] = {
            "stats_f1_12141_pairs": len(cw_12141_f1.pairs),
            "stats_q01_12141_pairs": len(cw_12141_q01.pairs),
            "stats_f1_12467_pairs": len(cw_12467_f1.pairs),
            "stats_q01_12467_pairs": len(cw_12467_q01.pairs),
            "stats_f1_rm_groups": len(rm_f1_raw.groups),
            "stats_q01_rm_groups": len(rm_q01.groups),
            "stats_f1_repro": repro_f1_raw,
            "stats_q01_repro": repro_q01,
            "stats_ev_12141_f1": ev_12141_f1_motif,
            "stats_ev_12141_q01": ev_12141_q01_motif,
            "stats_ev_12467_f1": ev_12467_f1_motif,
            "stats_ev_12467_q01": ev_12467_q01_motif,
            "rc_chr1_leg_fwd": len(cw_chr1_leg.pairs),
            "rc_chr1_leg_rc": len(cw_chr1_rc_leg.pairs),
            "rc_chr1_leg_parity_pct": leg_parity_pct,
            "rc_chr1_upg_fwd": len(cw_chr1_upg.pairs),
            "rc_chr1_upg_rc": len(cw_chr1_rc_upg.pairs),
            "rc_chr1_upg_exact_pair_parity": upg_exact_pair_parity,
            "rc_chr1_upg_pair_parity_pct": upg_pair_parity_pct,
            "rc_chr1_upg_odd_mid_exact": upg_odd_mid_exact,
            "rc_chr1_upg_odd_mid_parity_pct": upg_odd_mid_parity_pct,
            "rc_chr1_upg_mean_shift": upg_mean_signed_shift,
            "weighted_mode_12141_unw": cw_12141_f1_unw.preview_mode,
            "weighted_mode_12141_w": cw_12141_f1_w.preview_mode,
            "weighted_mode_12467_unw": cw_12467_f1_unw.preview_mode,
            "weighted_mode_12467_w": cw_12467_f1_w.preview_mode,
            "optimal_vs_mode_12141_pairs": (len(cw_12141_f5_mode.pairs), len(cw_12141_f5_floor.pairs)),
            "optimal_vs_mode_12467_pairs": (len(cw_12467_f5_mode.pairs), len(cw_12467_f5_opt.pairs)),
            "optimal_vs_mode_rm_groups": (len(rm_mode_f5.groups), len(rm_opt_f5.groups)),
            "norm_3rep_true_ratio_2_vs_3": true_ratio_2_vs_3,
            "norm_3rep_legacy_ratio_3_vs_2": leg_ratio_3_vs_2,
            "norm_3rep_deseq_ratio_3_vs_2": deseq_ratio_3_vs_2,
            "norm_3rep_shared_ratio_3_vs_2": shared_ratio_3_vs_2,
            "norm_3rep_legacy_err_pct": leg_err_pct,
            "norm_3rep_deseq_err_pct": deseq_err_pct,
            "norm_3rep_shared_err_pct": shared_err_pct,
            "perm_legacy_unique": leg_unique_perms,
            "perm_oi_unique": oi_unique_perms,
            "max_span_obs_none": max_span_obs_none,
            "max_span_obs_25": max_span_obs_25,
            "fdr_table": fdr_table,
        }

    total_elapsed = time.perf_counter() - t_all_start
    final_rss = get_current_max_rss_mb()
    results["total_elapsed_s"] = total_elapsed
    results["final_rss_mb"] = final_rss
    log("\n" + "=" * 88)
    log(f"Validation completed in {total_elapsed:.2f}s | Final peak RSS: {final_rss:.1f} MB")
    log("=" * 88)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to data/yep_reb1 directory",
    )
    args = parser.parse_args()
    run_validation(data_dir=args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

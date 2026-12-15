"""High-speed vectorized GeneTrack peak caller (Albert et al. 2008).

Implements active-island decomposition, exact symmetric Gaussian kernel
smoothing, prefix-sum vectorized read counting, O(M log M) greedy exclusion
with height-first tie-breaking, and numerically stable shifted-coordinate
standard deviation calculation.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
import os
from pathlib import Path
from typing import Callable, TextIO

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d

from genetrack.io import (
    _open_text_write,
    iter_reads_chromosomes,
    write_called_peaks,
    write_scidx,
)
from genetrack.models import CalledPeak, ChromosomeReads

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

_FMT_EXT = {
    "gff": "gff",
    "gff3": "gff",
    "bed": "bed",
    "narrowpeak": "narrowPeak",
    "txt": "txt",
}

_NUMBA_ISLAND_MAX_SPAN = 65_536


def build_gaussian_kernel(sigma: float) -> tuple[NDArray[np.float64], int]:
    """Build the symmetric normalized Gaussian smoothing kernel for ``sigma``.

    Returns ``(kernel, half_width)`` where ``half_width = max(1, int(round(5 * sigma)))``
    and ``kernel`` has length ``2 * half_width + 1``.
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    half_width = max(1, int(round(5.0 * sigma)))
    x = np.arange(-half_width, half_width + 1, dtype=np.float64)
    norm = math.sqrt(2.0 * math.pi) * sigma
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma)) / norm
    return kernel, half_width


def _smooth_1d(arr: NDArray[np.float64], kernel: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convolve a 1D signal with a symmetric odd-length kernel (zero-padded)."""
    if arr.size <= 4096:
        return np.convolve(arr, kernel, mode="same")
    return convolve1d(arr, kernel, mode="constant", cval=0.0)


def _write_bedgraph_segment(
    fh: TextIO,
    chrom: str,
    start_coord: int,
    smoothed: NDArray[np.float64],
    min_val: float = 1e-6,
) -> None:
    """Write non-zero smoothed values from a 1D segment as bedGraph lines."""
    nz = np.flatnonzero(smoothed >= min_val)
    if nz.size == 0:
        return
    coords = nz + start_coord
    valid = coords >= 1
    if not np.all(valid):
        nz = nz[valid]
        coords = coords[valid]
        if nz.size == 0:
            return
    vals = smoothed[nz]
    fh.writelines(
        f"{chrom}\t{int(c) - 1}\t{int(c)}\t{float(v):.6g}\n"
        for c, v in zip(coords, vals)
    )


if _HAS_NUMBA:

    @njit(cache=True)
    def _nb_bisect_left(arr: NDArray[np.int64], lo: int, hi: int, x: int) -> int:
        while lo < hi:
            mid = (lo + hi) >> 1
            if arr[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @njit(cache=True)
    def _nb_bisect_right(arr: NDArray[np.int64], lo: int, hi: int, x: int) -> int:
        while lo < hi:
            mid = (lo + hi) >> 1
            if x < arr[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    @njit(cache=True)
    def _nb_cand_before(
        a: int,
        b: int,
        cand_h: NDArray[np.float64],
        cand_v: NDArray[np.float64],
        cand_p: NDArray[np.int64],
        legacy_exclusion: bool,
    ) -> bool:
        if legacy_exclusion:
            if cand_v[a] != cand_v[b]:
                return cand_v[a] > cand_v[b]
            if cand_h[a] != cand_h[b]:
                return cand_h[a] > cand_h[b]
            return cand_p[a] < cand_p[b]
        if cand_h[a] != cand_h[b]:
            return cand_h[a] > cand_h[b]
        if cand_v[a] != cand_v[b]:
            return cand_v[a] > cand_v[b]
        return cand_p[a] < cand_p[b]

    @njit(cache=True)
    def _nb_mergesort_order(
        m: int,
        cand_h: NDArray[np.float64],
        cand_v: NDArray[np.float64],
        cand_p: NDArray[np.int64],
        legacy_exclusion: bool,
    ) -> NDArray[np.int64]:
        order = np.arange(m, dtype=np.int64)
        tmp = np.empty(m, dtype=np.int64)
        width = 1
        while width < m:
            left = 0
            while left < m:
                mid = left + width
                if mid > m:
                    mid = m
                right = left + (width << 1)
                if right > m:
                    right = m
                i = left
                j = mid
                k = left
                while i < mid and j < right:
                    if _nb_cand_before(
                        order[i], order[j], cand_h, cand_v, cand_p, legacy_exclusion
                    ):
                        tmp[k] = order[i]
                        i += 1
                    else:
                        tmp[k] = order[j]
                        j += 1
                    k += 1
                while i < mid:
                    tmp[k] = order[i]
                    i += 1
                    k += 1
                while j < right:
                    tmp[k] = order[j]
                    j += 1
                    k += 1
                for idx in range(left, right):
                    order[idx] = tmp[idx]
                left += width << 1
            width <<= 1
        return order

    @njit(cache=True)
    def _call_small_islands_numba(
        pos: NDArray[np.int64],
        cnt: NDArray[np.int64],
        isl_starts: NDArray[np.int64],
        isl_ends: NDArray[np.int64],
        kernel: NDArray[np.float64],
        half_width: int,
        exclusion: int,
        pos_w: int,
        neg_w: int,
        min_reads: float,
        legacy_exclusion: bool,
        max_span: int,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        int,
        NDArray[np.int64],
        int,
    ]:
        """Fast JIT processor for active islands with span <= max_span.

        Returns surviving peak arrays plus indices of any larger islands deferred
        to the chunked SciPy/NumPy path.
        """
        n_isl = isl_starts.size
        klen = kernel.size
        pad = half_width + 1
        excl_half = exclusion // 2

        max_buf = max_span + 2 * pad
        smoothed = np.zeros(max_buf, dtype=np.float64)

        # Output buffers (grown dynamically if needed)
        cap = max(1024, n_isl * 2)
        out_idx = np.empty(cap, dtype=np.int64)
        out_val = np.empty(cap, dtype=np.float64)
        out_sd = np.empty(cap, dtype=np.float64)
        out_h = np.empty(cap, dtype=np.float64)
        n_out = 0

        deferred = np.empty(n_isl, dtype=np.int64)
        n_def = 0

        for isl_i in range(n_isl):
            s_i = int(isl_starts[isl_i])
            e_i = int(isl_ends[isl_i])
            lo = int(pos[s_i])
            hi = int(pos[e_i - 1])
            span = hi - lo + 1

            if span > max_span:
                deferred[n_def] = isl_i
                n_def += 1
                continue

            buf_len = span + 2 * pad
            for b in range(buf_len):
                smoothed[b] = 0.0

            # Exact linear scatter-convolution: O(n_reads_in_island * klen)
            for r in range(s_i, e_i):
                w = float(cnt[r])
                base_off = int(pos[r]) - lo + 1  # (pos[r] - lo + pad) - half_width
                for k in range(klen):
                    smoothed[base_off + k] += w * kernel[k]

            # Count local maxima first, then extract
            n_cand = 0
            for b in range(1, buf_len - 1):
                v = smoothed[b]
                if v > 0.0 and v >= smoothed[b - 1] and v >= smoothed[b + 1]:
                    n_cand += 1

            if n_cand == 0:
                continue

            # Prefix sum for this island
            n_pts = e_i - s_i
            prefix = np.empty(n_pts + 1, dtype=np.int64)
            prefix[0] = 0
            acc = 0
            for r in range(n_pts):
                acc += int(cnt[s_i + r])
                prefix[r + 1] = acc

            # Fast path for single-candidate island (common case in ChIP-exo)
            if n_cand == 1:
                p_coord = 0
                h_val = 0.0
                for b in range(1, buf_len - 1):
                    v = smoothed[b]
                    if v > 0.0 and v >= smoothed[b - 1] and v >= smoothed[b + 1]:
                        p_coord = b - pad + lo
                        h_val = v
                        break

                l_abs = _nb_bisect_left(pos, s_i, e_i, p_coord - neg_w)
                r_abs = _nb_bisect_right(pos, s_i, e_i, p_coord + pos_w)
                val = float(prefix[r_abs - s_i] - prefix[l_abs - s_i])
                if val > min_reads:
                    if val <= 0.0 or r_abs <= l_abs:
                        sd = 0.0
                    else:
                        sum_wd = 0.0
                        for r in range(l_abs, r_abs):
                            sum_wd += float(cnt[r]) * float(pos[r] - p_coord)
                        mu = sum_wd / val
                        var_acc = 0.0
                        for r in range(l_abs, r_abs):
                            diff = float(pos[r] - p_coord) - mu
                            var_acc += float(cnt[r]) * diff * diff
                        var = var_acc / val
                        sd = math.sqrt(var) if var > 0.0 else 0.0

                    if n_out >= cap:
                        new_cap = cap * 2
                        tmp_idx = np.empty(new_cap, dtype=np.int64)
                        tmp_val = np.empty(new_cap, dtype=np.float64)
                        tmp_sd = np.empty(new_cap, dtype=np.float64)
                        tmp_h = np.empty(new_cap, dtype=np.float64)
                        tmp_idx[:n_out] = out_idx[:n_out]
                        tmp_val[:n_out] = out_val[:n_out]
                        tmp_sd[:n_out] = out_sd[:n_out]
                        tmp_h[:n_out] = out_h[:n_out]
                        out_idx, out_val, out_sd, out_h = tmp_idx, tmp_val, tmp_sd, tmp_h
                        cap = new_cap
                    out_idx[n_out] = p_coord
                    out_val[n_out] = val
                    out_sd[n_out] = sd
                    out_h[n_out] = h_val
                    n_out += 1
                continue

            # Multi-candidate island: extract all candidates, run O(M log M) greedy exclusion
            cand_p = np.empty(n_cand, dtype=np.int64)
            cand_h = np.empty(n_cand, dtype=np.float64)
            cand_v = np.empty(n_cand, dtype=np.float64)
            cand_l = np.empty(n_cand, dtype=np.int64)
            cand_r = np.empty(n_cand, dtype=np.int64)

            ci = 0
            for b in range(1, buf_len - 1):
                v = smoothed[b]
                if v > 0.0 and v >= smoothed[b - 1] and v >= smoothed[b + 1]:
                    pc = b - pad + lo
                    cand_p[ci] = pc
                    cand_h[ci] = v
                    l_abs = _nb_bisect_left(pos, s_i, e_i, pc - neg_w)
                    r_abs = _nb_bisect_right(pos, s_i, e_i, pc + pos_w)
                    cand_l[ci] = l_abs
                    cand_r[ci] = r_abs
                    cand_v[ci] = float(prefix[r_abs - s_i] - prefix[l_abs - s_i])
                    ci += 1

            order = _nb_mergesort_order(n_cand, cand_h, cand_v, cand_p, legacy_exclusion)
            dead = np.zeros(n_cand, dtype=np.uint8)

            for oi in range(n_cand):
                idx_i = int(order[oi])
                if dead[idx_i] != 0:
                    continue
                p_coord = int(cand_p[idx_i])
                ex_l = _nb_bisect_left(cand_p, 0, n_cand, p_coord - excl_half)
                ex_r = _nb_bisect_right(cand_p, 0, n_cand, p_coord + excl_half)
                for d_i in range(ex_l, ex_r):
                    dead[d_i] = 1

                val = cand_v[idx_i]
                if val <= min_reads:
                    continue

                l_abs = int(cand_l[idx_i])
                r_abs = int(cand_r[idx_i])
                if val <= 0.0 or r_abs <= l_abs:
                    sd = 0.0
                else:
                    sum_wd = 0.0
                    for r in range(l_abs, r_abs):
                        sum_wd += float(cnt[r]) * float(pos[r] - p_coord)
                    mu = sum_wd / val
                    var_acc = 0.0
                    for r in range(l_abs, r_abs):
                        diff = float(pos[r] - p_coord) - mu
                        var_acc += float(cnt[r]) * diff * diff
                    var = var_acc / val
                    sd = math.sqrt(var) if var > 0.0 else 0.0

                if n_out >= cap:
                    new_cap = cap * 2
                    tmp_idx = np.empty(new_cap, dtype=np.int64)
                    tmp_val = np.empty(new_cap, dtype=np.float64)
                    tmp_sd = np.empty(new_cap, dtype=np.float64)
                    tmp_h = np.empty(new_cap, dtype=np.float64)
                    tmp_idx[:n_out] = out_idx[:n_out]
                    tmp_val[:n_out] = out_val[:n_out]
                    tmp_sd[:n_out] = out_sd[:n_out]
                    tmp_h[:n_out] = out_h[:n_out]
                    out_idx, out_val, out_sd, out_h = tmp_idx, tmp_val, tmp_sd, tmp_h
                    cap = new_cap
                out_idx[n_out] = p_coord
                out_val[n_out] = val
                out_sd[n_out] = sd
                out_h[n_out] = cand_h[idx_i]
                n_out += 1

        return out_idx, out_val, out_sd, out_h, n_out, deferred, n_def


def _call_peaks_strand(
    chrom: str,
    strand: str,
    pos: NDArray[np.int64],
    cnt: NDArray[np.int64],
    *,
    kernel: NDArray[np.float64],
    half_width: int,
    exclusion: int,
    pos_w: int,
    neg_w: int,
    min_reads: float,
    legacy_exclusion: bool,
    chunk_size_bp: int,
    bedgraph_cb: Callable[[int, NDArray[np.float64]], None] | None = None,
    _use_numba: bool = True,
) -> list[CalledPeak]:
    """Call peaks on one strand using active-island decomposition and O(M log M) exclusion."""
    n_pos = pos.size
    if n_pos == 0:
        return []

    excl_half = exclusion // 2
    max_w = max(pos_w, neg_w)
    pad = half_width + 1
    gap_threshold = 2 * half_width + exclusion + max_w + 4

    # Split sorted sparse coordinates into independent active islands
    if n_pos > 1:
        splits = np.flatnonzero((pos[1:] - pos[:-1]) > gap_threshold) + 1
        isl_starts = np.empty(splits.size + 1, dtype=np.int64)
        isl_ends = np.empty(splits.size + 1, dtype=np.int64)
        isl_starts[0] = 0
        isl_starts[1:] = splits
        isl_ends[:-1] = splits
        isl_ends[-1] = n_pos
    else:
        isl_starts = np.array([0], dtype=np.int64)
        isl_ends = np.array([1], dtype=np.int64)

    peaks: list[CalledPeak] = []
    deferred_indices: NDArray[np.int64]

    # Fast Numba batch processor for all small/medium islands when bedGraph is not requested
    if _use_numba and _HAS_NUMBA and bedgraph_cb is None:
        max_nb_span = min(_NUMBA_ISLAND_MAX_SPAN, chunk_size_bp)
        out_idx, out_val, out_sd, out_h, n_out, deferred, n_def = (
            _call_small_islands_numba(
                pos,
                cnt,
                isl_starts,
                isl_ends,
                kernel,
                half_width,
                exclusion,
                pos_w,
                neg_w,
                float(min_reads),
                bool(legacy_exclusion),
                max_nb_span,
            )
        )
        if n_out > 0:
            p_indices = out_idx[:n_out].tolist()
            p_vals = out_val[:n_out].tolist()
            p_sds = out_sd[:n_out].tolist()
            p_hs = out_h[:n_out].tolist()
            peaks.extend(
                CalledPeak(
                    chrom=chrom,
                    strand=strand,
                    index=pc,
                    start=max(1, pc - neg_w),
                    end=pc + pos_w,
                    value=val,
                    stddev=sd,
                    height=h,
                )
                for pc, val, sd, h in zip(p_indices, p_vals, p_sds, p_hs)
            )
        if n_def == 0:
            return peaks
        deferred_indices = deferred[:n_def]
    else:
        deferred_indices = np.arange(isl_starts.size, dtype=np.int64)

    overlap = half_width + exclusion + max_w + 4

    for isl_i in deferred_indices.tolist():
        s_idx = int(isl_starts[isl_i])
        e_idx = int(isl_ends[isl_i])
        isl_pos = pos[s_idx:e_idx]
        isl_cnt = cnt[s_idx:e_idx]
        lo = int(isl_pos[0])
        hi = int(isl_pos[-1])
        span = hi - lo + 1

        if span <= chunk_size_bp:
            buf_len = span + 2 * pad
            raw = np.zeros(buf_len, dtype=np.float64)
            raw[isl_pos - lo + pad] = isl_cnt
            smoothed = _smooth_1d(raw, kernel)

            if bedgraph_cb is not None:
                bedgraph_cb(lo - half_width, smoothed[1:-1])

            mid = smoothed[1:-1]
            is_max = (mid >= smoothed[:-2]) & (mid >= smoothed[2:]) & (mid > 0.0)
            rel_idx = np.flatnonzero(is_max)
            if rel_idx.size == 0:
                continue
            cand_pos = rel_idx.astype(np.int64) + (lo - pad + 1)
            cand_height = mid[rel_idx]
        else:
            # Sub-chunk ultra-wide island with half-open [proc_start, proc_end) ownership
            # so every coordinate is evaluated with exact full-island smoothing context
            # and counted exactly once, then excluded globally across the island.
            cand_pos_parts: list[NDArray[np.int64]] = []
            cand_h_parts: list[NDArray[np.float64]] = []

            proc_lo = lo - half_width
            proc_hi_excl = hi + half_width + 1

            for proc_start in range(proc_lo, proc_hi_excl, chunk_size_bp):
                proc_end = min(proc_hi_excl, proc_start + chunk_size_bp)
                win_lo = proc_start - overlap
                win_hi = proc_end - 1 + overlap

                r_left = int(np.searchsorted(isl_pos, win_lo, side="left"))
                r_right = int(np.searchsorted(isl_pos, win_hi, side="right"))
                if r_right <= r_left:
                    continue

                buf_lo = win_lo - pad
                buf_len = (win_hi - win_lo + 1) + 2 * pad
                raw = np.zeros(buf_len, dtype=np.float64)
                raw[isl_pos[r_left:r_right] - buf_lo] = isl_cnt[r_left:r_right]
                smoothed = _smooth_1d(raw, kernel)

                k0 = proc_start - buf_lo
                k1 = proc_end - buf_lo
                seg_mid = smoothed[k0:k1]
                seg_left = smoothed[k0 - 1 : k1 - 1]
                seg_right = smoothed[k0 + 1 : k1 + 1]

                if bedgraph_cb is not None:
                    bedgraph_cb(proc_start, seg_mid)

                is_max = (seg_mid >= seg_left) & (seg_mid >= seg_right) & (seg_mid > 0.0)
                rel_idx = np.flatnonzero(is_max)
                if rel_idx.size > 0:
                    cand_pos_parts.append(rel_idx.astype(np.int64) + proc_start)
                    cand_h_parts.append(seg_mid[rel_idx].copy())

            if not cand_pos_parts:
                continue
            cand_pos = (
                cand_pos_parts[0]
                if len(cand_pos_parts) == 1
                else np.concatenate(cand_pos_parts)
            )
            cand_height = (
                cand_h_parts[0]
                if len(cand_h_parts) == 1
                else np.concatenate(cand_h_parts)
            )

        # Vectorized prefix-sum read counting in [p - neg_w, p + pos_w]
        n_pts = isl_pos.size
        prefix = np.empty(n_pts + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(isl_cnt, out=prefix[1:])

        left_idx = np.searchsorted(isl_pos, cand_pos - neg_w, side="left")
        right_idx = np.searchsorted(isl_pos, cand_pos + pos_w, side="right")
        cand_val = (prefix[right_idx] - prefix[left_idx]).astype(np.float64)

        # O(M log M) Greedy Exclusion
        m = cand_pos.size
        if legacy_exclusion:
            order = np.lexsort((cand_pos, -cand_height, -cand_val))
        else:
            order = np.lexsort((cand_pos, -cand_val, -cand_height))

        dead = np.zeros(m, dtype=np.bool_)
        cand_pos_list = cand_pos.tolist()
        kept: list[int] = []

        for idx_i in order.tolist():
            if dead[idx_i]:
                continue
            kept.append(idx_i)
            p_coord = cand_pos_list[idx_i]
            ex_l = bisect_left(cand_pos_list, p_coord - excl_half)
            ex_r = bisect_right(cand_pos_list, p_coord + excl_half)
            dead[ex_l:ex_r] = True

        # Filter value > min_reads and compute numerically stable stddev for survivors only
        for idx_i in kept:
            val = float(cand_val[idx_i])
            if val <= min_reads:
                continue

            p_coord = cand_pos_list[idx_i]
            l_i = int(left_idx[idx_i])
            r_i = int(right_idx[idx_i])

            if val <= 0.0 or r_i <= l_i:
                sd = 0.0
            else:
                d = (isl_pos[l_i:r_i] - p_coord).astype(np.float64)
                w = isl_cnt[l_i:r_i].astype(np.float64)
                mu = float(np.dot(w, d)) / val
                diff = d - mu
                var = float(np.dot(w, diff * diff)) / val
                sd = math.sqrt(var) if var > 0.0 else 0.0

            start = max(1, p_coord - neg_w)
            end = p_coord + pos_w
            peaks.append(
                CalledPeak(
                    chrom=chrom,
                    strand=strand,
                    index=p_coord,
                    start=start,
                    end=end,
                    value=val,
                    stddev=sd,
                    height=float(cand_height[idx_i]),
                )
            )

    return peaks


def call_peaks_chromosome(
    chrom_reads: ChromosomeReads,
    *,
    sigma: float = 5.0,
    exclusion: int = 20,
    up_width: int = 0,
    down_width: int = 0,
    min_reads: float = 1.0,
    legacy_exclusion: bool = False,
    chunk_size_bp: int = 10_000_000,
) -> list[CalledPeak]:
    """Call strand-specific GeneTrack peaks on a single chromosome."""
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if exclusion < 0:
        raise ValueError(f"exclusion must be >= 0, got {exclusion}")
    if up_width < 0 or down_width < 0:
        raise ValueError("up_width and down_width must be >= 0")
    if chunk_size_bp <= 0:
        raise ValueError(f"chunk_size_bp must be > 0, got {chunk_size_bp}")

    kernel, half_width = build_gaussian_kernel(sigma)
    excl_half = exclusion // 2
    fwd_pos_w = down_width if down_width > 0 else excl_half
    fwd_neg_w = up_width if up_width > 0 else excl_half
    # Swap upstream/downstream widths on the reverse (-) strand
    rev_pos_w, rev_neg_w = fwd_neg_w, fwd_pos_w

    peaks: list[CalledPeak] = []
    if chrom_reads.fwd_pos.size > 0:
        peaks.extend(
            _call_peaks_strand(
                chrom_reads.chrom,
                "+",
                chrom_reads.fwd_pos,
                chrom_reads.fwd_cnt,
                kernel=kernel,
                half_width=half_width,
                exclusion=exclusion,
                pos_w=fwd_pos_w,
                neg_w=fwd_neg_w,
                min_reads=min_reads,
                legacy_exclusion=legacy_exclusion,
                chunk_size_bp=chunk_size_bp,
            )
        )
    if chrom_reads.rev_pos.size > 0:
        peaks.extend(
            _call_peaks_strand(
                chrom_reads.chrom,
                "-",
                chrom_reads.rev_pos,
                chrom_reads.rev_cnt,
                kernel=kernel,
                half_width=half_width,
                exclusion=exclusion,
                pos_w=rev_pos_w,
                neg_w=rev_neg_w,
                min_reads=min_reads,
                legacy_exclusion=legacy_exclusion,
                chunk_size_bp=chunk_size_bp,
            )
        )

    peaks.sort(key=lambda p: (p.start, p.end, p.strand))
    return peaks


def _format_param_num(val: float | int) -> str:
    if isinstance(val, int) or val == int(val):
        return str(int(val))
    return f"{val:g}"


def _derive_default_output_path(
    input_path: Path,
    *,
    sigma: float,
    exclusion: int,
    up_width: int,
    down_width: int,
    min_reads: float,
    fmt: str,
) -> Path:
    """Derive default output path using `os.path.splitext` (preserving multi-dot basenames)."""
    name = input_path.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    base, _ext = os.path.splitext(name)

    norm_fmt = fmt.lower()
    if norm_fmt not in _FMT_EXT:
        raise ValueError(
            f"Unsupported peak output format {fmt!r}; expected one of {tuple(_FMT_EXT)}"
        )
    out_ext = _FMT_EXT[norm_fmt]

    ud_part = ""
    if up_width > 0 or down_width > 0:
        ud_part = f"u{up_width}d{down_width}"
    tag = (
        f"s{_format_param_num(sigma)}"
        f"e{exclusion}"
        f"{ud_part}"
        f"F{_format_param_num(min_reads)}"
    )
    return input_path.parent / f"{base}_{tag}.{out_ext}"


def _strip_all_known_output_ext(path: Path) -> Path:
    """Return path without `.gz` and its final format extension (preserving multi-dot stems)."""
    name = path.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    stem, _ext = os.path.splitext(name)
    return path.parent / stem


def call_peaks_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    sigma: float = 5.0,
    exclusion: int = 20,
    up_width: int = 0,
    down_width: int = 0,
    min_reads: float = 1.0,
    fmt: str = "gff",
    write_bedgraph: bool = False,
    export_idx: str | Path | None = None,
    legacy_exclusion: bool = False,
    threads: int = 1,
    **bam_kwargs,
) -> tuple[Path, list[CalledPeak]]:
    """Call GeneTrack peaks directly from a BAM/CRAM/SAM/IDX/GFF/BED file and write output.

    Returns ``(output_path, peaks)``.
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if exclusion < 0:
        raise ValueError(f"exclusion must be >= 0, got {exclusion}")
    if up_width < 0 or down_width < 0:
        raise ValueError("up_width and down_width must be >= 0")

    in_path = Path(input_path)
    if output_path is None:
        out_path = _derive_default_output_path(
            in_path,
            sigma=sigma,
            exclusion=exclusion,
            up_width=up_width,
            down_width=down_width,
            min_reads=min_reads,
            fmt=fmt,
        )
    else:
        out_path = Path(output_path)

    kernel, half_width = build_gaussian_kernel(sigma)
    excl_half = exclusion // 2
    fwd_pos_w = down_width if down_width > 0 else excl_half
    fwd_neg_w = up_width if up_width > 0 else excl_half
    rev_pos_w, rev_neg_w = fwd_neg_w, fwd_pos_w

    chunk_size_bp = int(bam_kwargs.pop("chunk_size_bp", 10_000_000))
    if chunk_size_bp <= 0:
        raise ValueError(f"chunk_size_bp must be > 0, got {chunk_size_bp}")

    all_peaks: list[CalledPeak] = []
    exported_reads: list[ChromosomeReads] | None = [] if export_idx is not None else None

    bg_plus_fh: TextIO | None = None
    bg_minus_fh: TextIO | None = None
    try:
        if write_bedgraph:
            stem_path = _strip_all_known_output_ext(out_path)
            bg_plus_path = Path(f"{stem_path}_plus.bedGraph")
            bg_minus_path = Path(f"{stem_path}_minus.bedGraph")
            bg_plus_fh = _open_text_write(bg_plus_path)
            bg_minus_fh = _open_text_write(bg_minus_path)
            bg_plus_fh.write(
                f'track type=bedGraph name="{stem_path.name}_plus" '
                f'description="GeneTrack smoothed (+) signal"\n'
            )
            bg_minus_fh.write(
                f'track type=bedGraph name="{stem_path.name}_minus" '
                f'description="GeneTrack smoothed (-) signal"\n'
            )

        for cr in iter_reads_chromosomes(in_path, threads=threads, **bam_kwargs):
            if exported_reads is not None:
                exported_reads.append(cr)

            chrom_peaks: list[CalledPeak] = []
            if cr.fwd_pos.size > 0:
                plus_cb = (
                    (lambda sc, arr, _c=cr.chrom, _fh=bg_plus_fh: _write_bedgraph_segment(_fh, _c, sc, arr))
                    if bg_plus_fh is not None
                    else None
                )
                chrom_peaks.extend(
                    _call_peaks_strand(
                        cr.chrom,
                        "+",
                        cr.fwd_pos,
                        cr.fwd_cnt,
                        kernel=kernel,
                        half_width=half_width,
                        exclusion=exclusion,
                        pos_w=fwd_pos_w,
                        neg_w=fwd_neg_w,
                        min_reads=min_reads,
                        legacy_exclusion=legacy_exclusion,
                        chunk_size_bp=chunk_size_bp,
                        bedgraph_cb=plus_cb,
                    )
                )

            if cr.rev_pos.size > 0:
                minus_cb = (
                    (lambda sc, arr, _c=cr.chrom, _fh=bg_minus_fh: _write_bedgraph_segment(_fh, _c, sc, arr))
                    if bg_minus_fh is not None
                    else None
                )
                chrom_peaks.extend(
                    _call_peaks_strand(
                        cr.chrom,
                        "-",
                        cr.rev_pos,
                        cr.rev_cnt,
                        kernel=kernel,
                        half_width=half_width,
                        exclusion=exclusion,
                        pos_w=rev_pos_w,
                        neg_w=rev_neg_w,
                        min_reads=min_reads,
                        legacy_exclusion=legacy_exclusion,
                        chunk_size_bp=chunk_size_bp,
                        bedgraph_cb=minus_cb,
                    )
                )

            chrom_peaks.sort(key=lambda p: (p.start, p.end, p.strand))
            all_peaks.extend(chrom_peaks)
    finally:
        if bg_plus_fh is not None:
            bg_plus_fh.close()
        if bg_minus_fh is not None:
            bg_minus_fh.close()

    if export_idx is not None and exported_reads is not None:
        write_scidx(exported_reads, export_idx, include_header=True)

    write_called_peaks(all_peaks, out_path, fmt=fmt)
    return out_path, all_peaks

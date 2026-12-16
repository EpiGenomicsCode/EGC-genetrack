"""High-speed vectorized GeneTrack peak caller (Albert et al. 2008).

Implements active-island decomposition, exact symmetric Gaussian kernel
smoothing, prefix-sum vectorized read counting, O(M log M) greedy exclusion
with height-first tie-breaking, and numerically stable shifted-coordinate
standard deviation calculation.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Iterator, TextIO

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d

from genetrack.io import (
    PeakStreamWriter,
    ScIdxStreamWriter,
    _open_text_write,
    iter_reads_chromosomes,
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
_WIDE_ISLAND_MAX_CONV_BP = 2_000_000
_WIDE_ISLAND_CAND_FLUSH = 150_000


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
                if cand_v[idx_i] > min_reads:
                    dead[idx_i] = 2

            for ci in range(n_cand):
                if dead[ci] != 2:
                    continue
                p_coord = int(cand_p[ci])
                val = cand_v[ci]
                l_abs = int(cand_l[ci])
                r_abs = int(cand_r[ci])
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
                out_h[n_out] = cand_h[ci]
                n_out += 1

        return out_idx, out_val, out_sd, out_h, n_out, deferred, n_def

    @njit(cache=True)
    def _exclude_and_score_candidates_numba(
        cand_pos: NDArray[np.int64],
        cand_height: NDArray[np.float64],
        isl_pos: NDArray[np.int64],
        isl_cnt: NDArray[np.int64],
        excl_half: int,
        neg_w: int,
        pos_w: int,
        min_reads: float,
        legacy_exclusion: bool,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Run read counting, greedy exclusion, min_reads filter, and stddev in compiled Numba."""
        m = cand_pos.size
        if m == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        n_pts = isl_pos.size
        cand_v = np.empty(m, dtype=np.float64)

        # Sliding-window exact read sum in [p - neg_w, p + pos_w] without a prefix array
        l_ptr = 0
        r_ptr = 0
        win_sum = 0
        for ci in range(m):
            pc = int(cand_pos[ci])
            w_lo = pc - neg_w
            w_hi = pc + pos_w
            while r_ptr < n_pts and isl_pos[r_ptr] <= w_hi:
                win_sum += int(isl_cnt[r_ptr])
                r_ptr += 1
            while l_ptr < r_ptr and isl_pos[l_ptr] < w_lo:
                win_sum -= int(isl_cnt[l_ptr])
                l_ptr += 1
            cand_v[ci] = float(win_sum)

        # Decompose into independent exclusion components (gap > excl_half) for
        # exact global parity with minimal temporary sort memory.
        dead = np.zeros(m, dtype=np.uint8)
        n_out = 0
        comp_s = 0
        while comp_s < m:
            comp_e = comp_s + 1
            while comp_e < m and (cand_pos[comp_e] - cand_pos[comp_e - 1]) <= excl_half:
                comp_e += 1
            comp_len = comp_e - comp_s
            if comp_len == 1:
                if cand_v[comp_s] > min_reads:
                    dead[comp_s] = 2
                    n_out += 1
            else:
                sub_p = cand_pos[comp_s:comp_e]
                sub_h = cand_height[comp_s:comp_e]
                sub_v = cand_v[comp_s:comp_e]
                order = _nb_mergesort_order(
                    comp_len, sub_h, sub_v, sub_p, legacy_exclusion
                )
                for oi in range(comp_len):
                    loc_i = int(order[oi])
                    glob_i = comp_s + loc_i
                    if dead[glob_i] != 0:
                        continue
                    p_coord = int(sub_p[loc_i])
                    ex_l = _nb_bisect_left(sub_p, 0, comp_len, p_coord - excl_half)
                    ex_r = _nb_bisect_right(sub_p, 0, comp_len, p_coord + excl_half)
                    for d_i in range(comp_s + ex_l, comp_s + ex_r):
                        dead[d_i] = 1
                    if sub_v[loc_i] > min_reads:
                        dead[glob_i] = 2
                        n_out += 1
            comp_s = comp_e

        out_idx = np.empty(n_out, dtype=np.int64)
        out_val = np.empty(n_out, dtype=np.float64)
        out_sd = np.empty(n_out, dtype=np.float64)
        out_h = np.empty(n_out, dtype=np.float64)
        if n_out == 0:
            return out_idx, out_val, out_sd, out_h

        # Score surviving peaks in ascending coordinate order via two-pointer window scan
        l_ptr = 0
        r_ptr = 0
        oi = 0
        for ci in range(m):
            if dead[ci] != 2:
                continue
            p_coord = int(cand_pos[ci])
            val = cand_v[ci]
            w_lo = p_coord - neg_w
            w_hi = p_coord + pos_w
            while r_ptr < n_pts and isl_pos[r_ptr] <= w_hi:
                r_ptr += 1
            while l_ptr < r_ptr and isl_pos[l_ptr] < w_lo:
                l_ptr += 1

            if val <= 0.0 or r_ptr <= l_ptr:
                sd = 0.0
            else:
                sum_wd = 0.0
                for r in range(l_ptr, r_ptr):
                    sum_wd += float(isl_cnt[r]) * float(isl_pos[r] - p_coord)
                mu = sum_wd / val
                var_acc = 0.0
                for r in range(l_ptr, r_ptr):
                    diff = float(isl_pos[r] - p_coord) - mu
                    var_acc += float(isl_cnt[r]) * diff * diff
                var = var_acc / val
                sd = math.sqrt(var) if var > 0.0 else 0.0

            out_idx[oi] = p_coord
            out_val[oi] = val
            out_sd[oi] = sd
            out_h[oi] = cand_height[ci]
            oi += 1

        return out_idx, out_val, out_sd, out_h

    @njit(cache=True)
    def _find_active_islands_numba(
        pos: NDArray[np.int64],
        gap_threshold: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        n = pos.size
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        n_isl = 1
        for i in range(1, n):
            if pos[i] - pos[i - 1] > gap_threshold:
                n_isl += 1
        starts = np.empty(n_isl, dtype=np.int64)
        ends = np.empty(n_isl, dtype=np.int64)
        starts[0] = 0
        k = 0
        for i in range(1, n):
            if pos[i] - pos[i - 1] > gap_threshold:
                ends[k] = i
                k += 1
                starts[k] = i
        ends[k] = n
        return starts, ends

    @njit(cache=True)
    def _merge_strand_peaks_chunk_numba(
        f_idx: NDArray[np.int64],
        f_val: NDArray[np.float64],
        f_sd: NDArray[np.float64],
        f_h: NDArray[np.float64],
        fi: int,
        fwd_neg_w: int,
        fwd_pos_w: int,
        r_idx: NDArray[np.int64],
        r_val: NDArray[np.float64],
        r_sd: NDArray[np.float64],
        r_h: NDArray[np.float64],
        ri: int,
        rev_neg_w: int,
        rev_pos_w: int,
        out_strand: NDArray[np.uint8],
        out_idx: NDArray[np.int64],
        out_start: NDArray[np.int64],
        out_end: NDArray[np.int64],
        out_val: NDArray[np.float64],
        out_sd: NDArray[np.float64],
        out_h: NDArray[np.float64],
        max_rows: int,
    ) -> tuple[int, int, int]:
        """Merge sorted (+) and (-) chunks up to `max_rows` or until either chunk exhausts."""
        nf = f_idx.size
        nr = r_idx.size
        n = 0
        while n < max_rows and fi < nf and ri < nr:
            fp = f_idx[fi]
            fs = fp - fwd_neg_w
            if fs < 1:
                fs = 1
            fe = fp + fwd_pos_w

            rp = r_idx[ri]
            rs = rp - rev_neg_w
            if rs < 1:
                rs = 1
            re = rp + rev_pos_w

            if fs < rs or (fs == rs and fe <= re):
                out_strand[n] = 0
                out_idx[n] = fp
                out_start[n] = fs
                out_end[n] = fe
                out_val[n] = f_val[fi]
                out_sd[n] = f_sd[fi]
                out_h[n] = f_h[fi]
                fi += 1
            else:
                out_strand[n] = 1
                out_idx[n] = rp
                out_start[n] = rs
                out_end[n] = re
                out_val[n] = r_val[ri]
                out_sd[n] = r_sd[ri]
                out_h[n] = r_h[ri]
                ri += 1
            n += 1
        return fi, ri, n


def _merge_strand_peaks_chunk_python(
    f_idx: NDArray[np.int64],
    f_val: NDArray[np.float64],
    f_sd: NDArray[np.float64],
    f_h: NDArray[np.float64],
    fi: int,
    fwd_neg_w: int,
    fwd_pos_w: int,
    r_idx: NDArray[np.int64],
    r_val: NDArray[np.float64],
    r_sd: NDArray[np.float64],
    r_h: NDArray[np.float64],
    ri: int,
    rev_neg_w: int,
    rev_pos_w: int,
    out_strand: NDArray[np.uint8],
    out_idx: NDArray[np.int64],
    out_start: NDArray[np.int64],
    out_end: NDArray[np.int64],
    out_val: NDArray[np.float64],
    out_sd: NDArray[np.float64],
    out_h: NDArray[np.float64],
    max_rows: int,
) -> tuple[int, int, int]:
    """Merge sorted (+) and (-) chunks up to `max_rows` or until either chunk exhausts."""
    nf = f_idx.size
    nr = r_idx.size
    n = 0
    while n < max_rows and fi < nf and ri < nr:
        fp = int(f_idx[fi])
        fs = fp - fwd_neg_w
        if fs < 1:
            fs = 1
        fe = fp + fwd_pos_w

        rp = int(r_idx[ri])
        rs = rp - rev_neg_w
        if rs < 1:
            rs = 1
        re = rp + rev_pos_w

        if fs < rs or (fs == rs and fe <= re):
            out_strand[n] = 0
            out_idx[n] = fp
            out_start[n] = fs
            out_end[n] = fe
            out_val[n] = f_val[fi]
            out_sd[n] = f_sd[fi]
            out_h[n] = f_h[fi]
            fi += 1
        else:
            out_strand[n] = 1
            out_idx[n] = rp
            out_start[n] = rs
            out_end[n] = re
            out_val[n] = r_val[ri]
            out_sd[n] = r_sd[ri]
            out_h[n] = r_h[ri]
            ri += 1
        n += 1
    return fi, ri, n


def _exclude_and_score_candidates_python(
    cand_pos: NDArray[np.int64],
    cand_height: NDArray[np.float64],
    isl_pos: NDArray[np.int64],
    isl_cnt: NDArray[np.int64],
    excl_half: int,
    neg_w: int,
    pos_w: int,
    min_reads: float,
    legacy_exclusion: bool,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Pure-NumPy/Python fallback for candidate read counting, greedy exclusion, and stddev."""
    m = cand_pos.size
    if m == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    n_pts = isl_pos.size
    prefix = np.empty(n_pts + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(isl_cnt, out=prefix[1:])

    left_idx = np.searchsorted(isl_pos, cand_pos - neg_w, side="left")
    right_idx = np.searchsorted(isl_pos, cand_pos + pos_w, side="right")
    cand_val = (prefix[right_idx] - prefix[left_idx]).astype(np.float64)

    if legacy_exclusion:
        order = np.lexsort((cand_pos, -cand_height, -cand_val))
    else:
        order = np.lexsort((cand_pos, -cand_val, -cand_height))

    dead = np.zeros(m, dtype=np.uint8)
    n_kept = 0
    for idx_i in order:
        ii = int(idx_i)
        if dead[ii] != 0:
            continue
        p_coord = int(cand_pos[ii])
        ex_l = int(np.searchsorted(cand_pos, p_coord - excl_half, side="left"))
        ex_r = int(np.searchsorted(cand_pos, p_coord + excl_half, side="right"))
        dead[ex_l:ex_r] = 1
        if float(cand_val[ii]) > min_reads:
            dead[ii] = 2
            n_kept += 1

    if n_kept == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    kept_indices = np.flatnonzero(dead == 2)
    out_idx = cand_pos[kept_indices].copy()
    out_val = cand_val[kept_indices].copy()
    out_h = cand_height[kept_indices].copy()
    out_sd = np.empty(kept_indices.size, dtype=np.float64)

    for out_i, ci_np in enumerate(kept_indices):
        ci = int(ci_np)
        val = float(cand_val[ci])
        l_i = int(left_idx[ci])
        r_i = int(right_idx[ci])
        if val <= 0.0 or r_i <= l_i:
            out_sd[out_i] = 0.0
        else:
            p_coord = int(cand_pos[ci])
            d = (isl_pos[l_i:r_i] - p_coord).astype(np.float64)
            w = isl_cnt[l_i:r_i].astype(np.float64)
            mu = float(np.dot(w, d)) / val
            diff = d - mu
            var = float(np.dot(w, diff * diff)) / val
            out_sd[out_i] = math.sqrt(var) if var > 0.0 else 0.0

    return out_idx, out_val, out_sd, out_h


def _iter_peaks_strand_chunks(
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
    _wide_conv_bp: int | None = None,
    _wide_cand_flush: int | None = None,
) -> Iterator[
    tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
]:
    """Stream strictly sorted `(indices, values, stddevs, heights)` chunks for one strand."""
    n_pos = pos.size
    if n_pos == 0:
        return

    excl_half = exclusion // 2
    max_w = max(pos_w, neg_w)
    pad = half_width + 1
    gap_threshold = 2 * half_width + exclusion + max_w + 4
    use_nb = bool(_use_numba and _HAS_NUMBA)

    # Split sorted sparse coordinates into independent active islands with zero diff temp array
    if use_nb:
        isl_starts, isl_ends = _find_active_islands_numba(pos, gap_threshold)
    elif n_pos > 1:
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

    wide_conv_bp = (
        _WIDE_ISLAND_MAX_CONV_BP if _wide_conv_bp is None else int(_wide_conv_bp)
    )
    if wide_conv_bp <= 0:
        raise ValueError(f"_wide_conv_bp must be > 0, got {wide_conv_bp}")
    cand_flush = (
        _WIDE_ISLAND_CAND_FLUSH if _wide_cand_flush is None else int(_wide_cand_flush)
    )
    if cand_flush <= 0:
        raise ValueError(f"_wide_cand_flush must be > 0, got {cand_flush}")

    score_fn = (
        _exclude_and_score_candidates_numba
        if use_nb
        else _exclude_and_score_candidates_python
    )
    max_nb_span = min(_NUMBA_ISLAND_MAX_SPAN, chunk_size_bp, wide_conv_bp)
    conv_chunk_bp = min(chunk_size_bp, wide_conv_bp)
    overlap = half_width + exclusion + max_w + 4

    n_isl = int(isl_starts.size)
    isl_i = 0
    while isl_i < n_isl:
        s_idx = int(isl_starts[isl_i])
        e_idx = int(isl_ends[isl_i])
        lo = int(pos[s_idx])
        hi = int(pos[e_idx - 1])
        span = hi - lo + 1

        # Batch consecutive small islands in order so output stays strictly sorted & bounded
        if use_nb and bedgraph_cb is None and span <= max_nb_span:
            run_s = isl_i
            run_e = isl_i + 1
            pts_in_run = e_idx - s_idx
            while run_e < n_isl and (run_e - run_s) < 20_000 and pts_in_run < 200_000:
                ns = int(isl_starts[run_e])
                ne = int(isl_ends[run_e])
                if int(pos[ne - 1]) - int(pos[ns]) + 1 > max_nb_span:
                    break
                pts_in_run += ne - ns
                run_e += 1
            out_idx, out_val, out_sd, out_h, n_out, _def, _ndef = (
                _call_small_islands_numba(
                    pos,
                    cnt,
                    isl_starts[run_s:run_e],
                    isl_ends[run_s:run_e],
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
                yield (
                    out_idx[:n_out].copy(),
                    out_val[:n_out].copy(),
                    out_sd[:n_out].copy(),
                    out_h[:n_out].copy(),
                )
            isl_i = run_e
            continue

        isl_pos = pos[s_idx:e_idx]
        isl_cnt = cnt[s_idx:e_idx]

        if span <= conv_chunk_bp:
            buf_len = span + 2 * pad
            raw = np.zeros(buf_len, dtype=np.float64)
            raw[isl_pos - lo + pad] = isl_cnt
            smoothed = _smooth_1d(raw, kernel)
            del raw

            if bedgraph_cb is not None:
                bedgraph_cb(lo - half_width, smoothed[1:-1])

            mid = smoothed[1:-1]
            is_max = (mid >= smoothed[:-2]) & (mid >= smoothed[2:]) & (mid > 0.0)
            rel_idx = np.flatnonzero(is_max)
            if rel_idx.size > 0:
                cand_pos = rel_idx.astype(np.int64) + (lo - pad + 1)
                cand_height = mid[rel_idx].copy()
                del smoothed, mid, is_max, rel_idx

                s_o_idx, s_o_val, s_o_sd, s_o_h = score_fn(
                    cand_pos,
                    cand_height,
                    isl_pos,
                    isl_cnt,
                    excl_half,
                    neg_w,
                    pos_w,
                    float(min_reads),
                    bool(legacy_exclusion),
                )
                del cand_pos, cand_height
                if s_o_idx.size > 0:
                    yield s_o_idx, s_o_val, s_o_sd, s_o_h
        else:
            # Sub-chunk ultra-wide island with half-open [proc_start, proc_end) ownership
            # and capped convolution buffers (~16 MB float64). Yield independent candidate
            # batches across gaps > excl_half so candidate & output memory stay strictly bounded.
            cand_pos_parts: list[NDArray[np.int64]] = []
            cand_h_parts: list[NDArray[np.float64]] = []
            pending_cands = 0

            def _score_pending() -> tuple[
                NDArray[np.int64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ] | None:
                nonlocal pending_cands
                if not cand_pos_parts:
                    return None
                c_pos = (
                    cand_pos_parts[0]
                    if len(cand_pos_parts) == 1
                    else np.concatenate(cand_pos_parts)
                )
                cand_pos_parts.clear()
                c_h = (
                    cand_h_parts[0]
                    if len(cand_h_parts) == 1
                    else np.concatenate(cand_h_parts)
                )
                cand_h_parts.clear()
                pending_cands = 0

                sub_l = int(np.searchsorted(isl_pos, int(c_pos[0]) - neg_w, side="left"))
                sub_r = int(np.searchsorted(isl_pos, int(c_pos[-1]) + pos_w, side="right"))
                res = score_fn(
                    c_pos,
                    c_h,
                    isl_pos[sub_l:sub_r],
                    isl_cnt[sub_l:sub_r],
                    excl_half,
                    neg_w,
                    pos_w,
                    float(min_reads),
                    bool(legacy_exclusion),
                )
                del c_pos, c_h
                return res if res[0].size > 0 else None

            proc_lo = lo - half_width
            proc_hi_excl = hi + half_width + 1

            for proc_start in range(proc_lo, proc_hi_excl, conv_chunk_bp):
                proc_end = min(proc_hi_excl, proc_start + conv_chunk_bp)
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
                del raw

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
                    new_pos = rel_idx.astype(np.int64) + proc_start
                    new_h = seg_mid[rel_idx].copy()
                    del smoothed, seg_mid, seg_left, seg_right, is_max, rel_idx
                    if (
                        pending_cands >= cand_flush
                        and cand_pos_parts
                        and int(new_pos[0]) - int(cand_pos_parts[-1][-1]) > excl_half
                    ):
                        batch = _score_pending()
                        if batch is not None:
                            yield batch
                    cand_pos_parts.append(new_pos)
                    cand_h_parts.append(new_h)
                    pending_cands += new_pos.size
                else:
                    del smoothed, seg_mid, seg_left, seg_right, is_max, rel_idx

            batch = _score_pending()
            if batch is not None:
                yield batch

        isl_i += 1


def _call_peaks_strand_core(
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
    _wide_conv_bp: int | None = None,
    _wide_cand_flush: int | None = None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Call peaks on one strand, returning sorted compact `(indices, values, stddevs, heights)`."""
    out_idx_parts: list[NDArray[np.int64]] = []
    out_val_parts: list[NDArray[np.float64]] = []
    out_sd_parts: list[NDArray[np.float64]] = []
    out_h_parts: list[NDArray[np.float64]] = []

    for c_idx, c_val, c_sd, c_h in _iter_peaks_strand_chunks(
        pos,
        cnt,
        kernel=kernel,
        half_width=half_width,
        exclusion=exclusion,
        pos_w=pos_w,
        neg_w=neg_w,
        min_reads=min_reads,
        legacy_exclusion=legacy_exclusion,
        chunk_size_bp=chunk_size_bp,
        bedgraph_cb=bedgraph_cb,
        _use_numba=_use_numba,
        _wide_conv_bp=_wide_conv_bp,
        _wide_cand_flush=_wide_cand_flush,
    ):
        out_idx_parts.append(c_idx)
        out_val_parts.append(c_val)
        out_sd_parts.append(c_sd)
        out_h_parts.append(c_h)

    if not out_idx_parts:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    if len(out_idx_parts) == 1:
        return out_idx_parts[0], out_val_parts[0], out_sd_parts[0], out_h_parts[0]

    res_idx = np.concatenate(out_idx_parts)
    out_idx_parts.clear()
    res_val = np.concatenate(out_val_parts)
    out_val_parts.clear()
    res_sd = np.concatenate(out_sd_parts)
    out_sd_parts.clear()
    res_h = np.concatenate(out_h_parts)
    out_h_parts.clear()
    return res_idx, res_val, res_sd, res_h


def _call_peaks_strand_arrays(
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
    _wide_conv_bp: int | None = None,
    _wide_cand_flush: int | None = None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Call peaks on one strand returning compact `(indices, starts, ends, values, stddevs, heights)`."""
    indices, values, stddevs, heights = _call_peaks_strand_core(
        pos,
        cnt,
        kernel=kernel,
        half_width=half_width,
        exclusion=exclusion,
        pos_w=pos_w,
        neg_w=neg_w,
        min_reads=min_reads,
        legacy_exclusion=legacy_exclusion,
        chunk_size_bp=chunk_size_bp,
        bedgraph_cb=bedgraph_cb,
        _use_numba=_use_numba,
        _wide_conv_bp=_wide_conv_bp,
        _wide_cand_flush=_wide_cand_flush,
    )
    if indices.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return indices, empty_i, empty_i, values, stddevs, heights
    starts = np.maximum(1, indices - neg_w)
    ends = indices + pos_w
    return indices, starts, ends, values, stddevs, heights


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
    _wide_conv_bp: int | None = None,
    _wide_cand_flush: int | None = None,
) -> list[CalledPeak]:
    """Call peaks on one strand using active-island decomposition and O(M log M) exclusion."""
    indices, starts, ends, values, stddevs, heights = _call_peaks_strand_arrays(
        pos,
        cnt,
        kernel=kernel,
        half_width=half_width,
        exclusion=exclusion,
        pos_w=pos_w,
        neg_w=neg_w,
        min_reads=min_reads,
        legacy_exclusion=legacy_exclusion,
        chunk_size_bp=chunk_size_bp,
        bedgraph_cb=bedgraph_cb,
        _use_numba=_use_numba,
        _wide_conv_bp=_wide_conv_bp,
        _wide_cand_flush=_wide_cand_flush,
    )
    if indices.size == 0:
        return []
    return [
        CalledPeak(
            chrom=chrom,
            strand=strand,
            index=pc,
            start=st,
            end=en,
            value=val,
            stddev=sd,
            height=h,
        )
        for pc, st, en, val, sd, h in zip(
            indices.tolist(),
            starts.tolist(),
            ends.tolist(),
            values.tolist(),
            stddevs.tolist(),
            heights.tolist(),
        )
    ]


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
    _use_numba: bool = True,
    _wide_conv_bp: int | None = None,
    _wide_cand_flush: int | None = None,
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
                _use_numba=_use_numba,
                _wide_conv_bp=_wide_conv_bp,
                _wide_cand_flush=_wide_cand_flush,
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
                _use_numba=_use_numba,
                _wide_conv_bp=_wide_conv_bp,
                _wide_cand_flush=_wide_cand_flush,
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


def _stream_merged_chrom_peak_iters(
    peak_writer: PeakStreamWriter,
    chrom: str,
    fwd_iter: Iterator[
        tuple[
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ],
    fwd_neg_w: int,
    fwd_pos_w: int,
    rev_iter: Iterator[
        tuple[
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ],
    rev_neg_w: int,
    rev_pos_w: int,
    chunk_rows: int = 50_000,
) -> int:
    """Stream-merge lazy sorted (+) and (-) peak iterators sorted by `(start, end, strand)`."""
    f_chunk = next(fwd_iter, None)
    r_chunk = next(rev_iter, None)
    if f_chunk is None and r_chunk is None:
        return 0

    written = 0

    def _write_single_strand_chunk(
        strand_str: str,
        idx_arr: NDArray[np.int64],
        val_arr: NDArray[np.float64],
        sd_arr: NDArray[np.float64],
        h_arr: NDArray[np.float64],
        start_offset: int,
        neg_w: int,
        pos_w: int,
    ) -> int:
        n_tot = idx_arr.size
        loc_written = 0
        for i in range(start_offset, n_tot, chunk_rows):
            j = min(n_tot, i + chunk_rows)
            sl_idx = idx_arr[i:j]
            starts = np.maximum(1, sl_idx - neg_w)
            ends = sl_idx + pos_w
            loc_written += peak_writer.write_arrays(
                chrom,
                strand_str,
                sl_idx,
                starts,
                ends,
                val_arr[i:j],
                sd_arr[i:j],
                h_arr[i:j],
            )
        return loc_written

    if f_chunk is not None and r_chunk is not None:
        out_strand = np.empty(chunk_rows, dtype=np.uint8)
        out_idx = np.empty(chunk_rows, dtype=np.int64)
        out_start = np.empty(chunk_rows, dtype=np.int64)
        out_end = np.empty(chunk_rows, dtype=np.int64)
        out_val = np.empty(chunk_rows, dtype=np.float64)
        out_sd = np.empty(chunk_rows, dtype=np.float64)
        out_h = np.empty(chunk_rows, dtype=np.float64)
        merge_fn = (
            _merge_strand_peaks_chunk_numba
            if _HAS_NUMBA
            else _merge_strand_peaks_chunk_python
        )

        fi = 0
        ri = 0
        while f_chunk is not None and r_chunk is not None:
            f_idx, f_val, f_sd, f_h = f_chunk
            r_idx, r_val, r_sd, r_h = r_chunk
            fi, ri, n = merge_fn(
                f_idx,
                f_val,
                f_sd,
                f_h,
                fi,
                fwd_neg_w,
                fwd_pos_w,
                r_idx,
                r_val,
                r_sd,
                r_h,
                ri,
                rev_neg_w,
                rev_pos_w,
                out_strand,
                out_idx,
                out_start,
                out_end,
                out_val,
                out_sd,
                out_h,
                chunk_rows,
            )
            if n > 0:
                written += peak_writer.write_arrays(
                    chrom,
                    out_strand[:n],
                    out_idx[:n],
                    out_start[:n],
                    out_end[:n],
                    out_val[:n],
                    out_sd[:n],
                    out_h[:n],
                )
            if fi >= f_idx.size:
                f_chunk = next(fwd_iter, None)
                fi = 0
            if ri >= r_idx.size:
                r_chunk = next(rev_iter, None)
                ri = 0
    else:
        fi = 0
        ri = 0

    while f_chunk is not None:
        f_idx, f_val, f_sd, f_h = f_chunk
        written += _write_single_strand_chunk(
            "+", f_idx, f_val, f_sd, f_h, fi, fwd_neg_w, fwd_pos_w
        )
        fi = 0
        f_chunk = next(fwd_iter, None)

    while r_chunk is not None:
        r_idx, r_val, r_sd, r_h = r_chunk
        written += _write_single_strand_chunk(
            "-", r_idx, r_val, r_sd, r_h, ri, rev_neg_w, rev_pos_w
        )
        ri = 0
        r_chunk = next(rev_iter, None)

    return written


def stream_peaks_file(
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
) -> tuple[Path, int]:
    """Stream GeneTrack peak calling chromosome-by-chromosome in bounded RAM.

    Never instantiates Python `CalledPeak` objects and never buffers a full
    chromosome's peaks in RAM; writes peaks directly via `PeakStreamWriter`
    (sorted per chromosome by `(start, end, strand)`) and optional `--export-idx`
    directly via `ScIdxStreamWriter`.

    Returns ``(output_path, total_peaks_written)``.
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

    empty_i64 = np.empty(0, dtype=np.int64)

    bg_plus_fh: TextIO | None = None
    bg_minus_fh: TextIO | None = None
    scidx_writer: ScIdxStreamWriter | None = None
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

        if export_idx is not None:
            scidx_writer = ScIdxStreamWriter(export_idx, include_header=True)
            scidx_writer.__enter__()

        with PeakStreamWriter(out_path, fmt=fmt) as peak_writer:
            for cr in iter_reads_chromosomes(in_path, threads=threads, **bam_kwargs):
                if scidx_writer is not None:
                    scidx_writer.write_chromosome(cr)

                chrom = cr.chrom
                plus_cb = (
                    (
                        lambda sc, arr, _c=chrom, _fh=bg_plus_fh: _write_bedgraph_segment(
                            _fh, _c, sc, arr
                        )
                    )
                    if bg_plus_fh is not None
                    else None
                )
                minus_cb = (
                    (
                        lambda sc, arr, _c=chrom, _fh=bg_minus_fh: _write_bedgraph_segment(
                            _fh, _c, sc, arr
                        )
                    )
                    if bg_minus_fh is not None
                    else None
                )

                fwd_iter = _iter_peaks_strand_chunks(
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
                rev_iter = _iter_peaks_strand_chunks(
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

                _stream_merged_chrom_peak_iters(
                    peak_writer,
                    chrom,
                    fwd_iter,
                    fwd_neg_w,
                    fwd_pos_w,
                    rev_iter,
                    rev_neg_w,
                    rev_pos_w,
                )
                # Free chromosome read arrays immediately before reading next chromosome
                cr.fwd_pos = empty_i64
                cr.fwd_cnt = empty_i64
                cr.rev_pos = empty_i64
                cr.rev_cnt = empty_i64

            total_written = peak_writer.total_written
    finally:
        if scidx_writer is not None:
            scidx_writer.close()
        if bg_plus_fh is not None:
            bg_plus_fh.close()
        if bg_minus_fh is not None:
            bg_minus_fh.close()

    return out_path, total_written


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
    collect_peaks: bool = True,
    **bam_kwargs,
) -> tuple[Path, list[CalledPeak]]:
    """Call GeneTrack peaks directly from a BAM/CRAM/SAM/IDX/GFF/BED file and write output.

    When ``collect_peaks=False``, streams chromosome-by-chromosome via
    :func:`stream_peaks_file` without instantiating Python ``CalledPeak`` objects
    and returns ``(output_path, [])``.
    """
    if not collect_peaks:
        out_path, _n_written = stream_peaks_file(
            input_path,
            output_path=output_path,
            sigma=sigma,
            exclusion=exclusion,
            up_width=up_width,
            down_width=down_width,
            min_reads=min_reads,
            fmt=fmt,
            write_bedgraph=write_bedgraph,
            export_idx=export_idx,
            legacy_exclusion=legacy_exclusion,
            threads=threads,
            **bam_kwargs,
        )
        return out_path, []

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
    bg_plus_fh: TextIO | None = None
    bg_minus_fh: TextIO | None = None
    scidx_writer: ScIdxStreamWriter | None = None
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

        if export_idx is not None:
            scidx_writer = ScIdxStreamWriter(export_idx, include_header=True)
            scidx_writer.__enter__()

        with PeakStreamWriter(out_path, fmt=fmt) as peak_writer:
            for cr in iter_reads_chromosomes(in_path, threads=threads, **bam_kwargs):
                if scidx_writer is not None:
                    scidx_writer.write_chromosome(cr)

                chrom_peaks: list[CalledPeak] = []
                if cr.fwd_pos.size > 0:
                    plus_cb = (
                        (
                            lambda sc, arr, _c=cr.chrom, _fh=bg_plus_fh: _write_bedgraph_segment(
                                _fh, _c, sc, arr
                            )
                        )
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
                        (
                            lambda sc, arr, _c=cr.chrom, _fh=bg_minus_fh: _write_bedgraph_segment(
                                _fh, _c, sc, arr
                            )
                        )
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
                peak_writer.write_peaks(chrom_peaks)
                all_peaks.extend(chrom_peaks)
    finally:
        if scidx_writer is not None:
            scidx_writer.close()
        if bg_plus_fh is not None:
            bg_plus_fh.close()
        if bg_minus_fh is not None:
            bg_minus_fh.close()

    return out_path, all_peaks

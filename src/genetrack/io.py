"""High-speed direct-BAM/CRAM/SAM and genomic file I/O for EGC-genetrack.

Supports reading alignments directly from `.bam`, `.cram`, and `.sam` files
without requiring an intermediate `.idx`/`.scidx` conversion, using a native
BGZF block decompressor paired with a Numba-accelerated SAMv1 binary BAM
record scanner (with pure-Python fallback), plus optional `samtools` streaming
for multi-threaded decompression / CRAM / SAM and optional `pysam` support.
"""

from __future__ import annotations

from collections import defaultdict
import gzip
from pathlib import Path
import re
import shutil
import struct
import subprocess
from typing import BinaryIO, Iterable, Iterator, Sequence, TextIO
import zlib

import numpy as np
from numpy.typing import NDArray

from genetrack.models import CalledPeak, ChromosomeReads, ReplicatePeak

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

try:
    import pysam  # type: ignore[import-not-found]

    _HAS_PYSAM = True
except ImportError:
    _HAS_PYSAM = False

# Reference-consuming CIGAR operations: M=0, D=2, N=3, ==7, X=8 -> bitmask 0x18D
_REF_CIGAR_MASK = 0x18D

# Base SAM flag rejection mask: unmapped (0x4), secondary (0x100), qcfail (0x200), supplementary (0x800)
_BASE_REJECT_FLAGS = 0x4 | 0x100 | 0x200 | 0x800  # 0xB04
_DUP_FLAG = 0x400

_READ_MODE_MAP = {
    "read1": 0,
    "read2": 1,
    "all": 2,
    "midpoint": 3,
}

_CHUNK_NUM_RE = re.compile(r"(\d+)")
_CIGAR_TEXT_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_REF_CIGAR_OPS = frozenset("MDN=X")


def natural_chrom_key(chrom: str) -> tuple:
    """Return a sort key imposing natural genomic chromosome ordering.

    Ordering: ``chr1 < chr2 < chr10 < chrX < chrY < chrM < other``.
    Handles both ``chr``-prefixed and bare chromosome names, and sorts
    remaining contigs naturally by embedded numeric tokens.
    """
    s = chrom.strip()
    core = s[3:] if s.lower().startswith("chr") else s
    if core.isdigit():
        return (0, int(core), s)
    upper = core.upper()
    if upper == "X":
        return (1, 0, s)
    if upper == "Y":
        return (1, 1, s)
    if upper in ("M", "MT"):
        return (1, 2, s)
    parts = tuple(
        (0, int(tok)) if tok.isdigit() else (1, tok.lower())
        for tok in _CHUNK_NUM_RE.split(s)
        if tok
    )
    return (2, parts, s)


def _aggregate_positions(
    pos_chunks: list[NDArray[np.int64]],
    cnt_chunks: list[NDArray[np.int64]] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Aggregate 1-based coordinate arrays into sorted unique `(pos, cnt)` int64 arrays."""
    if not pos_chunks:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if len(pos_chunks) == 1:
        pos = pos_chunks[0]
    else:
        pos = np.concatenate(pos_chunks)

    if pos.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if cnt_chunks is None:
        p_min = int(pos.min())
        p_max = int(pos.max())
        span = p_max - p_min + 1
        if span <= 5_000_000 and (span <= 1_000_000 or span <= 8 * pos.size):
            counts = np.bincount(pos - p_min)
            nz = np.flatnonzero(counts)
            return (nz + p_min).astype(np.int64, copy=False), counts[nz].astype(
                np.int64, copy=False
            )

        arr = np.sort(pos, kind="stable")
        n = arr.size
        if n == 1:
            return arr, np.ones(1, dtype=np.int64)
        diff = np.empty(n, dtype=np.bool_)
        diff[0] = True
        diff[1:] = arr[1:] != arr[:-1]
        idx = np.flatnonzero(diff)
        uniq_pos = arr[idx]
        uniq_cnt = np.empty(idx.size, dtype=np.int64)
        uniq_cnt[:-1] = idx[1:] - idx[:-1]
        uniq_cnt[-1] = n - idx[-1]
        return uniq_pos, uniq_cnt

    if len(cnt_chunks) == 1:
        cnt = cnt_chunks[0]
    else:
        cnt = np.concatenate(cnt_chunks)

    order = np.argsort(pos, kind="stable")
    arr = pos[order]
    cnt_sorted = cnt[order]
    n = arr.size
    if n == 1:
        return arr, cnt_sorted.astype(np.int64, copy=False)
    diff = np.empty(n, dtype=np.bool_)
    diff[0] = True
    diff[1:] = arr[1:] != arr[:-1]
    idx = np.flatnonzero(diff)
    uniq_pos = arr[idx]
    uniq_cnt = np.add.reduceat(cnt_sorted, idx).astype(np.int64, copy=False)
    return uniq_pos, uniq_cnt


# ---------------------------------------------------------------------------
# SAMv1 Binary BAM Record Scanner (Numba JIT + pure-Python fallback)
# ---------------------------------------------------------------------------


def _scan_bam_records_python(
    buf: bytes | bytearray | memoryview,
    n_bytes: int,
    read_mode_id: int,
    min_mapq: int,
    reject_flags: int,
    require_proper_pair: bool,
    min_insert: int,
    max_insert: int,
    shift: int,
    target_ref_id: int,
) -> tuple[
    int,
    NDArray[np.int32],
    NDArray[np.int64],
    NDArray[np.uint8],
    int,
    int,
]:
    """Pure-Python SAMv1 binary BAM record scanner (reference fallback)."""
    mv = memoryview(buf)
    ref_list: list[int] = []
    pos_list: list[int] = []
    strand_list: list[int] = []

    off = 0
    last_ref_id = -2
    unpack_u32 = struct.Struct("<I").unpack_from
    unpack_core = struct.Struct("<iiBBHHHiiii").unpack_from

    while off + 4 <= n_bytes:
        block_size = unpack_u32(mv, off)[0]
        rec_start = off + 4
        rec_end = rec_start + block_size
        if rec_end > n_bytes:
            break
        off = rec_end

        if block_size < 32:
            continue

        (
            ref_id,
            pos,
            l_read_name,
            mapq,
            _bin_val,
            n_cigar_op,
            flag,
            _l_seq,
            _next_ref_id,
            _next_pos,
            tlen,
        ) = unpack_core(mv, rec_start)

        if ref_id >= 0:
            last_ref_id = ref_id

        if ref_id < 0 or pos < 0:
            continue
        if target_ref_id >= 0 and ref_id != target_ref_id:
            continue
        if (flag & reject_flags) != 0:
            continue
        if mapq < min_mapq:
            continue
        if require_proper_pair and (flag & 0x2) == 0:
            continue

        abs_tlen = -tlen if tlen < 0 else tlen
        if min_insert >= 0 and abs_tlen < min_insert:
            continue
        if max_insert >= 0 and abs_tlen > max_insert:
            continue

        is_paired = (flag & 0x1) != 0
        is_rev = (flag & 0x10) != 0

        if read_mode_id == 0:  # read1
            if is_paired and (flag & 0x40) == 0:
                continue
            if not is_rev:
                coord = pos + 1
                strand = 0
            else:
                cigar_off = rec_start + 32 + l_read_name
                ref_len = 0
                for ci in range(n_cigar_op):
                    cw = unpack_u32(mv, cigar_off + (ci << 2))[0]
                    if (_REF_CIGAR_MASK >> (cw & 0xF)) & 1:
                        ref_len += cw >> 4
                if ref_len <= 0:
                    continue
                coord = pos + ref_len
                strand = 1
        elif read_mode_id == 1:  # read2
            if not is_paired or (flag & 0x80) == 0:
                continue
            if not is_rev:
                coord = pos + 1
                strand = 0
            else:
                cigar_off = rec_start + 32 + l_read_name
                ref_len = 0
                for ci in range(n_cigar_op):
                    cw = unpack_u32(mv, cigar_off + (ci << 2))[0]
                    if (_REF_CIGAR_MASK >> (cw & 0xF)) & 1:
                        ref_len += cw >> 4
                if ref_len <= 0:
                    continue
                coord = pos + ref_len
                strand = 1
        elif read_mode_id == 2:  # all
            if not is_rev:
                coord = pos + 1
                strand = 0
            else:
                cigar_off = rec_start + 32 + l_read_name
                ref_len = 0
                for ci in range(n_cigar_op):
                    cw = unpack_u32(mv, cigar_off + (ci << 2))[0]
                    if (_REF_CIGAR_MASK >> (cw & 0xF)) & 1:
                        ref_len += cw >> 4
                if ref_len <= 0:
                    continue
                coord = pos + ref_len
                strand = 1
        else:  # midpoint
            if not is_paired or (flag & 0x2) == 0 or (flag & 0x40) == 0 or tlen == 0:
                continue
            if tlen > 0:
                coord = ((pos + 1) * 2 + tlen - 1) // 2
                strand = 0
            else:
                cigar_off = rec_start + 32 + l_read_name
                ref_len = 0
                for ci in range(n_cigar_op):
                    cw = unpack_u32(mv, cigar_off + (ci << 2))[0]
                    if (_REF_CIGAR_MASK >> (cw & 0xF)) & 1:
                        ref_len += cw >> 4
                if ref_len <= 0:
                    continue
                end1 = pos + ref_len
                coord = (end1 * 2 + tlen + 1) // 2
                strand = 1

        if shift != 0:
            if strand == 0:
                coord += shift
            else:
                coord -= shift
        if coord < 1:
            coord = 1

        ref_list.append(ref_id)
        pos_list.append(coord)
        strand_list.append(strand)

    n_out = len(ref_list)
    return (
        off,
        np.asarray(ref_list, dtype=np.int32),
        np.asarray(pos_list, dtype=np.int64),
        np.asarray(strand_list, dtype=np.uint8),
        n_out,
        last_ref_id,
    )


if _HAS_NUMBA:

    @njit(cache=True)
    def _read_u16_le(buf: NDArray[np.uint8], off: int) -> int:
        return int(buf[off]) | (int(buf[off + 1]) << 8)

    @njit(cache=True)
    def _read_u32_le(buf: NDArray[np.uint8], off: int) -> int:
        return (
            int(buf[off])
            | (int(buf[off + 1]) << 8)
            | (int(buf[off + 2]) << 16)
            | (int(buf[off + 3]) << 24)
        )

    @njit(cache=True)
    def _read_i32_le(buf: NDArray[np.uint8], off: int) -> int:
        val = (
            int(buf[off])
            | (int(buf[off + 1]) << 8)
            | (int(buf[off + 2]) << 16)
            | (int(buf[off + 3]) << 24)
        )
        if val >= 0x80000000:
            val -= 0x100000000
        return val

    @njit(cache=True)
    def _scan_bam_records_numba(
        buf: NDArray[np.uint8],
        n_bytes: int,
        read_mode_id: int,
        min_mapq: int,
        reject_flags: int,
        require_proper_pair: bool,
        min_insert: int,
        max_insert: int,
        shift: int,
        target_ref_id: int,
    ) -> tuple[
        int,
        NDArray[np.int32],
        NDArray[np.int64],
        NDArray[np.uint8],
        int,
        int,
    ]:
        # Upper bound on number of records: every BAM record is at least 36 bytes
        max_recs = n_bytes // 36 + 1
        out_ref = np.empty(max_recs, dtype=np.int32)
        out_pos = np.empty(max_recs, dtype=np.int64)
        out_strand = np.empty(max_recs, dtype=np.uint8)

        off = 0
        count = 0
        last_ref_id = -2

        while off + 4 <= n_bytes:
            block_size = _read_u32_le(buf, off)
            rec_start = off + 4
            rec_end = rec_start + block_size
            if rec_end > n_bytes:
                break
            off = rec_end

            if block_size < 32:
                continue

            ref_id = _read_i32_le(buf, rec_start)
            if ref_id >= 0:
                last_ref_id = ref_id
            if ref_id < 0:
                continue
            if target_ref_id >= 0 and ref_id != target_ref_id:
                continue

            pos = _read_i32_le(buf, rec_start + 4)
            if pos < 0:
                continue

            flag = _read_u16_le(buf, rec_start + 14)
            if (flag & reject_flags) != 0:
                continue

            mapq = int(buf[rec_start + 9])
            if mapq < min_mapq:
                continue

            if require_proper_pair and (flag & 0x2) == 0:
                continue

            tlen = _read_i32_le(buf, rec_start + 28)
            if min_insert >= 0 or max_insert >= 0:
                abs_tlen = -tlen if tlen < 0 else tlen
                if min_insert >= 0 and abs_tlen < min_insert:
                    continue
                if max_insert >= 0 and abs_tlen > max_insert:
                    continue

            is_paired = (flag & 0x1) != 0
            is_rev = (flag & 0x10) != 0
            coord = 0
            strand = 0

            if read_mode_id == 0:  # read1
                if is_paired and (flag & 0x40) == 0:
                    continue
                if not is_rev:
                    coord = pos + 1
                    strand = 0
                else:
                    l_read_name = int(buf[rec_start + 8])
                    n_cigar_op = _read_u16_le(buf, rec_start + 12)
                    cigar_off = rec_start + 32 + l_read_name
                    ref_len = 0
                    for ci in range(n_cigar_op):
                        cw = _read_u32_le(buf, cigar_off + (ci << 2))
                        if (0x18D >> (cw & 0xF)) & 1:
                            ref_len += cw >> 4
                    if ref_len <= 0:
                        continue
                    coord = pos + ref_len
                    strand = 1
            elif read_mode_id == 1:  # read2
                if (not is_paired) or ((flag & 0x80) == 0):
                    continue
                if not is_rev:
                    coord = pos + 1
                    strand = 0
                else:
                    l_read_name = int(buf[rec_start + 8])
                    n_cigar_op = _read_u16_le(buf, rec_start + 12)
                    cigar_off = rec_start + 32 + l_read_name
                    ref_len = 0
                    for ci in range(n_cigar_op):
                        cw = _read_u32_le(buf, cigar_off + (ci << 2))
                        if (0x18D >> (cw & 0xF)) & 1:
                            ref_len += cw >> 4
                    if ref_len <= 0:
                        continue
                    coord = pos + ref_len
                    strand = 1
            elif read_mode_id == 2:  # all
                if not is_rev:
                    coord = pos + 1
                    strand = 0
                else:
                    l_read_name = int(buf[rec_start + 8])
                    n_cigar_op = _read_u16_le(buf, rec_start + 12)
                    cigar_off = rec_start + 32 + l_read_name
                    ref_len = 0
                    for ci in range(n_cigar_op):
                        cw = _read_u32_le(buf, cigar_off + (ci << 2))
                        if (0x18D >> (cw & 0xF)) & 1:
                            ref_len += cw >> 4
                    if ref_len <= 0:
                        continue
                    coord = pos + ref_len
                    strand = 1
            else:  # midpoint
                if (
                    (not is_paired)
                    or ((flag & 0x2) == 0)
                    or ((flag & 0x40) == 0)
                    or (tlen == 0)
                ):
                    continue
                if tlen > 0:
                    coord = ((pos + 1) * 2 + tlen - 1) // 2
                    strand = 0
                else:
                    l_read_name = int(buf[rec_start + 8])
                    n_cigar_op = _read_u16_le(buf, rec_start + 12)
                    cigar_off = rec_start + 32 + l_read_name
                    ref_len = 0
                    for ci in range(n_cigar_op):
                        cw = _read_u32_le(buf, cigar_off + (ci << 2))
                        if (0x18D >> (cw & 0xF)) & 1:
                            ref_len += cw >> 4
                    if ref_len <= 0:
                        continue
                    end1 = pos + ref_len
                    coord = (end1 * 2 + tlen + 1) // 2
                    strand = 1

            if shift != 0:
                if strand == 0:
                    coord += shift
                else:
                    coord -= shift
            if coord < 1:
                coord = 1

            out_ref[count] = ref_id
            out_pos[count] = coord
            out_strand[count] = strand
            count += 1

        return off, out_ref, out_pos, out_strand, count, last_ref_id


# ---------------------------------------------------------------------------
# Native BGZF Block Decompressor
# ---------------------------------------------------------------------------


def _iter_bgzf_chunks(
    fh: BinaryIO,
    batch_target_bytes: int = 4 * 1024 * 1024,
) -> Iterator[bytes]:
    """Yield decompressed BGZF payloads batched to ~`batch_target_bytes`.

    Parses RFC1952 headers and BGZF ``BC`` extra subfields (``BSIZE``) directly,
    decompressing each block with raw DEFLATE (``zlib.decompressobj(-15)``).
    Falls back cleanly to standard gzip streaming or raw uncompressed BAM if the
    stream is not BGZF-framed.
    """
    peek = fh.read(18)
    if not peek:
        return

    # Already uncompressed BAM
    if peek[:4] == b"BAM\x01":
        yield peek
        while True:
            chunk = fh.read(batch_target_bytes)
            if not chunk:
                break
            yield chunk
        return

    # Check RFC1952 gzip magic + FEXTRA flag + BGZF BC subfield
    is_bgzf = False
    if len(peek) >= 18 and peek[0] == 0x1F and peek[1] == 0x8B and peek[2] == 8:
        flg = peek[3]
        if flg & 0x04:
            xlen = struct.unpack_from("<H", peek, 10)[0]
            if xlen >= 6 and peek[12] == 66 and peek[13] == 67:
                is_bgzf = True

    if not is_bgzf:
        # Fallback for plain gzip (non-BGZF) compressed BAM
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out = decomp.decompress(peek)
        if out:
            yield out
        while True:
            raw = fh.read(256 * 1024)
            if not raw:
                break
            out = decomp.decompress(raw)
            if out:
                yield out
        tail = decomp.flush()
        if tail:
            yield tail
        return

    # Native BGZF fast path: read large file chunks and parse BGZF blocks
    read_buf = bytearray(peek)
    read_size = 4 * 1024 * 1024
    out_parts: list[bytes] = []
    out_size = 0
    eof = False

    while True:
        pos = 0
        buf_len = len(read_buf)

        while True:
            # Need at least 12 bytes to inspect gzip header + XLEN
            if buf_len - pos < 12:
                if not eof:
                    more = fh.read(read_size)
                    if more:
                        if pos > 0:
                            del read_buf[:pos]
                            pos = 0
                        read_buf.extend(more)
                        buf_len = len(read_buf)
                    else:
                        eof = True
                if buf_len - pos < 12:
                    break

            if read_buf[pos] != 0x1F or read_buf[pos + 1] != 0x8B or read_buf[pos + 2] != 8:
                raise ValueError("Invalid BGZF block header (bad gzip magic)")

            flg = read_buf[pos + 3]
            if (flg & 0x04) == 0:
                raise ValueError("Invalid BGZF block header (missing FEXTRA flag)")

            xlen = read_buf[pos + 10] | (read_buf[pos + 11] << 8)
            header_end = pos + 12 + xlen
            if header_end > buf_len:
                if not eof:
                    more = fh.read(max(read_size, header_end - buf_len))
                    if more:
                        if pos > 0:
                            del read_buf[:pos]
                            header_end -= pos
                            pos = 0
                        read_buf.extend(more)
                        buf_len = len(read_buf)
                    else:
                        eof = True
                if header_end > buf_len:
                    raise ValueError("Truncated BGZF extra header")

            # Locate BC subfield inside [pos + 12, header_end)
            bsize = -1
            sub = pos + 12
            while sub + 4 <= header_end:
                si1 = read_buf[sub]
                si2 = read_buf[sub + 1]
                slen = read_buf[sub + 2] | (read_buf[sub + 3] << 8)
                if si1 == 66 and si2 == 67 and slen == 2 and sub + 6 <= header_end:
                    bsize = read_buf[sub + 4] | (read_buf[sub + 5] << 8)
                    break
                sub += 4 + slen

            if bsize < 0:
                raise ValueError("BGZF block missing BC subfield")

            block_total = bsize + 1
            block_end = pos + block_total
            if block_end > buf_len:
                if not eof:
                    more = fh.read(max(read_size, block_end - buf_len))
                    if more:
                        if pos > 0:
                            del read_buf[:pos]
                            header_end -= pos
                            block_end -= pos
                            pos = 0
                        read_buf.extend(more)
                        buf_len = len(read_buf)
                    else:
                        eof = True
                if block_end > buf_len:
                    raise ValueError("Truncated BGZF block")

            cdata_start = header_end
            # Handle optional RFC1952 fields if ever present
            if flg & 0x08:  # FNAME
                nul = read_buf.find(0, cdata_start, block_end - 8)
                cdata_start = (nul + 1) if nul >= 0 else block_end - 8
            if flg & 0x10:  # FCOMMENT
                nul = read_buf.find(0, cdata_start, block_end - 8)
                cdata_start = (nul + 1) if nul >= 0 else block_end - 8
            if flg & 0x02:  # FHCRC
                cdata_start += 2

            cdata_end = block_end - 8
            if cdata_end > cdata_start:
                isize = struct.unpack_from("<I", read_buf, block_end - 4)[0]
                if isize > 0:
                    dobj = zlib.decompressobj(-15)
                    block_data = dobj.decompress(
                        memoryview(read_buf)[cdata_start:cdata_end]
                    )
                    if block_data:
                        out_parts.append(block_data)
                        out_size += len(block_data)

            pos = block_end
            if out_size >= batch_target_bytes:
                break

        if pos > 0:
            del read_buf[:pos]

        if out_parts:
            yield b"".join(out_parts) if len(out_parts) > 1 else out_parts[0]
            out_parts.clear()
            out_size = 0

        if eof and len(read_buf) < 12:
            break


def _parse_bam_header(
    chunk_iter: Iterator[bytes],
) -> tuple[list[str], bool, bytearray]:
    """Parse the BAM header from an uncompressed byte stream.

    Returns ``(ref_names, is_coord_sorted, remainder_bytes)``.
    """
    buf = bytearray()

    def _ensure(n: int) -> bool:
        while len(buf) < n:
            try:
                nxt = next(chunk_iter)
            except StopIteration:
                return False
            buf.extend(nxt)
        return True

    if not _ensure(8):
        raise ValueError("Empty or truncated BAM stream")

    if bytes(buf[:4]) != b"BAM\x01":
        raise ValueError(f"Invalid BAM magic: {bytes(buf[:4])!r}")

    l_text = struct.unpack_from("<I", buf, 4)[0]
    if not _ensure(8 + l_text + 4):
        raise ValueError("Truncated BAM header text")

    header_text = bytes(buf[8 : 8 + l_text]).decode("utf-8", errors="replace")
    is_coord_sorted = False
    for line in header_text.splitlines():
        if line.startswith("@HD"):
            if "\tSO:coordinate" in line or line.endswith("SO:coordinate"):
                is_coord_sorted = True
            break

    off = 8 + l_text
    n_ref = struct.unpack_from("<I", buf, off)[0]
    off += 4

    ref_names: list[str] = []
    for _ in range(n_ref):
        if not _ensure(off + 4):
            raise ValueError("Truncated BAM reference dictionary")
        l_name = struct.unpack_from("<I", buf, off)[0]
        off += 4
        if not _ensure(off + l_name + 4):
            raise ValueError("Truncated BAM reference name")
        raw_name = bytes(buf[off : off + l_name])
        ref_names.append(raw_name.rstrip(b"\x00").decode("utf-8", errors="replace"))
        off += l_name + 4  # skip l_ref

    del buf[:off]
    return ref_names, is_coord_sorted, buf


def _iter_uncompressed_bam_stream(
    chunk_iter: Iterator[bytes],
    *,
    read_mode_id: int,
    min_mapq: int,
    reject_flags: int,
    require_proper_pair: bool,
    min_insert: int,
    max_insert: int,
    shift: int,
    chrom: str | None,
    use_numba: bool = True,
) -> Iterator[ChromosomeReads]:
    """Scan an uncompressed BAM byte stream and yield per-chromosome read counts."""
    ref_names, is_coord_sorted, rem = _parse_bam_header(chunk_iter)
    if not ref_names:
        return

    target_ref_id = -1
    if chrom is not None:
        try:
            target_ref_id = ref_names.index(chrom)
        except ValueError:
            return

    scan_fn = (
        _scan_bam_records_numba
        if (use_numba and _HAS_NUMBA)
        else _scan_bam_records_python
    )

    # Streaming mode for coordinate-sorted BAMs (low memory per chromosome)
    if is_coord_sorted:
        cur_ref = -1
        cur_fwd: list[NDArray[np.int64]] = []
        cur_rev: list[NDArray[np.int64]] = []
        seen_target = False

        def _flush_current() -> ChromosomeReads | None:
            nonlocal cur_ref, cur_fwd, cur_rev
            if cur_ref < 0 or (not cur_fwd and not cur_rev):
                cur_fwd.clear()
                cur_rev.clear()
                return None
            fwd_pos, fwd_cnt = _aggregate_positions(cur_fwd)
            rev_pos, rev_cnt = _aggregate_positions(cur_rev)
            cur_fwd.clear()
            cur_rev.clear()
            if fwd_pos.size == 0 and rev_pos.size == 0:
                return None
            return ChromosomeReads(
                chrom=ref_names[cur_ref],
                fwd_pos=fwd_pos,
                fwd_cnt=fwd_cnt,
                rev_pos=rev_pos,
                rev_cnt=rev_cnt,
            )

        def _process_buffer(buf: bytearray) -> tuple[int, list[ChromosomeReads], bool]:
            nonlocal cur_ref, seen_target
            emitted: list[ChromosomeReads] = []
            stop_early = False
            n_bytes = len(buf)
            if n_bytes < 4:
                return 0, emitted, False

            if use_numba and _HAS_NUMBA:
                arr_u8 = np.frombuffer(buf, dtype=np.uint8)
                consumed, out_ref, out_pos, out_strand, count, last_ref = scan_fn(
                    arr_u8,
                    n_bytes,
                    read_mode_id,
                    min_mapq,
                    reject_flags,
                    require_proper_pair,
                    min_insert,
                    max_insert,
                    shift,
                    target_ref_id,
                )
            else:
                consumed, out_ref, out_pos, out_strand, count, last_ref = scan_fn(
                    buf,
                    n_bytes,
                    read_mode_id,
                    min_mapq,
                    reject_flags,
                    require_proper_pair,
                    min_insert,
                    max_insert,
                    shift,
                    target_ref_id,
                )

            if count > 0:
                refs = out_ref[:count]
                positions = out_pos[:count]
                strands = out_strand[:count]

                if target_ref_id >= 0:
                    seen_target = True

                # Fast check: single chromosome in this entire batch
                if refs[0] == refs[-1]:
                    r0 = int(refs[0])
                    if cur_ref >= 0 and cur_ref != r0:
                        cr = _flush_current()
                        if cr is not None:
                            emitted.append(cr)
                    cur_ref = r0
                    fwd_mask = strands == 0
                    if np.any(fwd_mask):
                        cur_fwd.append(positions[fwd_mask].copy())
                    if not np.all(fwd_mask):
                        cur_rev.append(positions[~fwd_mask].copy())
                else:
                    # Split batch at chromosome boundaries
                    boundaries = np.flatnonzero(refs[1:] != refs[:-1]) + 1
                    starts = np.concatenate(([0], boundaries))
                    ends = np.concatenate((boundaries, [count]))
                    for s_i, e_i in zip(starts, ends):
                        r0 = int(refs[s_i])
                        if cur_ref >= 0 and cur_ref != r0:
                            cr = _flush_current()
                            if cr is not None:
                                emitted.append(cr)
                        cur_ref = r0
                        sub_pos = positions[s_i:e_i]
                        sub_str = strands[s_i:e_i]
                        fwd_mask = sub_str == 0
                        if np.any(fwd_mask):
                            cur_fwd.append(sub_pos[fwd_mask].copy())
                        if not np.all(fwd_mask):
                            cur_rev.append(sub_pos[~fwd_mask].copy())

            if target_ref_id >= 0 and last_ref > target_ref_id:
                stop_early = True

            return consumed, emitted, stop_early

        # Process initial remainder + streaming chunks
        if rem:
            consumed, emitted, stop_early = _process_buffer(rem)
            if consumed > 0:
                del rem[:consumed]
            for cr in emitted:
                yield cr
            if stop_early:
                cr = _flush_current()
                if cr is not None:
                    yield cr
                return

        for chunk in chunk_iter:
            rem.extend(chunk)
            consumed, emitted, stop_early = _process_buffer(rem)
            if consumed > 0:
                del rem[:consumed]
            for cr in emitted:
                yield cr
            if stop_early:
                break

        cr = _flush_current()
        if cr is not None:
            yield cr
        return

    # Unsorted / unknown-order BAM: bucket per reference ID, then yield in header order
    fwd_by_ref: dict[int, list[NDArray[np.int64]]] = defaultdict(list)
    rev_by_ref: dict[int, list[NDArray[np.int64]]] = defaultdict(list)

    def _accumulate_unsorted(buf: bytearray) -> int:
        n_bytes = len(buf)
        if n_bytes < 4:
            return 0
        if use_numba and _HAS_NUMBA:
            arr_u8 = np.frombuffer(buf, dtype=np.uint8)
            consumed, out_ref, out_pos, out_strand, count, _ = scan_fn(
                arr_u8,
                n_bytes,
                read_mode_id,
                min_mapq,
                reject_flags,
                require_proper_pair,
                min_insert,
                max_insert,
                shift,
                target_ref_id,
            )
        else:
            consumed, out_ref, out_pos, out_strand, count, _ = scan_fn(
                buf,
                n_bytes,
                read_mode_id,
                min_mapq,
                reject_flags,
                require_proper_pair,
                min_insert,
                max_insert,
                shift,
                target_ref_id,
            )
        if count > 0:
            refs = out_ref[:count]
            positions = out_pos[:count]
            strands = out_strand[:count]
            uniq_refs = np.unique(refs)
            for r_val in uniq_refs:
                r_int = int(r_val)
                rmask = refs == r_val
                sub_pos = positions[rmask]
                sub_str = strands[rmask]
                fmask = sub_str == 0
                if np.any(fmask):
                    fwd_by_ref[r_int].append(sub_pos[fmask].copy())
                if not np.all(fmask):
                    rev_by_ref[r_int].append(sub_pos[~fmask].copy())
        return consumed

    if rem:
        consumed = _accumulate_unsorted(rem)
        if consumed > 0:
            del rem[:consumed]

    for chunk in chunk_iter:
        rem.extend(chunk)
        consumed = _accumulate_unsorted(rem)
        if consumed > 0:
            del rem[:consumed]

    present_refs = sorted(set(fwd_by_ref.keys()) | set(rev_by_ref.keys()))
    for r_id in present_refs:
        fwd_pos, fwd_cnt = _aggregate_positions(fwd_by_ref.get(r_id, []))
        rev_pos, rev_cnt = _aggregate_positions(rev_by_ref.get(r_id, []))
        if fwd_pos.size > 0 or rev_pos.size > 0:
            yield ChromosomeReads(
                chrom=ref_names[r_id],
                fwd_pos=fwd_pos,
                fwd_cnt=fwd_cnt,
                rev_pos=rev_pos,
                rev_cnt=rev_cnt,
            )


def _find_samtools() -> str | None:
    found = shutil.which("samtools")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/samtools", "/usr/local/bin/samtools"):
        if Path(candidate).is_file():
            return candidate
    return None


def _has_alignment_index(path: Path) -> bool:
    s = str(path)
    candidates = [
        Path(s + ".bai"),
        Path(s + ".csi"),
        Path(s + ".crai"),
        path.with_suffix(".bai"),
        path.with_suffix(".crai"),
    ]
    return any(c.is_file() for c in candidates)


def _iter_samtools_chunks(
    path: Path,
    samtools_bin: str,
    threads: int,
    chrom: str | None,
) -> Iterator[bytes]:
    """Stream uncompressed BAM bytes from `samtools view -u` (uncompressed BGZF)."""
    cmd = [samtools_bin, "view", "-u"]
    if threads > 1:
        cmd.extend(["-@", str(threads)])
    cmd.append(str(path))
    if chrom is not None and _has_alignment_index(path):
        cmd.append(chrom)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=4 * 1024 * 1024,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    try:
        yield from _iter_bgzf_chunks(proc.stdout)
    finally:
        proc.stdout.close()
        stderr_data = proc.stderr.read()
        proc.stderr.close()
        rc = proc.wait()
        if rc not in (0, -13):  # -13 is SIGPIPE when caller stops early
            err_msg = stderr_data.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"samtools view failed (exit {rc}): {err_msg}")


def _iter_bam_pysam(
    path: Path,
    *,
    read_mode_id: int,
    min_mapq: int,
    reject_flags: int,
    require_proper_pair: bool,
    min_insert: int,
    max_insert: int,
    shift: int,
    chrom: str | None,
    threads: int,
) -> Iterator[ChromosomeReads]:
    """Optional `pysam` backend for BAM/CRAM/SAM files when installed."""
    if not _HAS_PYSAM:  # pragma: no cover
        raise RuntimeError("pysam is not installed")

    suffix = path.suffix.lower()
    mode = "rc" if suffix == ".cram" else ("r" if suffix == ".sam" else "rb")
    fwd_by_chrom: dict[str, list[int]] = defaultdict(list)
    rev_by_chrom: dict[str, list[int]] = defaultdict(list)

    with pysam.AlignmentFile(str(path), mode, threads=max(1, threads)) as aln:
        ref_names = list(aln.references)
        if chrom is not None and chrom not in ref_names:
            return
        if chrom is not None and _has_alignment_index(path):
            iterator = aln.fetch(chrom)
        else:
            iterator = aln.fetch(until_eof=True)

        for read in iterator:
            ref_id = read.reference_id
            if ref_id < 0:
                continue
            rchrom = ref_names[ref_id]
            if chrom is not None and rchrom != chrom:
                continue
            flag = read.flag
            if (flag & reject_flags) != 0:
                continue
            if read.mapping_quality < min_mapq:
                continue
            if require_proper_pair and (flag & 0x2) == 0:
                continue
            tlen = read.template_length
            abs_tlen = abs(tlen)
            if min_insert >= 0 and abs_tlen < min_insert:
                continue
            if max_insert >= 0 and abs_tlen > max_insert:
                continue

            pos = read.reference_start
            if pos < 0:
                continue
            is_paired = (flag & 0x1) != 0
            is_rev = (flag & 0x10) != 0

            if read_mode_id == 0:
                if is_paired and (flag & 0x40) == 0:
                    continue
                if not is_rev:
                    coord, strand = pos + 1, 0
                else:
                    ref_len = read.reference_length or 0
                    if ref_len <= 0:
                        continue
                    coord, strand = pos + ref_len, 1
            elif read_mode_id == 1:
                if not is_paired or (flag & 0x80) == 0:
                    continue
                if not is_rev:
                    coord, strand = pos + 1, 0
                else:
                    ref_len = read.reference_length or 0
                    if ref_len <= 0:
                        continue
                    coord, strand = pos + ref_len, 1
            elif read_mode_id == 2:
                if not is_rev:
                    coord, strand = pos + 1, 0
                else:
                    ref_len = read.reference_length or 0
                    if ref_len <= 0:
                        continue
                    coord, strand = pos + ref_len, 1
            else:
                if not is_paired or (flag & 0x2) == 0 or (flag & 0x40) == 0 or tlen == 0:
                    continue
                if tlen > 0:
                    coord, strand = ((pos + 1) * 2 + tlen - 1) // 2, 0
                else:
                    ref_len = read.reference_length or 0
                    if ref_len <= 0:
                        continue
                    coord, strand = ((pos + ref_len) * 2 + tlen + 1) // 2, 1

            if shift != 0:
                coord = coord + shift if strand == 0 else coord - shift
            if coord < 1:
                coord = 1

            if strand == 0:
                fwd_by_chrom[rchrom].append(coord)
            else:
                rev_by_chrom[rchrom].append(coord)

    for rchrom in ref_names:
        f_list = fwd_by_chrom.get(rchrom)
        r_list = rev_by_chrom.get(rchrom)
        if not f_list and not r_list:
            continue
        fwd_pos, fwd_cnt = _aggregate_positions(
            [np.asarray(f_list, dtype=np.int64)] if f_list else []
        )
        rev_pos, rev_cnt = _aggregate_positions(
            [np.asarray(r_list, dtype=np.int64)] if r_list else []
        )
        yield ChromosomeReads(
            chrom=rchrom,
            fwd_pos=fwd_pos,
            fwd_cnt=fwd_cnt,
            rev_pos=rev_pos,
            rev_cnt=rev_cnt,
        )


def _iter_sam_text(
    path: Path,
    *,
    read_mode_id: int,
    min_mapq: int,
    reject_flags: int,
    require_proper_pair: bool,
    min_insert: int,
    max_insert: int,
    shift: int,
    chrom: str | None,
) -> Iterator[ChromosomeReads]:
    """Pure-Python text SAM fallback when neither samtools nor pysam is available."""
    ref_order: list[str] = []
    ref_seen: set[str] = set()
    fwd_by_chrom: dict[str, list[int]] = defaultdict(list)
    rev_by_chrom: dict[str, list[int]] = defaultdict(list)

    with _open_text_read(path) as fh:
        for line in fh:
            if not line:
                continue
            if line[0] == "@":
                if line.startswith("@SQ"):
                    for tok in line.rstrip("\r\n").split("\t")[1:]:
                        if tok.startswith("SN:"):
                            sn = tok[3:]
                            if sn not in ref_seen:
                                ref_seen.add(sn)
                                ref_order.append(sn)
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            rname = parts[2]
            if rname == "*":
                continue
            if chrom is not None and rname != chrom:
                continue
            flag = int(parts[1])
            if (flag & reject_flags) != 0:
                continue
            mapq = int(parts[4])
            if mapq < min_mapq:
                continue
            if require_proper_pair and (flag & 0x2) == 0:
                continue
            tlen = int(parts[8])
            abs_tlen = abs(tlen)
            if min_insert >= 0 and abs_tlen < min_insert:
                continue
            if max_insert >= 0 and abs_tlen > max_insert:
                continue

            pos1 = int(parts[3])
            if pos1 <= 0:
                continue
            pos0 = pos1 - 1
            is_paired = (flag & 0x1) != 0
            is_rev = (flag & 0x10) != 0

            def _cigar_ref_len(cigar_str: str) -> int:
                return sum(
                    int(length)
                    for length, op in _CIGAR_TEXT_RE.findall(cigar_str)
                    if op in _REF_CIGAR_OPS
                )

            if read_mode_id == 0:
                if is_paired and (flag & 0x40) == 0:
                    continue
                if not is_rev:
                    coord, strand = pos1, 0
                else:
                    rlen = _cigar_ref_len(parts[5])
                    if rlen <= 0:
                        continue
                    coord, strand = pos0 + rlen, 1
            elif read_mode_id == 1:
                if not is_paired or (flag & 0x80) == 0:
                    continue
                if not is_rev:
                    coord, strand = pos1, 0
                else:
                    rlen = _cigar_ref_len(parts[5])
                    if rlen <= 0:
                        continue
                    coord, strand = pos0 + rlen, 1
            elif read_mode_id == 2:
                if not is_rev:
                    coord, strand = pos1, 0
                else:
                    rlen = _cigar_ref_len(parts[5])
                    if rlen <= 0:
                        continue
                    coord, strand = pos0 + rlen, 1
            else:
                if not is_paired or (flag & 0x2) == 0 or (flag & 0x40) == 0 or tlen == 0:
                    continue
                if tlen > 0:
                    coord, strand = (pos1 * 2 + tlen - 1) // 2, 0
                else:
                    rlen = _cigar_ref_len(parts[5])
                    if rlen <= 0:
                        continue
                    coord, strand = ((pos0 + rlen) * 2 + tlen + 1) // 2, 1

            if shift != 0:
                coord = coord + shift if strand == 0 else coord - shift
            if coord < 1:
                coord = 1

            if rname not in ref_seen:
                ref_seen.add(rname)
                ref_order.append(rname)
            if strand == 0:
                fwd_by_chrom[rname].append(coord)
            else:
                rev_by_chrom[rname].append(coord)

    for rname in ref_order:
        f_list = fwd_by_chrom.get(rname)
        r_list = rev_by_chrom.get(rname)
        if not f_list and not r_list:
            continue
        fwd_pos, fwd_cnt = _aggregate_positions(
            [np.asarray(f_list, dtype=np.int64)] if f_list else []
        )
        rev_pos, rev_cnt = _aggregate_positions(
            [np.asarray(r_list, dtype=np.int64)] if r_list else []
        )
        yield ChromosomeReads(
            chrom=rname,
            fwd_pos=fwd_pos,
            fwd_cnt=fwd_cnt,
            rev_pos=rev_pos,
            rev_cnt=rev_cnt,
        )


def iter_bam_chromosomes(
    path: str | Path,
    *,
    read_mode: str = "read1",
    min_mapq: int = 0,
    filter_duplicates: bool = True,
    proper_pair: bool = False,
    min_insert: int | None = None,
    max_insert: int | None = None,
    shift: int = 0,
    chrom: str | None = None,
    threads: int = 1,
) -> Iterator[ChromosomeReads]:
    """Stream per-chromosome 1-based tag counts directly from a BAM/CRAM/SAM file.

    Follows exact Pugh Lab ScriptManager ``bam-to-scidx`` 1-based coordinate
    conventions for single-end and paired-end alignments.
    """
    if read_mode not in _READ_MODE_MAP:
        raise ValueError(
            f"Unsupported read_mode {read_mode!r}; expected one of {tuple(_READ_MODE_MAP)}"
        )

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Alignment file not found: {p}")

    read_mode_id = _READ_MODE_MAP[read_mode]
    reject_flags = _BASE_REJECT_FLAGS | (_DUP_FLAG if filter_duplicates else 0)
    min_ins = -1 if min_insert is None else int(min_insert)
    max_ins = -1 if max_insert is None else int(max_insert)
    n_threads = max(1, int(threads))
    suffix = p.suffix.lower()

    samtools_bin = _find_samtools()

    # CRAM / SAM or multi-threaded BAM via samtools streaming into binary BAM scanner
    if suffix in (".cram", ".sam"):
        if samtools_bin is not None:
            chunks = _iter_samtools_chunks(p, samtools_bin, n_threads, chrom)
            yield from _iter_uncompressed_bam_stream(
                chunks,
                read_mode_id=read_mode_id,
                min_mapq=int(min_mapq),
                reject_flags=reject_flags,
                require_proper_pair=bool(proper_pair),
                min_insert=min_ins,
                max_insert=max_ins,
                shift=int(shift),
                chrom=chrom,
            )
            return
        if _HAS_PYSAM:
            yield from _iter_bam_pysam(
                p,
                read_mode_id=read_mode_id,
                min_mapq=int(min_mapq),
                reject_flags=reject_flags,
                require_proper_pair=bool(proper_pair),
                min_insert=min_ins,
                max_insert=max_ins,
                shift=int(shift),
                chrom=chrom,
                threads=n_threads,
            )
            return
        if suffix == ".sam":
            yield from _iter_sam_text(
                p,
                read_mode_id=read_mode_id,
                min_mapq=int(min_mapq),
                reject_flags=reject_flags,
                require_proper_pair=bool(proper_pair),
                min_insert=min_ins,
                max_insert=max_ins,
                shift=int(shift),
                chrom=chrom,
            )
            return
        raise RuntimeError(
            "Reading CRAM files requires `samtools` on PATH or `pysam` installed."
        )

    if n_threads > 1 and samtools_bin is not None:
        chunks = _iter_samtools_chunks(p, samtools_bin, n_threads, chrom)
        yield from _iter_uncompressed_bam_stream(
            chunks,
            read_mode_id=read_mode_id,
            min_mapq=int(min_mapq),
            reject_flags=reject_flags,
            require_proper_pair=bool(proper_pair),
            min_insert=min_ins,
            max_insert=max_ins,
            shift=int(shift),
            chrom=chrom,
        )
        return

    # Primary fast path: native BGZF block decompressor + Numba binary BAM scanner
    with p.open("rb") as fh:
        chunks = _iter_bgzf_chunks(fh)
        yield from _iter_uncompressed_bam_stream(
            chunks,
            read_mode_id=read_mode_id,
            min_mapq=int(min_mapq),
            reject_flags=reject_flags,
            require_proper_pair=bool(proper_pair),
            min_insert=min_ins,
            max_insert=max_ins,
            shift=int(shift),
            chrom=chrom,
        )


# ---------------------------------------------------------------------------
# Text Read Formats (.idx / .scidx / .tab / .gff / .gff3 / .bed, incl. .gz)
# ---------------------------------------------------------------------------


def _open_text_read(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def _open_text_write(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("wt", encoding="utf-8")


def _effective_suffix(path: Path) -> str:
    """Return lowercase format suffix after stripping an optional ``.gz``."""
    s = path.name.lower()
    if s.endswith(".gz"):
        s = s[:-3]
    dot = s.rfind(".")
    return s[dot:] if dot >= 0 else ""


def _parse_int_or_none(tok: str) -> int | None:
    try:
        return int(tok)
    except ValueError:
        return None


def _parse_count(tok: str, default_for_dot: int = 1) -> int:
    s = tok.strip()
    if not s or s == ".":
        return default_for_dot
    try:
        val = int(s)
        return val if val > 0 else 0
    except ValueError:
        try:
            fval = float(s)
        except ValueError:
            return 0
        if fval <= 0.0:
            return 0
        return max(1, int(round(fval)))


def _iter_idx_chromosomes(
    path: Path,
    *,
    shift: int = 0,
    chrom: str | None = None,
) -> Iterator[ChromosomeReads]:
    """Read 4- or 5-column `.idx`/`.scidx`/`.tab` files, yielding ChromosomeReads."""
    chrom_order: list[str] = []
    chrom_seen: set[str] = set()
    fwd_pos_map: dict[str, list[int]] = defaultdict(list)
    fwd_cnt_map: dict[str, list[int]] = defaultdict(list)
    rev_pos_map: dict[str, list[int]] = defaultdict(list)
    rev_cnt_map: dict[str, list[int]] = defaultdict(list)

    with _open_text_read(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line[0] == "#":
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                parts = line.split()
                if len(parts) < 4:
                    continue
            pos = _parse_int_or_none(parts[1])
            if pos is None:
                continue  # header line (e.g. "chrom\tindex\tforward\treverse")
            cname = parts[0]
            if chrom is not None and cname != chrom:
                continue

            fwd = _parse_count(parts[2], default_for_dot=0)
            rev = _parse_count(parts[3], default_for_dot=0)
            if fwd <= 0 and rev <= 0:
                continue

            if cname not in chrom_seen:
                chrom_seen.add(cname)
                chrom_order.append(cname)

            if fwd > 0:
                fpos = pos + shift if shift else pos
                if fpos < 1:
                    fpos = 1
                fwd_pos_map[cname].append(fpos)
                fwd_cnt_map[cname].append(fwd)
            if rev > 0:
                rpos = pos - shift if shift else pos
                if rpos < 1:
                    rpos = 1
                rev_pos_map[cname].append(rpos)
                rev_cnt_map[cname].append(rev)

    for cname in chrom_order:
        fp = fwd_pos_map.get(cname)
        rp = rev_pos_map.get(cname)
        if not fp and not rp:
            continue
        fwd_pos, fwd_cnt = (
            _aggregate_positions(
                [np.asarray(fp, dtype=np.int64)],
                [np.asarray(fwd_cnt_map[cname], dtype=np.int64)],
            )
            if fp
            else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        rev_pos, rev_cnt = (
            _aggregate_positions(
                [np.asarray(rp, dtype=np.int64)],
                [np.asarray(rev_cnt_map[cname], dtype=np.int64)],
            )
            if rp
            else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        if fwd_pos.size > 0 or rev_pos.size > 0:
            yield ChromosomeReads(
                chrom=cname,
                fwd_pos=fwd_pos,
                fwd_cnt=fwd_cnt,
                rev_pos=rev_pos,
                rev_cnt=rev_cnt,
            )


def _iter_gff_reads_chromosomes(
    path: Path,
    *,
    shift: int = 0,
    chrom: str | None = None,
) -> Iterator[ChromosomeReads]:
    """Read GFF/GFF3 read files, handling `.` and float scores safely."""
    chrom_order: list[str] = []
    chrom_seen: set[str] = set()
    fwd_pos_map: dict[str, list[int]] = defaultdict(list)
    fwd_cnt_map: dict[str, list[int]] = defaultdict(list)
    rev_pos_map: dict[str, list[int]] = defaultdict(list)
    rev_cnt_map: dict[str, list[int]] = defaultdict(list)

    with _open_text_read(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line[0] == "#":
                continue
            if line.startswith(("track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 7:
                continue
            start = _parse_int_or_none(parts[3])
            end = _parse_int_or_none(parts[4])
            if start is None or end is None:
                continue
            cname = parts[0]
            if chrom is not None and cname != chrom:
                continue

            cnt = _parse_count(parts[5], default_for_dot=1)
            if cnt <= 0:
                continue

            strand = parts[6].strip()
            if cname not in chrom_seen:
                chrom_seen.add(cname)
                chrom_order.append(cname)

            if strand == "-":
                pos = end - shift if shift else end
                if pos < 1:
                    pos = 1
                rev_pos_map[cname].append(pos)
                rev_cnt_map[cname].append(cnt)
            else:
                pos = start + shift if shift else start
                if pos < 1:
                    pos = 1
                fwd_pos_map[cname].append(pos)
                fwd_cnt_map[cname].append(cnt)

    for cname in chrom_order:
        fp = fwd_pos_map.get(cname)
        rp = rev_pos_map.get(cname)
        if not fp and not rp:
            continue
        fwd_pos, fwd_cnt = (
            _aggregate_positions(
                [np.asarray(fp, dtype=np.int64)],
                [np.asarray(fwd_cnt_map[cname], dtype=np.int64)],
            )
            if fp
            else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        rev_pos, rev_cnt = (
            _aggregate_positions(
                [np.asarray(rp, dtype=np.int64)],
                [np.asarray(rev_cnt_map[cname], dtype=np.int64)],
            )
            if rp
            else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        if fwd_pos.size > 0 or rev_pos.size > 0:
            yield ChromosomeReads(
                chrom=cname,
                fwd_pos=fwd_pos,
                fwd_cnt=fwd_cnt,
                rev_pos=rev_pos,
                rev_cnt=rev_cnt,
            )


def _iter_bed_reads_chromosomes(
    path: Path,
    *,
    shift: int = 0,
    chrom: str | None = None,
) -> Iterator[ChromosomeReads]:
    """Read 3+/6-column BED read files (`start+1` for `+`, `end` for `-`)."""
    chrom_order: list[str] = []
    chrom_seen: set[str] = set()
    fwd_pos_map: dict[str, list[int]] = defaultdict(list)
    rev_pos_map: dict[str, list[int]] = defaultdict(list)

    with _open_text_read(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line[0] == "#":
                continue
            if line.startswith(("track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
                if len(parts) < 3:
                    continue
            start0 = _parse_int_or_none(parts[1])
            end1 = _parse_int_or_none(parts[2])
            if start0 is None or end1 is None:
                continue
            cname = parts[0]
            if chrom is not None and cname != chrom:
                continue

            strand = parts[5].strip() if len(parts) >= 6 else "+"
            if cname not in chrom_seen:
                chrom_seen.add(cname)
                chrom_order.append(cname)

            if strand == "-":
                pos = end1 - shift if shift else end1
                if pos < 1:
                    pos = 1
                rev_pos_map[cname].append(pos)
            else:
                pos = (start0 + 1) + shift if shift else (start0 + 1)
                if pos < 1:
                    pos = 1
                fwd_pos_map[cname].append(pos)

    for cname in chrom_order:
        fp = fwd_pos_map.get(cname)
        rp = rev_pos_map.get(cname)
        if not fp and not rp:
            continue
        fwd_pos, fwd_cnt = _aggregate_positions(
            [np.asarray(fp, dtype=np.int64)] if fp else []
        )
        rev_pos, rev_cnt = _aggregate_positions(
            [np.asarray(rp, dtype=np.int64)] if rp else []
        )
        if fwd_pos.size > 0 or rev_pos.size > 0:
            yield ChromosomeReads(
                chrom=cname,
                fwd_pos=fwd_pos,
                fwd_cnt=fwd_cnt,
                rev_pos=rev_pos,
                rev_cnt=rev_cnt,
            )


def iter_reads_chromosomes(
    path: str | Path,
    **bam_kwargs,
) -> Iterator[ChromosomeReads]:
    """Auto-detect alignment or read-count file format and stream `ChromosomeReads`.

    Supports `.bam`, `.cram`, `.sam`, `.idx`, `.scidx`, `.tab`, `.gff`, `.gff3`,
    and `.bed` (including `.gz` compressed text files). Empty or header-only
    files yield zero items cleanly.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")

    raw_suffix = p.suffix.lower()
    if raw_suffix in (".bam", ".cram", ".sam"):
        yield from iter_bam_chromosomes(p, **bam_kwargs)
        return

    eff_suffix = _effective_suffix(p)
    shift = int(bam_kwargs.get("shift", 0) or 0)
    chrom = bam_kwargs.get("chrom", None)

    if eff_suffix in (".idx", ".scidx", ".tab", ".tsv", ".txt"):
        yield from _iter_idx_chromosomes(p, shift=shift, chrom=chrom)
        return
    if eff_suffix in (".gff", ".gff3"):
        yield from _iter_gff_reads_chromosomes(p, shift=shift, chrom=chrom)
        return
    if eff_suffix in (".bed", ".bed6"):
        yield from _iter_bed_reads_chromosomes(p, shift=shift, chrom=chrom)
        return

    # Fallback: sniff magic bytes for BAM
    with p.open("rb") as fh:
        head = fh.read(4)
    if head == b"BAM\x01" or (len(head) >= 2 and head[0] == 0x1F and head[1] == 0x8B):
        try:
            with p.open("rb") as fh:
                first_chunk = next(_iter_bgzf_chunks(fh, batch_target_bytes=65536), b"")
            if first_chunk[:4] == b"BAM\x01":
                yield from iter_bam_chromosomes(p, **bam_kwargs)
                return
        except Exception:
            pass

    raise ValueError(f"Unrecognized input file format for {p}")


# ---------------------------------------------------------------------------
# scIDX & Peak File Readers / Writers
# ---------------------------------------------------------------------------


def write_scidx(
    chrom_reads: ChromosomeReads | Iterable[ChromosomeReads],
    output_path: str | Path,
    include_header: bool = True,
) -> Path:
    """Write `ChromosomeReads` to a 5-column scIDX/IDX file (plain or `.gz`)."""
    out = Path(output_path)
    items: Iterable[ChromosomeReads] = (
        (chrom_reads,) if isinstance(chrom_reads, ChromosomeReads) else chrom_reads
    )

    with _open_text_write(out) as fh:
        if include_header:
            fh.write("chrom\tindex\tforward\treverse\tvalue\n")

        for cr in items:
            fp, fc = cr.fwd_pos, cr.fwd_cnt
            rp, rc = cr.rev_pos, cr.rev_cnt
            nf, nr = fp.size, rp.size
            if nf == 0 and nr == 0:
                continue

            if nf == 0:
                lines = [
                    f"{cr.chrom}\t{int(p)}\t0\t{int(c)}\t{int(c)}\n"
                    for p, c in zip(rp, rc)
                ]
                fh.writelines(lines)
                continue

            if nr == 0:
                lines = [
                    f"{cr.chrom}\t{int(p)}\t{int(c)}\t0\t{int(c)}\n"
                    for p, c in zip(fp, fc)
                ]
                fh.writelines(lines)
                continue

            all_pos = np.union1d(fp, rp)
            fwd_full = np.zeros(all_pos.size, dtype=np.int64)
            rev_full = np.zeros(all_pos.size, dtype=np.int64)
            fwd_full[np.searchsorted(all_pos, fp)] = fc
            rev_full[np.searchsorted(all_pos, rp)] = rc
            tot_full = fwd_full + rev_full
            cname = cr.chrom
            fh.writelines(
                f"{cname}\t{int(p)}\t{int(f)}\t{int(r)}\t{int(t)}\n"
                for p, f, r, t in zip(all_pos, fwd_full, rev_full, tot_full)
            )

    return out


def _format_score(val: float) -> str:
    if val == int(val):
        return str(int(val))
    return f"{val:.6g}"


def _parse_gff_attrs(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for item in attr_str.split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        attrs[k.strip()] = v.strip()
    return attrs


def read_called_peaks(path: str | Path) -> list[CalledPeak]:
    """Read called peaks from GFF/GFF3, BED, narrowPeak, or TXT (plain or `.gz`)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Peak file not found: {p}")

    eff = _effective_suffix(p)
    peaks: list[CalledPeak] = []

    with _open_text_read(p) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line[0] == "#":
                continue
            if line.startswith(("track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                parts = line.split()
                if len(parts) < 5:
                    continue

            # Detect format by extension and column count
            if eff in (".narrowpeak",) or (eff == ".bed" and len(parts) == 10):
                start0 = _parse_int_or_none(parts[1])
                end1 = _parse_int_or_none(parts[2])
                if start0 is None or end1 is None:
                    continue
                start1 = start0 + 1
                strand = parts[5] if len(parts) >= 6 else "."
                val = float(parts[6]) if len(parts) >= 7 and parts[6] != "." else float(parts[4])
                offset = _parse_int_or_none(parts[9]) if len(parts) >= 10 else None
                index = (
                    (start0 + offset + 1)
                    if (offset is not None and offset >= 0)
                    else (start1 + end1) // 2
                )
                peaks.append(
                    CalledPeak(
                        chrom=parts[0],
                        strand=strand,
                        index=index,
                        start=start1,
                        end=end1,
                        value=val,
                    )
                )
            elif eff in (".bed", ".bed6"):
                start0 = _parse_int_or_none(parts[1])
                end1 = _parse_int_or_none(parts[2])
                if start0 is None or end1 is None:
                    continue
                start1 = start0 + 1
                val = float(parts[4]) if parts[4] != "." else 0.0
                strand = parts[5] if len(parts) >= 6 else "."
                peaks.append(
                    CalledPeak(
                        chrom=parts[0],
                        strand=strand,
                        index=(start1 + end1) // 2,
                        start=start1,
                        end=end1,
                        value=val,
                    )
                )
            elif len(parts) >= 9 and _parse_int_or_none(parts[3]) is not None:
                start1 = int(parts[3])
                end1 = _parse_int_or_none(parts[4])
                if end1 is None:
                    continue
                val = float(parts[5]) if parts[5] != "." else 0.0
                strand = parts[6]
                attrs = _parse_gff_attrs(parts[8])
                stddev = float(attrs["stddev"]) if "stddev" in attrs else 0.0
                height = float(attrs["height"]) if "height" in attrs else 0.0
                index = (
                    int(attrs["index"])
                    if "index" in attrs and _parse_int_or_none(attrs["index"]) is not None
                    else (start1 + end1) // 2
                )
                peaks.append(
                    CalledPeak(
                        chrom=parts[0],
                        strand=strand,
                        index=index,
                        start=start1,
                        end=end1,
                        value=val,
                        stddev=stddev,
                        height=height,
                    )
                )
            else:
                # 5+ col TXT: chrom, strand, start, end, value[, stddev, height]
                start1 = _parse_int_or_none(parts[2])
                end1 = _parse_int_or_none(parts[3])
                if start1 is None or end1 is None:
                    continue
                val = float(parts[4]) if parts[4] != "." else 0.0
                stddev = float(parts[5]) if len(parts) >= 6 and parts[5] != "." else 0.0
                height = float(parts[6]) if len(parts) >= 7 and parts[6] != "." else 0.0
                peaks.append(
                    CalledPeak(
                        chrom=parts[0],
                        strand=parts[1],
                        index=(start1 + end1) // 2,
                        start=start1,
                        end=end1,
                        value=val,
                        stddev=stddev,
                        height=height,
                    )
                )

    return peaks


def write_called_peaks(
    peaks: Sequence[CalledPeak],
    output_path: str | Path,
    fmt: str = "gff",
) -> Path:
    """Write called peaks in `gff`, `bed`, `narrowpeak`, or `txt` format (plain or `.gz`)."""
    out = Path(output_path)
    norm_fmt = fmt.lower()
    if norm_fmt == "gff3":
        norm_fmt = "gff"
    if norm_fmt not in ("gff", "bed", "narrowpeak", "txt"):
        raise ValueError(
            f"Unsupported peak output format {fmt!r}; expected 'gff', 'bed', 'narrowpeak', or 'txt'"
        )

    with _open_text_write(out) as fh:
        if norm_fmt == "gff":
            fh.writelines(
                f"{p.chrom}\tgenetrack\t.\t{p.start}\t{p.end}\t{_format_score(p.value)}"
                f"\t{p.strand}\t.\tstddev={p.stddev:.6f};height={p.height:.6f}\n"
                for p in peaks
            )
        elif norm_fmt == "txt":
            fh.write("chrom\tstrand\tstart\tend\tvalue\n")
            fh.writelines(
                f"{p.chrom}\t{p.strand}\t{p.start}\t{p.end}\t{_format_score(p.value)}\n"
                for p in peaks
            )
        elif norm_fmt == "bed":
            fh.writelines(
                f"{p.chrom}\t{max(0, p.start - 1)}\t{p.end}\t"
                f"{p.chrom}:{p.start}-{p.end}\t{_format_score(p.value)}\t{p.strand}\n"
                for p in peaks
            )
        elif norm_fmt == "narrowpeak":
            lines: list[str] = []
            for idx_i, p in enumerate(peaks, start=1):
                start0 = max(0, p.start - 1)
                int_score = min(1000, max(0, int(round(p.value))))
                peak_offset = max(0, (p.index - 1) - start0)
                lines.append(
                    f"{p.chrom}\t{start0}\t{p.end}\tpeak_{idx_i}\t{int_score}\t"
                    f"{p.strand}\t{p.value:.6g}\t-1\t-1\t{peak_offset}\n"
                )
            fh.writelines(lines)

    return out


def read_replicate_peaks(
    path: str | Path,
    replicate_id: int,
) -> list[ReplicatePeak]:
    """Read peaks for replicate matching from cwpair/genetrack GFF, TXT, or BED (plain or `.gz`)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Replicate peak file not found: {p}")

    eff = _effective_suffix(p)
    peaks: list[ReplicatePeak] = []

    with _open_text_read(p) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line[0] == "#":
                continue
            if line.startswith(("track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                parts = line.split()
                if len(parts) < 5:
                    continue

            if len(parts) >= 9 and _parse_int_or_none(parts[3]) is not None:
                start1 = int(parts[3])
                end1 = _parse_int_or_none(parts[4])
                if end1 is None:
                    continue
                mid = (start1 + end1) // 2
                val = float(parts[5]) if parts[5] != "." else 0.0
                strand = parts[6].strip() or "."
                attrs = _parse_gff_attrs(parts[8])
                dist = 0
                if "cw_distance" in attrs:
                    try:
                        dist = int(round(float(attrs["cw_distance"])))
                    except ValueError:
                        dist = 0
                peaks.append(
                    ReplicatePeak(
                        chrom=parts[0],
                        midpoint=mid,
                        value=val,
                        distance=dist,
                        replicate_id=replicate_id,
                        strand=strand,
                    )
                )
            elif eff in (".bed", ".bed6"):
                start0 = _parse_int_or_none(parts[1])
                end1 = _parse_int_or_none(parts[2])
                if start0 is None or end1 is None:
                    continue
                mid = (start0 + 1 + end1) // 2
                val = float(parts[4]) if parts[4] != "." else 0.0
                strand = parts[5].strip() if len(parts) >= 6 else "."
                peaks.append(
                    ReplicatePeak(
                        chrom=parts[0],
                        midpoint=mid,
                        value=val,
                        distance=0,
                        replicate_id=replicate_id,
                        strand=strand,
                    )
                )
            else:
                # cwpair TXT: chrom, mid, mid+1, value, distance
                c1 = _parse_int_or_none(parts[1])
                c2 = _parse_int_or_none(parts[2])
                if c1 is not None and c2 is not None:
                    mid = (c1 + c2) // 2
                    val = float(parts[3]) if parts[3] != "." else 0.0
                    dist = int(round(float(parts[4]))) if parts[4] != "." else 0
                    peaks.append(
                        ReplicatePeak(
                            chrom=parts[0],
                            midpoint=mid,
                            value=val,
                            distance=dist,
                            replicate_id=replicate_id,
                            strand=".",
                        )
                    )
                else:
                    # genetrack TXT: chrom, strand, start, end, value
                    s1 = _parse_int_or_none(parts[2])
                    e1 = _parse_int_or_none(parts[3])
                    if s1 is None or e1 is None:
                        continue
                    val = float(parts[4]) if parts[4] != "." else 0.0
                    peaks.append(
                        ReplicatePeak(
                            chrom=parts[0],
                            midpoint=(s1 + e1) // 2,
                            value=val,
                            distance=0,
                            replicate_id=replicate_id,
                            strand=parts[1].strip() or ".",
                        )
                    )

    return peaks

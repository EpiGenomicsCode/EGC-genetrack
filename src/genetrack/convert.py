"""Modernized Python replacement for ``convert_Genetrack-GFF_to_RepMatch-GFF.pl``.

Converts GeneTrack GFF files into RepMatch-compatible GFF files with
``cw_distance=<fragment_size>`` in column 9, with optional midpoint
recentering and strand-aware fragment shifting.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import TextIO

__all__ = ["convert_genetrack_to_repmatch_gff"]


def _is_gzip_file(path: Path) -> bool:
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _open_read(path: Path) -> TextIO:
    if _is_gzip_file(path):
        return gzip.open(path, mode="rt", encoding="utf-8", errors="replace")
    return path.open(mode="r", encoding="utf-8", errors="replace")


def _open_write(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, mode="wt", encoding="utf-8")
    return path.open(mode="w", encoding="utf-8")


def _parse_int(token: str) -> int:
    token = token.strip()
    try:
        return int(token)
    except ValueError:
        return int(round(float(token)))


def convert_genetrack_to_repmatch_gff(
    input_path: str | Path,
    output_path: str | Path,
    fragment_size: int = 0,
    *,
    shift_strands: bool = False,
    recenter_to_midpoint: bool = False,
) -> int:
    """Convert a GeneTrack GFF file to a RepMatch-compatible GFF file.

    Parameters
    ----------
    input_path:
        Source GeneTrack GFF file (plain text or ``.gz``).
    output_path:
        Destination RepMatch GFF file (written gzipped if suffix is ``.gz``).
    fragment_size:
        Value written to column 9 as ``cw_distance=<fragment_size>``. When
        ``shift_strands=True``, ``+`` strand peaks are shifted by
        ``+fragment_size // 2`` and ``-`` strand peaks by ``-fragment_size // 2``
        (clamped to ``>= 1``).
    shift_strands:
        If ``True``, recenter to midpoint and apply strand-aware half-fragment
        shifting, setting ``start = center`` and ``end = center + 1``.
    recenter_to_midpoint:
        If ``True``, recenter to ``center = (start + end) // 2`` and set
        ``start = center`` and ``end = center + 1``.

    Returns
    -------
    int
        Number of converted peak records written.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frag = int(fragment_size)
    half_frag = frag // 2
    converted = 0

    with _open_read(in_path) as fin, _open_write(out_path) as fout:
        for raw_line in fin:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            cols = line.split("\t") if "\t" in line else line.split()
            if len(cols) < 8:
                continue

            try:
                start = _parse_int(cols[3])
                end = _parse_int(cols[4])
            except ValueError:
                # Skip non-numeric header row
                continue

            strand = cols[6].strip()
            if recenter_to_midpoint or shift_strands:
                center = (start + end) // 2
                if shift_strands:
                    if strand == "+":
                        center = max(1, center + half_frag)
                    elif strand == "-":
                        center = max(1, center - half_frag)
                else:
                    center = max(1, center)
                out_start = center
                out_end = center + 1
            else:
                out_start = start
                out_end = end

            out_cols = [
                cols[0].strip(),
                cols[1].strip(),
                cols[2].strip(),
                str(out_start),
                str(out_end),
                cols[5].strip(),
                strand,
                cols[7].strip(),
                f"cw_distance={frag}",
            ]
            fout.write("\t".join(out_cols) + "\n")
            converted += 1

    return converted

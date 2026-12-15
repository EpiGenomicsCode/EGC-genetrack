# EGC-genetrack

Modernized, bug-fixed, and high-speed Python suite consolidating **GeneTrack**, **CWPair**, and **RepMatch** for high-resolution ChIP-exo, ChIP-seq, MNase-seq, and ATAC-seq genomics.

## Background

**GeneTrack** ([Albert et al., *Bioinformatics* 2008, PMID: 18388141](https://pubmed.ncbi.nlm.nih.gov/18388141/)), **CWPair** (Watson/Crick strand peak pairing), and **RepMatch** (multi-replicate peak matching), originally distributed via [`ialbert/chipexo`](https://github.com/ialbert/chipexo) and Pugh Lab ChIP-exo workflows, form the analytical backbone of dozens of high-resolution protein–DNA interaction studies.

`EGC-genetrack` modernizes and consolidates these tools while preserving their distinct, interoperable research roles:

- **`genetrack`** — Strand-specific Gaussian-smoothing peak caller with exclusion-zone calling, now reading **directly from `.bam`/`.cram`/`.sam`** (no `.idx`/`.scidx` conversion required) as well as `.scidx`/`.idx`, `.gff`, and `.bed` files.
- **`cwpair`** — Pairs complementary Watson (`+`) and Crick (`-`) peaks into high-resolution binding footprints using `mode`, `closest`, or `largest` matching with distance histograms and summary statistics.
- **`repmatch`** — Matches peaks or peak-pairs across 2 or more biological replicates with median-ratio read count normalization, supporting both `cwpair` outputs and **direct `genetrack` GFF outputs** (optional `--strand-aware`).
- **`gff2repmatch`** — Modern Python replacement for `convert_Genetrack-GFF_to_RepMatch-GFF.pl` (with optional midpoint recentering and strand-specific fragment shifting).
- **`egc-genetrack`** — Unified CLI exposing `call`, `pair`, `repmatch`, `bam2idx`, `gff2repmatch`, and an end-to-end `pipeline` subcommand.

The original four legacy scripts are preserved untouched under [`legacy/`](legacy/) as regression oracles.

---

## Installation

Requires Python `>=3.10`.

```bash
# Using uv (recommended)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"

# Optional pysam backend (native BGZF/BAM + Numba parser works out of the box without pysam)
pip install -e ".[bam]"
```

Direct BAM reading works out of the box via a native BGZF block decompressor paired with a Numba-compiled binary SAMv1 BAM record scanner, with optional multi-threaded `samtools view -u` acceleration (for `--threads > 1` or `.cram`/`.sam`) and optional `pysam` support.

---

## Direct BAM Support & Read Extraction Modes

`genetrack` extracts 1-based strand-specific genomic coordinates directly from BAM alignments following Pugh Lab / ScriptManager `bam-to-scidx` conventions:

| `--read-mode` | Behavior (1-based coordinates) | Typical Assay |
|---|---|---|
| `read1` *(default)* | 5′ end of Read 1 for paired-end BAMs, or 5′ end of all mapped reads for single-end BAMs (`pos + 1` on `+`, `pos + cigar_ref_len` on `-`). | ChIP-exo, single-end ChIP-seq |
| `read2` | 5′ end of Read 2 for paired-end BAMs. | Paired-end ChIP-exo (sonication/tagmentation end) |
| `all` | 5′ end of every passing primary read (both Read 1 and Read 2). | Paired-end ChIP-seq / ATAC-seq |
| `midpoint` | Fragment midpoint from proper paired-end Read 1 + `TLEN`. | MNase-seq nucleosome dyads |

Default BAM filters exclude unmapped (`0x4`), secondary (`0x100`), QC-fail (`0x200`), supplementary (`0x800`), and PCR/optical duplicate (`0x400`, disable with `--keep-duplicates`) alignments. Additional filters: `--min-mapq`, `--proper-pair`, `--min-insert`, `--max-insert`, `--shift`, and `-c/--chrom`.

---

## Usage

### 1. Standalone Interoperable Tools

```bash
# Call strand-specific peaks directly from a BAM file
genetrack -s 5 -e 20 -F 1 -o rep1_peaks.gff --bedgraph sample_rep1.bam

# Export 1-based scIDX alongside peak calling (or standalone via `egc-genetrack bam2idx`)
genetrack -s 5 -e 20 --export-idx sample_rep1.scidx sample_rep1.bam

# Pair Watson (+) and Crick (-) peaks
cwpair -m mode -u 50 -d 100 -b 1 --output-dir cwpair_rep1 rep1_peaks.gff

# Match paired peaks across 3 replicates (explicit files or directory; no S_ prefix required)
repmatch -m closest -d 50 -r 2 --output-dir repmatch_out \
    cwpair_rep1/S_rep1_peaks.gff \
    cwpair_rep2/S_rep2_peaks.gff \
    cwpair_rep3/S_rep3_peaks.gff

# Match GeneTrack peaks directly across replicates WITHOUT cwpair (e.g. MNase/ATAC/strand-specific)
repmatch -m closest -d 15 -r 2 --strand-aware --output-dir direct_repmatch \
    rep1_peaks.gff rep2_peaks.gff rep3_peaks.gff

# Modern replacement for convert_Genetrack-GFF_to_RepMatch-GFF.pl
gff2repmatch rep1_peaks.gff 35 rep1_for_repmatch.gff --recenter
```

### 2. Unified Workflow CLI (`egc-genetrack`)

```bash
# End-to-end 3-replicate ChIP-exo pipeline directly from BAMs
egc-genetrack pipeline -o results/ -s 5 -e 20 -t 4 \
    sample_rep1.bam sample_rep2.bam sample_rep3.bam

# Direct BAM -> GeneTrack -> RepMatch (skipping CWPair)
egc-genetrack pipeline -o results_direct/ --skip-cwpair --strand-aware \
    sample_rep1.bam sample_rep2.bam sample_rep3.bam

# Standalone BAM to scIDX converter
egc-genetrack bam2idx --read-mode read1 sample_rep1.bam sample_rep1.scidx
```

### 3. Python Library API

```python
from genetrack import (
    call_peaks_file,
    pair_peaks,
    match_replicates,
    ReplicatePeak,
)

# 1. Call peaks directly from BAM
_, peaks = call_peaks_file("sample_rep1.bam", sigma=5.0, exclusion=20, min_reads=1.0)

# 2. Pair Watson/Crick peaks in memory
cw_result = pair_peaks(peaks, method="mode", up_distance=50, down_distance=100, binsize=1)

# 3. Match across replicates
replicates = {
    1: [ReplicatePeak(p.chrom, p.midpoint, p.value, p.cw_distance, 1) for p in cw_result.pairs],
    2: [...],
}
rm_result = match_replicates(replicates, method="closest", distance=50, num_required=2)
```

---

## Summary of Fixed Legacy Bugs

### `genetrack_v2.py` -> `genetrack.caller` & `genetrack.io`
1. **Chunk boundary drop/duplicate bug**: Forward strand used strict `lo < index < hi` (dropping peaks at `lo`, `hi`, and every chunk boundary), while reverse strand used inclusive `lo <= index <= hi` (duplicating peaks on chunk boundaries). Fixed with active-island decomposition and half-open `[proc_start, proc_end)` sub-chunks with sufficient overlap.
2. **Single-coordinate contig drop (`lo == hi`)**: `range(lo, hi, size)` produced zero chunks whenever a contig had reads at a single coordinate. Fixed.
3. **Wraparound artifact in `numpy.roll`**: Boundary reads could wrap around and create false edge maxima. Replaced with explicit zero-padded slice comparisons.
4. **Shoulder / straddling-window tie-breaking bug**: Exclusion sorted only by raw window read sum, allowing a 1-read shoulder to tie and delete an adjacent true peak. Default exclusion now ranks by smoothed Gaussian height `(-height, -value, index)` per Albert et al. (2008), with `--legacy-exclusion` available for comparison.
5. **$O(M^2)$ exclusion deletion & $O(\text{depth})$ `stddev` allocation**: Replaced `del list[i]` with $O(M \log M)$ `bisect` + boolean mask, and replaced `[r for read in reads for r in [read[0]] * read[direction]]` with shifted weighted variance (avoiding `NaN` on empty windows, memory blowups at deep loci, and floating-point cancellation at coordinates `> 2e8`).
6. **Multi-dot filename mangling**: `''.join(fname.split('.')[:-1])` stripped all dots (e.g., `sample.sorted.bam` -> `samplesorted`). Fixed via `os.path.splitext`.
7. **Empty/header-only file `StopIteration` & GFF `.`/float score crash**: Handled cleanly across all text and BAM readers.

### `cwpair_v2.py` -> `genetrack.cwpair`
1. **Silent row-1 drop**: Unconditional `next(reader)` dropped the first peak of every headerless GeneTrack GFF file. Now skips only comments, blank lines, and non-numeric headers.
2. **Python 3 `/ 2` vs `// 2` Crick deletion corruption**: `bisect_left(keys, (start+end)/2)` against integer-floored `keys` deleted the wrong Crick peak (or crashed with `IndexError`) whenever `start + end` was odd. Fixed with midpoint sorting and an $O(1)$-amortized Union-Find next-alive index array (also removing $O(N^2)$ `del` shifts and duplicate-midpoint collisions).
3. **Float `cw_distance=35.0` breaking `repmatch`**: `cw_distance` is now an exact integer (`cw_distance=35`).
4. **`FrequencyDistribution` `+0.5` bias at `binsize=1` & empty crash**: `binsize=1` uses exact integer bins; empty distributions no longer crash `mode()`.
5. **Broken `chr*` natural sort & TXT score-sort `IndexError`**: Structured `PeakPair` objects are sorted via natural chromosome keys (`chr1 < chr2 < chr10 < chrX`) before formatting to GFF or TXT.
6. **Restored `-f` relative 95th-percentile filtering & closed matplotlib figures**: Prevents empty-input `ZeroDivisionError`/`IndexError` and figure memory leaks.

### `repmatch_gff3.py` & `convert_Genetrack-GFF_to_RepMatch-GFF.pl` -> `genetrack.repmatch` & `genetrack.convert`
1. **Python 3 crashes**: Fixed `METHODS.keys() + ['all']`, `dict_values[0]`, `dict_keys[0]`, `values()[:]`, `map` in `xticks`, and float GFF coordinates (`// 2`).
2. **3+-replicate `UnboundLocalError: peak` & cross-chromosome contamination**: Partitioned strictly by chromosome (and optionally strand) with `group.midpoint` reference during group enlargement.
3. **Exclusive `distance_step` upper bound**: `range(0, distance, step)` never tested `distance`; now steps inclusively through `distance`.
4. **0-orphan `KeyError: 1` & 0-median `ZeroDivisionError`**: Handled safely across all normalization and summary steps.
5. **Ragged `detail.txt` on partial matches**: Columns are now strictly aligned in replicate ID order with `.` placeholders for unmatched replicates.
6. **Flexible inputs & native GeneTrack GFF support**: Accepts explicit replicate files without requiring `S_` prefixes, parses `genetrack` GFF directly via `(start + end) // 2`, and provides `gff2repmatch` in Python.

---

## Runtime Benchmarks

Measured on Apple Silicon (Python 3.12, single machine) using [`benchmarks/benchmark_runtime.py`](benchmarks/benchmark_runtime.py) on a **5,000,000-read**, 5-chromosome (`chr1`–`chr5`, 50 Mb total) synthetic ChIP-exo dataset containing 25,000 binding sites (50,000 strand-specific peaks) plus background reads (`BAM = 6.2 MB`, `IDX = 19.5 MB`):

| Stage / Tool | Input | Wall Time | Throughput / Output |
|---|---|---|---|
| `legacy/genetrack_v2.py` | `.idx` *(excludes BAM→IDX time)* | `4.647 s` | Baseline |
| Modern `genetrack` | `.idx` | `0.609 s` | **7.6× faster** (`50,000` peaks) |
| Modern `genetrack` (1 thread) | **Direct `.bam`** | **`0.268 s`** | **18.62M reads/s** (**17.3× faster** than legacy `.idx`) |
| Modern `genetrack` (4 threads) | **Direct `.bam`** | **`0.457 s`** | **10.95M reads/s** (`50,000` peaks) |
| Modern `cwpair` (`mode`) | `50,000` peaks | **`0.066 s`** | `25,000` pairs (`mode = 35 bp`) |
| Modern `repmatch` (`closest`) | `3 reps × 25,000` pairs | **`0.127 s`** | `25,000` matched groups |

Reproduce locally:
```bash
.venv/bin/python benchmarks/benchmark_runtime.py
```

---

## Testing & Toy Data Validation

Committed deterministic toy datasets under [`tests/data/`](tests/data/) validate every stage (single-end and paired-end `.bam`/`.bai` + ground-truth `.scidx`, 3-replicate BAMs, GeneTrack GFFs, and CWPair GFFs):

```bash
.venv/bin/pytest -v
```

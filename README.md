# EGC-genetrack

High-speed Python suite consolidating **GeneTrack**, **CWPair**, and **RepMatch** for high-resolution ChIP-exo, ChIP-seq, MNase-seq, and ATAC-seq genomics.

## Overview

`EGC-genetrack` modernizes **GeneTrack** ([Albert et al., *Bioinformatics* 2008, PMID: 18388141](https://pubmed.ncbi.nlm.nih.gov/18388141/)), **CWPair**, and **RepMatch** (originally distributed via [`ialbert/chipexo`](https://github.com/ialbert/chipexo)) into a fast, interoperable Python package with direct BAM support:

- **`genetrack`** — Strand-specific Gaussian-smoothing peak caller reading directly from `.bam`/`.cram`/`.sam`, `.scidx`/`.idx`, `.gff`, or `.bed`.
- **`cwpair`** — Pairs complementary Watson (`+`) and Crick (`-`) peaks into binding footprints (`mode`, `closest`, `largest`, or `optimal` matching).
- **`repmatch`** — Matches peaks or peak-pairs across 2+ replicates with cross-replicate normalization, accepting `cwpair` or direct `genetrack` GFFs.
- **`gff2repmatch`** — Python replacement for `convert_Genetrack-GFF_to_RepMatch-GFF.pl` with optional midpoint recentering and strand shifting.
- **`egc-genetrack`** — Unified CLI exposing `call`, `pair`, `repmatch`, `bam2idx`, `gff2repmatch`, and an end-to-end `pipeline` subcommand.

The original legacy reference scripts are preserved untouched under [`legacy/`](legacy/) for regression testing.

## Installation

Requires Python `>=3.10`:

```bash
# Using uv (recommended)
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Or with pip (optional .[bam] extra adds pysam)
pip install -e .
pip install -e ".[bam]"
```

Direct BAM reading works out of the box via a native BGZF decompressor and Numba binary BAM scanner, with optional multi-threaded `samtools` (for `-t > 1` or `.cram`/`.sam`) and optional `pysam` support.

## Quick Start

### Standalone Tools

```bash
# 1. Call strand-specific peaks directly from BAM (optional --bedgraph / --export-idx)
genetrack -s 5 -e 20 -F 1 -o rep1_peaks.gff --bedgraph sample_rep1.bam

# 2. Pair Watson (+) and Crick (-) peaks
cwpair -m mode -u 50 -d 100 -b 1 --output-dir cwpair_rep1 rep1_peaks.gff

# 3. Match paired peaks across replicates
repmatch -m closest -d 50 -r 2 --output-dir repmatch_out \
    cwpair_rep1/S_rep1_peaks.gff cwpair_rep2/S_rep2_peaks.gff cwpair_rep3/S_rep3_peaks.gff

# Match GeneTrack peaks directly without CWPair (e.g. MNase-seq / ATAC-seq)
repmatch -m closest -d 15 -r 2 --strand-aware --output-dir direct_repmatch \
    rep1_peaks.gff rep2_peaks.gff rep3_peaks.gff

# Convert GeneTrack GFF to RepMatch GFF
gff2repmatch rep1_peaks.gff 35 rep1_for_repmatch.gff --recenter
```

### Unified Pipeline (`egc-genetrack pipeline`)

```bash
# Legacy-compatible default end-to-end run directly from BAMs
egc-genetrack pipeline -o results/ -s 5 -e 20 -t 4 \
    sample_rep1.bam sample_rep2.bam sample_rep3.bam

# Recommended modern high-accuracy ChIP-exo run
egc-genetrack pipeline -o results_modern/ -s 5 -e 20 -F 1 \
    --stats --max-qvalue 0.01 --strand-symmetric-ties \
    --cwpair-method optimal --cwpair-weighted-mode --cwpair-unbiased-midpoint \
    --repmatch-normalization deseq --repmatch-order-independent \
    --repmatch-max-span 25 --repmatch-estimate-fdr --strict-gff3 \
    --no-plots sample_rep1.bam sample_rep2.bam
```

### Python Library API

```python
from genetrack import call_peaks_file, pair_peaks, match_replicates, ReplicatePeak

_, peaks = call_peaks_file("sample_rep1.bam", sigma=5.0, exclusion=20, min_reads=1.0)
cw = pair_peaks(peaks, method="mode", up_distance=50, down_distance=100, binsize=1)
replicates = {
    1: [ReplicatePeak(p.chrom, p.midpoint, p.value, p.cw_distance, 1) for p in cw.pairs],
    2: [...],
}
rm = match_replicates(replicates, method="closest", distance=50, num_required=2)
```

## Options Reference

### BAM `--read-mode` & Alignment Filters

| `--read-mode` | Extracted 1-based Coordinate | Typical Assay |
|---|---|---|
| `read1` *(default)* | 5′ end of Read 1 (paired-end) or all primary reads (single-end). | ChIP-exo, single-end ChIP-seq |
| `read2` | 5′ end of Read 2 (paired-end). | Paired-end ChIP-exo (sonication end) |
| `all` | 5′ end of every passing primary read (Read 1 and Read 2). | Paired-end ChIP-seq, ATAC-seq |
| `midpoint` | Unstranded fragment midpoint (`+` channel) from mate-mapped Read 1 + `TLEN`/`PNEXT`. | MNase-seq dyads, ATAC-seq |

**Alignment filters** (`genetrack`, `egc-genetrack {call,bam2idx,pipeline}`): `--min-mapq`, `--proper-pair`, `--min-insert`, `--max-insert`, `--keep-duplicates` (duplicates `0x400` are excluded by default), `--shift`, `-c/--chrom`, `-t/--threads`, and `--midpoint-stranded` (preserve Read 1 strand in midpoint mode).

### Opt-In Statistical & Algorithmic Options

All options below default **OFF** to preserve legacy-compatible outputs (pass via standalone flags or `--cwpair-*` / `--repmatch-*` on `egc-genetrack pipeline`):

| Stage | Flags | Effect |
|---|---|---|
| `genetrack` / `call` | `--stats`, `--control <file>`, `--max-qvalue <q>` | Local-background Poisson *p*-values (1/5/10 kb or control file), genome-wide BH *q*-values, and optional FDR filtering. |
| `genetrack` / `call` | `--normalize-kernel`, `--strand-symmetric-ties` | Unit-sum Gaussian kernel (for `sigma < 1`) and mirrored `-`-strand tie-breaking for exact reverse-complement symmetry. |
| `cwpair` / `pair` | `-m optimal`, `--weighted-mode`, `--unbiased-midpoint` | Exact bipartite matching (`linear_sum_assignment`), depth-weighted mode estimation, and unbiased half-to-even midpoints. |
| `repmatch` | `--normalization {legacy,deseq,shared}` | DESeq2 median-of-ratios (`deseq`) or shared-site scaling (`shared`) to prevent depth-skew normalization bias. |
| `repmatch` | `--order-independent`, `--max-span <bp>`, `--missing-as-zero` | File-order-invariant global seeding, bounded group span against chaining, and zero-imputation for absent replicates. |
| `repmatch` | `--estimate-fdr`, `--fdr-shift <bp>` | Empirical spatial-coincidence FDR estimated via a shifted-coordinate null matching pass (default shift `500 bp`). |
| `cwpair`, `repmatch`, `gff2repmatch` | `--strict-gff3` | Emit `##gff-version 3` header and standards-compliant 1-bp closed intervals (`start == end`). |

## Performance, Large Cohorts & Testing

- **Throughput**: On a synthetic 5M-read BAM, `genetrack` finishes in **0.27 s** (**~18.6M reads/s**).
- **Real-data validation (*S. cerevisiae* Reb1 ChIP-exo, YEP `12141` + `12467`, 11.4M PE reads)**: Runs end-to-end in **2.5 s** (**326 MB** peak RSS) with **98.5%–100%** Motif 1 recall at **1 bp** median offset; `--weighted-mode` rescues depth-skewed `12467` mode (`79 -> 28 bp`), `--stats --max-qvalue 0.01` lifts precision **41×–147×** with `<1%` empirical spatial FDR, and `--normalization deseq` cuts 3-rep depth-skew error from `86.4%` to `1.3%`.
- **Mammalian cohorts (`1M–15M` peaks/sample × `6–10` replicates)**: Peak RAM stays around **~0.4–1.2 GB** via automatic `--low-memory` (`>=1M` total peaks) and two-pass genome-wide chromosome disk spooling (`>=10M` total peaks, `~1–5 GB` temp disk).

**Operational tips for large cohorts:**
1. Run `--estimate-resources` first on `genetrack`, `cwpair`, `repmatch`, or `egc-genetrack pipeline` to verify RAM and temp disk requirements.
2. Point `--temp-dir` / `--repmatch-temp-dir` (or `$TMPDIR`) to fast local scratch so `repmatch` always runs genome-wide (never split chromosomes for normalization).
3. For phased mammalian nucleosome arrays, use tight replicate windows (`-d 20` to `-d 25`, `--max-span 25`) and `--no-plots`.

**Tests & benchmarks:**

```bash
.venv/bin/pytest -v
.venv/bin/python benchmarks/benchmark_runtime.py
.venv/bin/python benchmarks/validate_reb1.py   # requires data/yep_reb1/
```

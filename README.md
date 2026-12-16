# EGC-genetrack

High-speed Python suite consolidating **GeneTrack**, **CWPair**, and **RepMatch** for high-resolution ChIP-exo, ChIP-seq, MNase-seq, and ATAC-seq genomics.

## Overview

`EGC-genetrack` modernizes **GeneTrack** ([Albert et al., *Bioinformatics* 2008](https://pubmed.ncbi.nlm.nih.gov/18388141/)), **CWPair**, and **RepMatch** into a fast, interoperable package with direct BAM support and modern statistical defaults out of the box:

- **`genetrack`** — Strand-specific Gaussian-smoothing peak caller reading directly from `.bam`/`.cram`/`.sam`, `.scidx`/`.idx`, `.gff`, or `.bed`.
- **`cwpair`** — Pairs complementary Watson (`+`) and Crick (`-`) exonuclease borders into binding footprints using exact bipartite matching, depth-weighted mode estimation, unbiased midpoints, and post-pairing FDR or read-sum filtering.
- **`repmatch`** — Matches paired footprints (`cwpair`) or single-strand/midpoint peaks (`genetrack`) across 2+ replicates with order-independent seeding, DESeq2 normalization, and empirical spatial FDR estimation.
- **`egc-genetrack`** — Unified CLI exposing `call`, `pair`, `repmatch`, `bam2idx`, and an end-to-end `pipeline` subcommand.

## Installation

Requires Python `>=3.10`:

```bash
# Using uv (recommended)
uv venv --python 3.12 egc-genetrack-env && source egc-genetrack-env/bin/activate
uv pip install -e ".[dev]"

# Or with pip (optional .[bam] extra adds pysam)
pip install -e .
pip install -e ".[bam]"
```

Direct BAM reading works out of the box via a native BGZF decompressor and Numba binary BAM scanner, with optional multi-threaded `samtools` (`-t > 1`, `.cram`/`.sam`) and optional `pysam`.

## Workflows & Where to Threshold

### 1. ChIP-exo (`genetrack` → `cwpair` → `repmatch`)

In ChIP-exo, real binding sites frequently exhibit **cross-strand imbalance** (for example, a strong 45-read Watson border paired with a weaker 3-read Crick border). Filtering aggressively on individual strands *before* `cwpair` discards the weaker strand and breaks the pair. Instead, keep `genetrack` permissive (`-F 1`, default) and apply your significance or read-depth filter **after `cwpair`** (`--max-qvalue 0.01` or `-P <reads>`) on the combined Watson + Crick signal:

```bash
# Standalone ChIP-exo workflow (permissive Stage 1 -> post-pairing FDR filter in Stage 2 -> RepMatch)
genetrack -s 5 -e 20 -F 1 -o rep1_peaks.gff sample_rep1.bam
genetrack -s 5 -e 20 -F 1 -o rep2_peaks.gff sample_rep2.bam

cwpair -u 50 -d 100 --max-qvalue 0.01 --output-dir cwpair_rep1 rep1_peaks.gff
cwpair -u 50 -d 100 --max-qvalue 0.01 --output-dir cwpair_rep2 rep2_peaks.gff

repmatch -d 50 -r 2 --estimate-fdr --output-dir repmatch_out \
    cwpair_rep1/S_rep1_peaks.gff cwpair_rep2/S_rep2_peaks.gff
```

Or run the entire workflow in a single command directly from BAM files:

```bash
egc-genetrack pipeline -o results/ -s 5 -e 20 -F 1 \
    --cwpair-max-qvalue 0.01 --repmatch-distance 50 --repmatch-estimate-fdr \
    sample_rep1.bam sample_rep2.bam
```

Use `-P 15` (`--pair-filter` / `--cwpair-pair-filter`) instead of `--max-qvalue` if you prefer a simple combined `W + C` read-count cutoff rather than a local-background Poisson FDR threshold.

### 2. Unpaired Assays: MNase-seq, ATAC-seq & ChIP-seq (`genetrack` → `repmatch`)

Assays without Watson/Crick exonuclease borders skip `cwpair` and feed `genetrack` peaks directly into `repmatch`. Because there is no pairing stage, apply your read or FDR threshold **directly in `genetrack`**:

```bash
# Paired-end MNase-seq nucleosome dyads (unstranded fragment midpoints, skip CWPair)
genetrack --read-mode midpoint -s 20 -e 140 --max-qvalue 0.01 -o rep1_dyads.gff mnase_rep1.bam
genetrack --read-mode midpoint -s 20 -e 140 --max-qvalue 0.01 -o rep2_dyads.gff mnase_rep2.bam

repmatch -d 25 --max-span 25 -r 2 --estimate-fdr --output-dir dyads_matched \
    rep1_dyads.gff rep2_dyads.gff

# Equivalent single-command pipeline (add --strand-aware for strand-specific ChIP-seq/ATAC-seq)
egc-genetrack pipeline -o dyads_out/ --read-mode midpoint -s 20 -e 140 \
    --max-qvalue 0.01 --skip-cwpair --repmatch-distance 25 --repmatch-max-span 25 \
    mnase_rep1.bam mnase_rep2.bam
```

### Python Library API

```python
from genetrack import call_peaks_file, pair_peaks, match_replicates, ReplicatePeak

_, peaks = call_peaks_file("sample_rep1.bam", sigma=5.0, exclusion=20, min_reads=1.0)
cw = pair_peaks(peaks, up_distance=50, down_distance=100, max_qvalue=0.01)
replicates = {
    1: [ReplicatePeak(p.chrom, p.midpoint, p.value, p.cw_distance, 1) for p in cw.pairs],
    2: [...],
}
rm = match_replicates(replicates, distance=50, num_required=2, estimate_fdr=True)
```

## Stage-by-Stage Parameter Guide

### 1. GeneTrack (`genetrack` / `egc-genetrack call`)

- **`-s / --sigma`** *(default `5`)* — Gaussian smoothing bandwidth (bp). Smaller values (`3–5`) resolve sharp TF footprints; larger values (`15–20`) smooth nucleosome dyads.
- **`-e / --exclusion`** *(default `20`)* — Minimum spacing (bp) enforced around each called summit so adjacent shoulders do not produce duplicate peaks.
- **`-u / --up-width`, `-d / --down-width`** *(default `exclusion // 2`)* — Window around each summit used to sum raw tags into the peak score (exact summit coordinates are preserved in GFF `index=`).
- **`-F / --filter`** *(default `1`)* — Minimum tag sum (`score > F`) kept per single-strand peak. Keep permissive (`-F 1`) before `cwpair`; raise when skipping `cwpair`.
- **`--max-qvalue <q>` / `--control <file>`** — Computes local-background Poisson *p*-values (1/5/10 kb flanking windows or a depth-scaled control track) and genome-wide Benjamini–Hochberg *q*-values, filtering to `q <= <q>`.
- **`--read-mode`** *(default `read1`)* — BAM coordinate extraction: `read1` (5′ end of Read 1 / all SE reads; ChIP-exo), `read2` (5′ end of Read 2), `all` (5′ end of both mates; ChIP-seq/ATAC-seq), or `midpoint` (unstranded fragment centers; MNase-seq dyads; add `--midpoint-stranded` to retain strand). Alignment filters: `--min-mapq`, `--proper-pair`, `--min-insert`, `--max-insert`, `--keep-duplicates` (duplicates excluded by default), `--shift`, `-c/--chrom`, `-t/--threads`.

### 2. CWPair (`cwpair` / `egc-genetrack pair`)

- **`-u / --up-distance`, `-d / --down-distance`** *(defaults `50`, `100`)* — Footprint search window relative to each Watson (`+`) summit for candidate Crick (`-`) partners (`-u <= C - W <= +d`).
- **`-m / --method`** *(default `optimal`)* — Watson–Crick pairing strategy: `optimal` (exact bipartite matching minimizing distance to the depth-weighted modal footprint), `mode`, `closest`, `largest`, or `all`.
- **Post-pairing filters (recommended):** **`--max-qvalue <q>`** (or `--stats`) evaluates each formed pair's combined `W + C` tag sum against its summed local background (`bg=` carried automatically from `genetrack`) with genome-wide BH FDR control; **`-P / --pair-filter <val>`** filters on combined `W + C` reads (`> val` if `>= 1`, or fraction of the 95th-percentile pair if `< 1`).
- **Pre-pairing filters (optional):** **`-F / --strand-filter`** and **`-f / --rel-threshold`** filter individual strand peaks before pairing (off by default).

### 3. RepMatch (`repmatch` / `egc-genetrack repmatch`)

- **`-d / --distance`** *(default `50`)* — Maximum distance (bp) between replicate peaks allowed to merge into a matched binding event.
- **`-r / --replicates`** *(default `2`)* — Minimum number of replicates required to report a matched group.
- **`--max-span <bp>`** — Caps total genomic span (`max_mid - min_mid`) across a multi-replicate group to prevent single-linkage chaining (e.g. `25` for phased nucleosome arrays).
- **`--normalization`** *(default `deseq`)* — Cross-replicate depth scaling: `deseq` (DESeq2 median-of-ratios, robust to unequal sequencing depth), `shared` (median over complete-replicate sites), or `legacy`.
- **`--estimate-fdr`** *(with `--fdr-shift`, default `500` bp)* — Estimates empirical spatial-coincidence FDR via a shifted-coordinate null pass.
- **`--strand-aware`** — Matches only same-strand peaks when feeding unpaired `genetrack` GFF files directly into `repmatch`.

### 4. Legacy Mode & Output Formats

- **`--legacy`** — Available on `genetrack`, `cwpair`, `repmatch`, and `egc-genetrack pipeline` to reproduce 2011 `ialbert/chipexo` heuristics (legacy exclusion ranking, greedy unweighted `mode` pairing with floored midpoints, and CLI-order-dependent seeding with legacy median normalization).
- **`--strict-gff3`** — Emits `##gff-version 3` headers and standards-compliant 1-bp closed intervals (`start == end`) in `cwpair` and `repmatch` outputs.
- **`--low-memory`, `--temp-dir`, `--estimate-resources`** — Inspect projected RAM/disk needs upfront with `--estimate-resources` (exits 0 without running). `cwpair` uses compact columnar streaming by default; `repmatch` auto-enables `--low-memory` at `>= 1M` peaks and two-pass chromosome disk spooling at `>= 10M` peaks (point `--temp-dir` / `$TMPDIR` to fast local scratch; always run `repmatch` genome-wide).

## Validation, Performance & Large Cohorts

- **Throughput**: On a 5M-read synthetic BAM, `genetrack` finishes in **0.27 s** (**~18.6M reads/s**).
- **Real ChIP-exo validation (*S. cerevisiae* Reb1, YEP `12141` + `12467`, 11.4M PE reads)**:
  - Runs end-to-end directly from BAMs in **~2.7 s** (**~330 MB** peak RSS) with **98.5%–100%** Motif 1 recall at **1 bp** median offset.
  - **Post-`cwpair` vs. pre-`cwpair` thresholding (`--max-qvalue 0.01`, modern defaults)**: Moving FDR thresholding after `cwpair` raises Motif 1 recall from **90.5% → 96.6%** (`+33` motifs) on `12141` and **95.1% → 97.8%** (`+15` motifs) on `12467` (and **90.1% → 97.8%** / **86.3% → 96.5%** after 2-replicate RepMatch, rescuing up to **+56** strand-imbalanced Reb1 motifs) at **2.1%** empirical spatial FDR (vs. **99.2%** unfiltered).
  - **Normalization & symmetry**: Modern defaults deliver **100.0%** reverse-complement invariance on chr1, rescue depth-skewed `12467` modal spacing (`79 → 28 bp`), and cut 3-replicate depth-skew normalization error from **86.4%** (`--legacy`) to **0.5%** (`deseq`).
- **Mammalian cohorts (`1M–15M` peaks/sample × `6–10` replicates)**: Peak RAM stays around **~0.4–1.2 GB** via streaming peak calling, compact CWPair, and automatic two-pass chromosome disk spooling (`~1–5 GB` temp disk). Pass `--no-plots` on large cohorts to skip matplotlib overhead.

```bash
# Run test suite and benchmarks
egc-genetrack-env/bin/pytest -v
egc-genetrack-env/bin/python benchmarks/benchmark_runtime.py
egc-genetrack-env/bin/python benchmarks/validate_reb1.py   # requires data/yep_reb1/
```

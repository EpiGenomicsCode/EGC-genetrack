![EGC-genetrack (EpiGenomicsCode): Identify strand-specific peaks with GeneTrack, pair forward and reverse peaks with CWPair, and match peak-pair midpoints across replicates with RepMatch](assets/egc-genetrack-banner.jpg)

[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

High-speed Python suite consolidating **GeneTrack**, **CWPair**, and **RepMatch** with direct BAM support and modern statistical defaults for ChIP-exo, ChIP-seq, MNase-seq, and ATAC-seq genomics.

## Overview

- **`genetrack`** — Strand-specific Gaussian-smoothing peak caller reading directly from `.bam`/`.cram`/`.sam`, `.scidx`/`.idx`, `.gff`, or `.bed`.
- **`cwpair`** — Pairs complementary Watson (`+`) and Crick (`-`) exonuclease borders into binding footprints using exact bipartite matching, depth-weighted mode estimation, unbiased midpoints, and post-pairing FDR or read-sum filtering.
- **`repmatch`** — Matches paired footprints (`cwpair`) or single-strand/midpoint peaks (`genetrack`) across 2+ replicates with order-independent seeding, DESeq2 normalization, and empirical spatial FDR estimation.
- **`egc-genetrack`** — Unified CLI exposing `call`, `pair`, `repmatch`, `bam2idx`, and an end-to-end `pipeline` subcommand.

## Installation

Requires Python `>=3.10`. Direct BAM reading works out of the box via a native BGZF decompressor and Numba binary BAM scanner (optional multi-threaded `samtools` for `-t > 1` or `.cram`/`.sam`, and optional `pysam`).

1. **Clone:** `git clone https://github.com/EpiGenomicsCode/EGC-genetrack.git && cd EGC-genetrack`
2. **Create & activate environment (`uv` recommended):**
   ```bash
   uv venv --python 3.12 egc-genetrack-env && source egc-genetrack-env/bin/activate
   ```
3. **Install & verify:**
   ```bash
   uv pip install -e ".[dev]" && egc-genetrack --help
   ```
   *(Or with `pip`: `pip install -e .` — add `.[bam]` for optional `pysam`.)*

## Workflows & Outputs

### Workflow 1: ChIP-exo (`genetrack` → `cwpair` → `repmatch`)

Real ChIP-exo binding sites frequently exhibit **cross-strand imbalance** (e.g., a 45-read Watson border paired with a 3-read Crick border). Aggressive per-strand filtering *before* `cwpair` drops the weaker border and breaks the pair. Keep `genetrack` permissive (`-F 1`, default) and filter **after `cwpair`** on the combined Watson + Crick signal with `--max-qvalue 0.01` (or `-P 15` for a simple `W + C` read cutoff).

```bash
# Step 1: Call strand peaks (keep permissive -F 1 before pairing)
genetrack -s 5 -e 20 -F 1 -o rep1_peaks.gff sample_rep1.bam
genetrack -s 5 -e 20 -F 1 -o rep2_peaks.gff sample_rep2.bam

# Step 2: Pair borders & filter pairs (post-pairing BH FDR; or use -P 15)
cwpair -u 50 -d 100 --max-qvalue 0.01 --output-dir cwpair_rep1 rep1_peaks.gff
cwpair -u 50 -d 100 --max-qvalue 0.01 --output-dir cwpair_rep2 rep2_peaks.gff

# Step 3: Match across replicates
repmatch -d 50 -r 2 --estimate-fdr --output-dir repmatch_out \
    cwpair_rep1/S_rep1_peaks.gff cwpair_rep2/S_rep2_peaks.gff
```

**Single-command pipeline equivalent:**
```bash
egc-genetrack pipeline -o results/ -s 5 -e 20 -F 1 \
    --cwpair-max-qvalue 0.01 --repmatch-distance 50 --repmatch-estimate-fdr \
    sample_rep1.bam sample_rep2.bam
```

**Key outputs:**
- `*_peaks.gff` (`genetrack`) — Strand-specific called peaks with exact summit `index=`, tag sum, and local background (`bg=`).
- `S_*.gff`, `D_*.txt`, `O_*.txt` (`cwpair`) — Paired midpoint summary GFF (`S_`), detailed Watson/Crick coordinates, spacing, and *p*/*q*-values (`D_`), and unpaired orphan peaks (`O_`).
- `summary.gff`, `detail.txt`, `orphan.txt`, `key.txt` (`repmatch`) — Replicate-matched consensus midpoints (`summary.gff`), per-replicate breakdown (`detail.txt`), unmatched peaks (`orphan.txt`), and replicate ID key (`key.txt`).

### Workflow 2: Unpaired Assays — MNase-seq, ATAC-seq & ChIP-seq (`genetrack` → `repmatch`)

Assays without Watson/Crick exonuclease borders skip `cwpair` and threshold **directly in `genetrack`**:

```bash
# Step 1: Call & threshold peaks (e.g., MNase-seq paired-end dyad midpoints)
genetrack --read-mode midpoint -s 20 -e 140 --max-qvalue 0.01 -o rep1_dyads.gff mnase_rep1.bam
genetrack --read-mode midpoint -s 20 -e 140 --max-qvalue 0.01 -o rep2_dyads.gff mnase_rep2.bam

# Step 2: Match replicates (add --strand-aware for strand-specific ChIP-seq/ATAC-seq)
repmatch -d 25 --max-span 25 -r 2 --estimate-fdr --output-dir dyads_matched \
    rep1_dyads.gff rep2_dyads.gff
```

**Single-command pipeline equivalent (`--skip-cwpair`):**
```bash
egc-genetrack pipeline -o dyads_out/ --read-mode midpoint -s 20 -e 140 \
    --max-qvalue 0.01 --skip-cwpair --repmatch-distance 25 --repmatch-max-span 25 \
    mnase_rep1.bam mnase_rep2.bam
```

### Python Library API

```python
from genetrack import call_peaks_file, pair_peaks, match_replicates, ReplicatePeak

_, peaks = call_peaks_file("sample_rep1.bam", sigma=5.0, exclusion=20, min_reads=1.0)
cw = pair_peaks(peaks, up_distance=50, down_distance=100, max_qvalue=0.01)
replicates = {1: [ReplicatePeak(p.chrom, p.midpoint, p.value, p.cw_distance, 1) for p in cw.pairs], 2: [...]}
rm = match_replicates(replicates, distance=50, num_required=2, estimate_fdr=True)
```

## Stage-by-Stage Parameter Guide

### 1. GeneTrack (`genetrack` / `egc-genetrack call`)

- **`-s / --sigma`** *(default `5`)* — Gaussian smoothing bandwidth (bp): `3–5` for sharp TF footprints, `15–20` for nucleosome dyads.
- **`-e / --exclusion`** *(default `20`)* — Minimum spacing (bp) around each summit so shoulders do not form duplicate peaks.
- **`-u / --up-width`, `-d / --down-width`** *(default `exclusion // 2`)* — Window around each summit summed into the peak score (exact summit stays in `index=`).
- **`-F / --filter`** *(default `1`)* — Minimum tag sum (`score > F`). Keep `-F 1` before `cwpair`; raise when skipping `cwpair`.
- **`--max-qvalue <q>` / `--control <file>`** — Local-background Poisson *p*-values (1/5/10 kb flanking windows or depth-scaled control) and genome-wide Benjamini–Hochberg *q*-values (`q <= <q>`).
- **`--read-mode`** *(default `read1`)* — BAM coordinate extraction: `read1` (5′ Read 1 / all SE reads; ChIP-exo), `read2` (5′ Read 2), `midpoint` (unstranded fragment centers; MNase-seq; add `--midpoint-stranded` to keep strand), or `all` (5′ ends of both mates). `read1` and `midpoint` count unique molecules (after default `0x400` duplicate removal), whereas `all` emits 2 read ends per paired-end fragment (intended for unpaired 5′ cut assays like ATAC-seq, not paired `cwpair --max-qvalue`). Alignment filters: `--min-mapq`, `--proper-pair`, `--min-insert`, `--max-insert`, `--keep-duplicates`, `--shift`, `-c/--chrom`, `-t/--threads`.

### 2. CWPair (`cwpair` / `egc-genetrack pair`)

- **`-u / --up-distance`, `-d / --down-distance`** *(defaults `50`, `100`)* — Candidate Crick (`-`) search window relative to each Watson (`+`) summit (`-u <= C - W <= +d`).
- **`-m / --method`** *(default `optimal`)* — Pairing strategy: `optimal` (exact bipartite matching minimizing distance to the depth-weighted modal footprint), `mode`, `closest`, `largest`, or `all`.
- **Post-pairing filters (recommended):** **`--max-qvalue <q>`** (or `--stats`) tests each pair's combined `W + C` tag sum against its summed local background (`bg=`) with genome-wide BH FDR control; **`-P / --pair-filter <val>`** filters on combined `W + C` reads (`> val` if `>= 1`, or fraction of the 95th-percentile pair if `< 1`).
- **Pre-pairing filters (optional):** **`-F / --strand-filter`** and **`-f / --rel-threshold`** filter single-strand peaks before pairing (off by default).

### 3. RepMatch (`repmatch` / `egc-genetrack repmatch`)

- **`-d / --distance`** *(default `50`)* & **`-r / --replicates`** *(default `2`)* — Max inter-replicate distance (bp) and minimum replicate count to report a matched group.
- **`--max-span <bp>`** — Caps total genomic span (`max_mid - min_mid`) across a group to prevent single-linkage chaining (e.g., `25` for phased nucleosomes).
- **`--normalization`** *(default `deseq`)* — Cross-replicate depth scaling: `deseq` (DESeq2 median-of-ratios), `shared` (complete-replicate median), or `legacy`.
- **`--estimate-fdr`** *(with `--fdr-shift`, default `500` bp)* — Empirical spatial-coincidence FDR via shifted-coordinate null matching.
- **`--strand-aware`** — Match only same-strand peaks when feeding unpaired `genetrack` GFF files directly into `repmatch`.

### 4. Legacy Mode & Large-Cohort Scaling

- **`--legacy`** — Reproduces 2011 `ialbert/chipexo` heuristics across `genetrack`, `cwpair`, `repmatch`, and `egc-genetrack pipeline`.
- **`--strict-gff3`** — Emits `##gff-version 3` headers and 1-bp closed intervals (`start == end`) in `cwpair` and `repmatch`.
- **`--low-memory`, `--temp-dir`, `--estimate-resources`** — Preview projected RAM/disk needs upfront with `--estimate-resources` (exits 0). `cwpair` streams compactly by default; `repmatch` auto-enables `--low-memory` at `>= 1M` peaks and two-pass chromosome disk spooling at `>= 10M` peaks (point `--temp-dir` / `$TMPDIR` to fast local scratch; always run `repmatch` genome-wide; add `--no-plots` on large cohorts).

## Validation, Performance & Testing

- **Throughput**: `genetrack` processes a 5M-read synthetic BAM in **0.27 s** (**~18.6M reads/s**); mammalian cohorts (`1M–15M` peaks/sample × `6–10` replicates) stay at **~0.4–1.2 GB** peak RSS (`~1–5 GB` temp disk).
- **Real ChIP-exo validation (*S. cerevisiae* Reb1, YEP `12141` + `12467`, 11.4M PE reads)**: Runs end-to-end from BAMs in **~2.7 s** (**~330 MB** peak RSS) with **98.5%–100%** Motif 1 recall at **1 bp** median offset. Post-`cwpair` `--max-qvalue 0.01` raises Motif 1 recall over pre-`cwpair` filtering from **90.5% → 96.6%** (`+33` motifs, `12141`) and **95.1% → 97.8%** (`+15` motifs, `12467`)—rescuing up to **+56** strand-imbalanced motifs after 2-replicate RepMatch at **2.1%** empirical spatial FDR (vs. **99.2%** unfiltered)—with **100.0%** reverse-complement invariance on chr1 and **0.5%** (`deseq`) vs. **86.4%** (`--legacy`) 3-replicate depth-skew error.

```bash
egc-genetrack-env/bin/pytest -v
egc-genetrack-env/bin/python benchmarks/benchmark_runtime.py
egc-genetrack-env/bin/python benchmarks/validate_reb1.py   # requires data/yep_reb1/
```

## Citation

If you use `EGC-genetrack` in your research, please cite the original GeneTrack and ChIP-exo peak-pairing papers along with this repository (also available via GitHub's **"Cite this repository"** button from [`CITATION.cff`](CITATION.cff)):

1. Albert, I., Wachi, S., Jiang, C., & Pugh, B. F. (2008). *GeneTrack—a genomic data processing and visualization framework.* **Bioinformatics**, 24(10), 1305–1306. https://doi.org/10.1093/bioinformatics/btn119 (PMID: [18388141](https://pubmed.ncbi.nlm.nih.gov/18388141/))
2. Rhee, H. S., & Pugh, B. F. (2011). *Comprehensive genome-wide protein-DNA interactions detected at single-nucleotide resolution.* **Cell**, 147(6), 1408–1419. https://doi.org/10.1016/j.cell.2011.11.013 (PMID: [22153082](https://pubmed.ncbi.nlm.nih.gov/22153082/))
3. EpiGenomicsCode. *EGC-genetrack* (v3.0.0). https://github.com/EpiGenomicsCode/EGC-genetrack

```bibtex
@article{Albert2008GeneTrack,
  author  = {Albert, Istvan and Wachi, Shinichiro and Jiang, Cizhong and Pugh, B. Franklin},
  title   = {GeneTrack---a genomic data processing and visualization framework},
  journal = {Bioinformatics},
  year    = {2008},
  volume  = {24},
  number  = {10},
  pages   = {1305--1306},
  doi     = {10.1093/bioinformatics/btn119}
}

@article{Rhee2011ChIPexo,
  author  = {Rhee, Ho Sung and Pugh, B. Franklin},
  title   = {Comprehensive genome-wide protein-DNA interactions detected at single-nucleotide resolution},
  journal = {Cell},
  year    = {2011},
  volume  = {147},
  number  = {6},
  pages   = {1408--1419},
  doi     = {10.1016/j.cell.2011.11.013}
}

@software{EGCGenetrack,
  author  = {Lai, William and {EpiGenomicsCode Contributors}},
  title   = {EGC-genetrack: Modernized GeneTrack, CWPair, and RepMatch suite for high-resolution genomics},
  version = {3.0.0},
  year    = {2026},
  url     = {https://github.com/EpiGenomicsCode/EGC-genetrack}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).

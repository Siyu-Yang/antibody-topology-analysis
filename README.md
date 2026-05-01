# Antibody Graphlet Frequency Vector (GFV) Analysis

This repository contains the full pipeline for computing and analyzing **Graphlet Frequency Vectors (GFVs)** of antibody Protein Structure Networks (PSNs), with a focus on paratope topology — particularly CDR-H3.

---

## Overview

Antibody CDRs (Complementarity-Determining Regions) form the structural basis of antigen recognition. This pipeline:

1. Downloads antibody structures from the RCSB PDB.
2. Extracts atom coordinates for CDRs and framework regions using IMGT numbering.
3. Constructs Protein Structure Networks (PSNs) and counts graphlets using **ORCA**.
4. Computes Graphlet Frequency Vectors (GFVs) and performs statistical + visual analysis.

The analysis investigates:
- **Task 1**: Global topological differences between CDR paratope and Framework (FR) regions.
- **Task 2**: CDR-H3 specificity relative to the local CDR background.
- **Task 3**: Context (induced-fit) effects on CDR-H3 topology.

---

## Repository Structure

```
antibody-gfv-analysis/
│
├── dataset/
│   ├── cifList.txt               # Comma-separated PDB IDs for batch download
│   └── small_summary.tsv         # Metadata: PDB ID, heavy chain, light chain (user-provided)
│
├── output_results_new/
│   ├── nets/                     # Raw PSN edge list files (.txt)
│   └── gdvm/                     # ORCA graphlet output files (.txt)
│
├── batch_download.sh             # Downloads CIF files from RCSB
├── extract_cif_names.py          # Extracts PDB IDs from metadata TSV → cifList.txt
├── clean_pip.py                  # Main pipeline: PSN construction + ORCA execution (PySpark)
├── analysis.py                   # Statistical analysis and visualization
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Dependencies

### Python

Install all Python dependencies via:

```bash
pip install -r requirements.txt
```

Key packages:
- `gemmi` — CIF structure parsing
- `anarci` — IMGT antibody numbering
- `networkx` — Graph construction
- `pyspark` — Distributed processing
- `scikit-learn` — PCA & clustering
- `scipy` — Statistical tests
- `matplotlib`, `seaborn` — Visualization

### External Tool: ORCA

ORCA is used for graphlet counting. It is **not included** in this repository due to licensing. Please obtain and compile it from:

> Tomaž Hočevar and Janez Demšar. *"A combinatorial approach to graphlet counting."* Bioinformatics, 2014.
> https://www.biolab.si/supp/orca/

Place the compiled binary at `./orca` in the repository root.

---

## Pipeline: Step-by-Step

### Step 1 — Prepare Metadata

You need a `small_summary.tsv` with at minimum these columns:

| pdb   | Hchain | Lchain |
|-------|--------|--------|
| 7k78  | H      | L      |
| ...   | ...    | ...    |

Place this file at `dataset/small_summary.tsv`.

### Step 2 — Generate CIF Download List

If you need to regenerate `cifList.txt` from your TSV metadata:

```bash
python extract_cif_names.py
```

This writes unique PDB IDs as a comma-separated list to `dataset/cifList.txt`.

### Step 3 — Download CIF Structures

```bash
chmod +x batch_download.sh

# Download CIF files into dataset/cif/
mkdir -p dataset/cif
./batch_download.sh -f dataset/cifList.txt -o dataset/cif -c

# Decompress
gunzip dataset/cif/*.cif.gz
```

### Step 4 — Run the Main Pipeline

The pipeline uses PySpark for parallelized processing across all PDB structures. It:
- Extracts residue atoms for CDR/FR regions using IMGT numbering (via ANARCI)
- Builds PSNs with a 6.0 Å cutoff
- Runs ORCA to compute 15-orbit graphlet counts per node
- Saves per-label GFV master CSVs

```bash
python clean_pip.py
```

This generates the following CSV files in the working directory:

| File | Description |
|------|-------------|
| `master_gfv_cdr_global.csv` | CDR paratope GFVs (naa=5) |
| `master_gfv_fr_global.csv` | Framework GFVs (naa=5) |
| `master_gfv_cdrh3_with_context.csv` | CDR-H3 GFVs extracted from integrated CDR network |
| `master_gfv_cdr_local_background.csv` | Full CDR network GFVs (local background) |
| `master_gfv_cdrh3_no_context.csv` | Isolated CDR-H3 GFVs (no context) |

### Step 5 — Statistical Analysis & Visualization

```bash
python analysis.py
```

Outputs:

| File | Description |
|------|-------------|
| `task1_radar.jpg` | Radar plot: CDR vs FR relative topological density |
| `task2_violin_O8.jpg` | Violin plot: Orbit 8 distribution (H3 vs Background) |
| `task2_violin_O14.jpg` | Violin plot: Orbit 14 distribution |
| `task2_h3_top15_combined.png` | Combined 3×5 violin plot for all 15 orbits |
| `task3_diff_bar.jpg` | Bar chart: Context-induced topology shift |

---

## Methods

### Protein Structure Network (PSN) Construction

- **Distance cutoff**: 6.0 Å (heavy atoms only: C, N, O, S)
- **Minimum sequence separation** (`naa`):
  - 5 for global CDR vs FR comparison (Task 1)
  - 2 for local CDR-H3 analysis (Tasks 2 & 3)
- Edges are only added between residues with sequence separation ≥ `naa` (within the same chain), or across chains with no restriction.

### IMGT Numbering

ANARCI is used to assign IMGT positions to all residues. CDR definitions follow the IMGT convention:

| Loop | IMGT positions |
|------|----------------|
| CDR1 | 27–38 |
| CDR2 | 56–65 |
| CDR3 | 105–117 |

### Graphlet Frequency Vectors (GFVs)

ORCA counts node-level graphlet orbits (15 orbits from graphlets up to size 4). Per-structure GFVs are the sum of orbit counts across all nodes in the region of interest.

### Statistical Analysis

- **Mann-Whitney U test** (two-sided) for orbit-level group comparisons
- **Cohen's d** effect size
- **Relative GFV**: orbit counts normalized by total counts per structure
- **Log-scaled GFV for plots**: `log10(rel_gfv + 1e-5) + 5` to map values to a positive range for radar charts

---

## Citation

If you use this pipeline, please cite:

- ORCA: Hočevar & Demšar, *Bioinformatics* 2014
- ANARCI: Dunbar et al., *Bioinformatics* 2016
- IMGT: Lefranc et al., *Nucleic Acids Research* 2009

---

## License

MIT License. See `LICENSE` for details.

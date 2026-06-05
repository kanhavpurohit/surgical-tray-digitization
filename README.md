# Surgical Tray Digitization

Automating the digitization of surgical instrument trays using 3D CAD analysis and deep learning.

Part of a research project at **IIT Guwahati** under Profs. Sajan Kapil & Debanga Raj Neog.

## Overview

Surgical trays contain dozens of instruments held in custom brackets. This pipeline:
1. Parses a full tray STEP file and separates every solid into individual parts
2. Classifies each part as **instrument** or **bracket** using geometric slicing
3. Maps each instrument to its corresponding bracket(s) using spatial contact analysis
4. Exports part metadata (dimensions, category, material) to Excel for downstream use

Eventually feeds into a nesting/optimization step that auto-generates tray layouts.

## Pipeline

```
Tray .stp file
      │
      ▼
 Load & Rotate (pythonocc)
      │
      ▼
 Measure: volume + bounding box per solid
      │
      ▼
 Filter noise (latches, logos, tray body)
      │
      ├──► Brackets  (solids crossing the tray floor slice plane)
      │
      └──► Instruments (remaining selected solids)
            │
            ▼
     Instrument → Bracket pairing
     (exact B-rep contact distance + XY footprint overlap)
            │
            ▼
     Excel export (category, dimensions, material)
```

## Scripts

| File | What it does |
|------|-------------|
| `run_tray_pipeline.py` | Full headless pipeline: load → separate → pair → save STEP files |
| `run_pairing_only.py` | Re-run pairing on already-extracted bracket/instrument STEP files |
| `build_parts_excel.py` | Build the Excel deliverable from a tray file |
| `make_verify_files.py` | Generate per-instrument STEP (instrument + predicted brackets) for CAD verification |
| `pairing/pair_instruments_brackets.py` | Core pairing logic (spatial contact + overlap scoring) |

## Results (Tray #11 — Reverse Express Tray)

- **75 brackets** + **71 instruments** extracted
- **129 instrument → bracket pairs** identified
- **68/71 instruments** matched (120/129 pairs within 1mm contact distance)

## Setup

```bash
# requires conda (miniforge recommended)
conda create -n stryker_env -c conda-forge python=3.10 pythonocc-core=7.9.0 pandas numpy
conda activate stryker_env
pip install openpyxl jupyterlab pyvista ipywidgets trimesh
```

## Usage

```bash
conda activate stryker_env

# full pipeline on a tray file
python run_tray_pipeline.py --input "Tray#11.stp" --base-dir results_tray11

# just pairing (if parts already extracted)
python run_pairing_only.py --base-dir results_tray11

# build Excel output
python build_parts_excel.py --input "Tray#11.stp" --base-dir results_tray11 --out tray11_parts.xlsx
```

## Tech Stack

- **pythonocc-core 7.9.0** — OpenCascade bindings for B-rep geometry
- **BRepExtrema_DistShapeShape** — exact surface contact distance for pairing
- **DGCNN** (Dynamic Graph CNN) — point cloud encoder for cross-tray part identity (see CAD Similarity Matcher)
- pandas, numpy, openpyxl, PyVista

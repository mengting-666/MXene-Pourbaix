# Pourbaix plotting materials

This folder contains the scripts and processed plotting inputs for the 1D, 2D, and 3D Pourbaix diagrams. The collected version uses the PZC = -0.95 V setting and the updated fitted parameters dated 2026-12-06.

## Data scope

The shared Excel workbook keeps the original plotting parameters in columns A:B and combines all coverage groups into one table: `Coverage type`, `State`, `Energy (eV)`, `miu`, `alpha`, and `Legend`. The original energy values are preserved; the plotting scripts calculate relative free energies from these values and the reference parameters. The 1D CSV files are calculated plot coordinates and free-energy profiles. `updated-fit-parameters.csv` contains the fitted values used by the 3D field-corrected plot. Original DFT structures and full raw calculation outputs are not included.

## Contents

- `1D-Pourbaix/`: 1D plotting scripts, their shared 3D helper, three plot-ready CSV datasets. All dimensions read the shared workbook at the `Pourbaix/` root.
- `2D-Pourbaix/`: 2D plotting script and its helper; both read the shared workbook from the parent folder.
- `3D-Pourbaix/`: 3D plotting scripts, the minimized fitted-parameter table; scripts read the shared workbook at the `Pourbaix/` root.
- `3D-Pourbaix/all-species/`: scripts for all-species 3D surfaces; they read the shared workbook from `Pourbaix/` and the helper from the parent `3D-Pourbaix/` folder.

## Requirements

Python 3.10 or later with the packages listed in `requirements.txt`.

## Run

Run each command from the corresponding folder so generated figures and summaries are written beside the scripts.

```powershell
cd 1D-Pourbaix
python plot_all_species_profiles_1d.py

cd ..\2D-Pourbaix
python plot_she_rhe_pourbaix_2d.py

cd ..\3D-Pourbaix
python plot_solvation_variants_3d.py
python plot_she_rhe_pourbaix_3d.py

cd all-species
python plot_all_species_surfaces_3d.py
python plot_all_species_solvation_variants_3d.py
```

The scripts no longer print routine progress or saved-file messages. Warnings and errors remain visible.




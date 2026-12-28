# Figure S20 — Validation at composition-weighted lattice constants

From the package root with the dependencies in `requirements.txt` installed, run `python Fig_S20/plot.py`. Keep the package together so shared inputs and analysis modules remain available. PNG and PDF files are written to `outputs/`.

Panel a compares DFT and CE formation energies for 50 bulk and 50 slab structures. The three composition tables identify the lattice parameters. The CE source for each structure is stored with its prediction. Study 3 bulk energies use the fcc(111) CE model. Panel b compares DFT and linear-model adsorption energies for 17 H and 30 OH sites.

The code reads paired energies, calculates MAE, RMSE and R² with DFT as the reference, and checks all six displayed statistics. Formation-energy errors are displayed in meV per metal atom. The machine-readable metrics use eV per atom for formation and eV for adsorption. The reproduction starts from the paired predictions and DFT results.

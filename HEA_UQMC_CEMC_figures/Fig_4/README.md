# Figure 4 — Binding energy and activity per site

From the package root with the dependencies in `requirements.txt` installed, run `python Fig_4/plot.py`. Keep the package together so shared inputs and analysis modules remain available. PNG and PDF files are written to `outputs/`.

Rows show OH on PtPdIrRhRu fcc(111) top and H on FeCoNiPdPt fcc(100) hollow. The first three columns separate the homogeneous, CEMC and layer-shuffled ensembles. The last column compares their activity contributions by energy. Vertical lines mark the volcano optima.

The distributions use zero BE shifts, 20 initial homogeneous slabs and 19 snapshots for each of 20 annealed runs. Element-weighted densities use a Gaussian kernel with a width of 1.5 bins. The reference PNGs cover the first three columns only.

Run `python analysis/equiatomic/activity.py` to recompute the fourth column from stored site energies. For each method, each energy contributes exp(−|E − Eopt| / kBT) divided by the number of sites at T = 298 K. The energy grid is four times finer than the original binning. Raw contributions sum to the mean activity in the metadata. The displayed curves use Gaussian smoothing (σ = 2 fine bins) and shape-preserving cubic interpolation over ±0.2 eV around the optimum. Sum `*_contributions.csv` before smoothing to recover totals. `*_activity.csv` contains the interpolated lines.

Run `python analysis/equiatomic/recompute.py` to evaluate the stored structures and regenerate both the densities and the activity curves.

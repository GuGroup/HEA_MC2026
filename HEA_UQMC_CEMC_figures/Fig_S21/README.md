# Figure S21 — Energy traces during annealing

From the package root with the dependencies in `requirements.txt` installed, run `python Fig_S21/plot.py`. Keep the package together so shared inputs and analysis modules remain available. PNG and PDF files are written to `outputs/`.

The calculation starts at 2023 K and cools to 298 K. The baseline uses a 10 × 10 slab, 10,000 warm-up steps and 100,000 cooling steps. The other runs double the warm-up, double the cooling duration, or use a 15 × 15 slab. Each panel uses 20 trajectories sampled every 500 steps. The script divides the total CE energy by 1,000 or 2,250 metal atoms, checks that normalization, and plots the mean over the thin individual traces. Table S12 reports the corresponding activities.

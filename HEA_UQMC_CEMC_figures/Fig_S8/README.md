# Figure S8 — Fixed-temperature CEMC histograms

From the package root with the dependencies in `requirements.txt` installed, run `python Fig_S8/plot.py`. Keep the package together so shared inputs and analysis modules remain available. PNG and PDF files are written to `outputs/`.

The left and right columns use 2000 and 300 K. Rows show Study 1 (1,400 compositions), Study 2 ML4 and Study 3 fcc(100) hollow. The script reads the same fixed-temperature score grids as Table 1. Colors use Gaussian-smoothed 20 × 20 × 20 bin counts. Representative trials follow the Figure 1 selection rules, including a positive Kendall coefficient for Study 1 and ML4. The code checks all six selected IDs against `data/representatives.json`. Each row has its own vector PDF. The combined PDF uses the rendered rows.

# Figure S18 — Non-equiatomic surfaces

From the package root with the dependencies in `requirements.txt` installed, run `python Fig_S18/plot.py`. Keep the package together so shared inputs and analysis modules remain available. PNG and PDF files are written to `outputs/`.

The first five rows show OH on PtPdIrRhRu fcc(111) top. The next five show H on FeCoNiPdPt fcc(100) hollow. One element has a nominal fraction of 0.40 and each other element has 0.15. Columns compare homogeneous, CEMC and layer-shuffled CEMC slabs. The four CSV inputs contain the element-resolved density curves and the ensemble activity summaries from the two revision calculations. Plotting starts from those summaries and does not require running Monte Carlo.

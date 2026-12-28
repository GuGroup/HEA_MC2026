# Table 1 — Probability of improvement over homogeneous slabs

From the package root with the dependencies in `requirements.txt` installed, run `python Table_1/reproduce.py`. Keep the package together so shared inputs and analysis modules remain available. CSV, Markdown, HTML and validation results are written to `outputs/`. The script checks displayed values against `manuscript_reference.json` and exits with an error on any mismatch.

Each of 12 datasets has 10,000 paired trials. The CEMC score is compared to the homogeneous score with the same trial ID. Improvement means higher Kendall τb or lower MSE or CRPS. Ties do not count. The final row averages the 12 unrounded probabilities with equal weight.

The CEMC temperature grid has 18 values at 100 K intervals from 2000 to 300 K. The two fixed columns report the endpoints. Best uses the archived joint selection for each trial, checked against its score at the corresponding temperature. Study 1 uses the full 1,400-composition scores under `workflows/PtPdRhRuIr_fcc111/Study1/scores/crps_selection_activity_log`. The other grids are under `analysis_data`. The Figure S6 script calls the same calculation.

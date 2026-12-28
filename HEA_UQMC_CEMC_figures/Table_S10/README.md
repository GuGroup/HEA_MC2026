# Table S10 — Composition-error sensitivity

From the package root with the dependencies in `requirements.txt` installed, run `python Table_S10/reproduce.py`. Keep the package together so shared inputs and analysis modules remain available. CSV, Markdown, HTML and validation results are written to `outputs/`. The script checks displayed values against `manuscript_reference.json` and exits with an error on any mismatch.

The calculation uses the Table 1 metric directions, joint temperature selection and averaging rule with a 10% increase in the composition-error standard deviation. The archived inputs are integer counts of strict improvements over 10,000 paired trials per case. Study 1 supplies fixed and Best counts together. For the other 11 datasets, `fixed/` supplies all temperatures and `selected/` supplies both endpoints and Best. The code verifies that the endpoint counts agree. Figure S7 uses the same counts.

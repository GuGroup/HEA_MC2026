# Table S12 — Mean activity by annealing protocol

From the package root with the dependencies in `requirements.txt` installed, run `python Table_S12/reproduce.py`. Keep the package together so shared inputs and analysis modules remain available. CSV, Markdown, HTML and validation results are written to `outputs/`. The script checks displayed values against `manuscript_reference.json` and exits with an error on any mismatch.

The per-snapshot data cover four protocols, 20 independent slabs per protocol and 19 temperature states per slab, including 298 K. Compute the arithmetic mean across states for each slab, then across slabs. The relative change uses the unrounded baseline mean. See Figure S21 for the corresponding energy traces.

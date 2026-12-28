# Figure S7 — Sensitivity to composition uncertainty

From the package root with the dependencies in `requirements.txt` installed, run `python Fig_S7/plot.py`. Keep the package together so shared inputs and analysis modules remain available. PNG and PDF files are written to `outputs/`.

The composition-error standard deviation is 1.10 times its baseline value. Figure S7 and Table S10 share the same 10,000-trial counts. Best uses one jointly selected temperature for all three metrics in each trial.

For a numerical comparison with the SI artwork, run `python Fig_S7/plot.py --si-comparison`. The additional output uses the archived metric-specific maxima for Studies 2 and 3 and the archived Study 1 probabilities. It identifies the repeated fcc(111) hollow panel in the artwork. For ML1 the CRPS improvement probabilities are 0.6339 under joint selection and 0.8566 under separate optimization. The default figure uses joint selection and the site-specific data for all five HER panels.

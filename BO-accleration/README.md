# BO acceleration

`BO-accleration for different MNPs/` contains the three task configs,192-source SHAP, frozen LLM inputs, observations, sequential replay code and verified outputs. Start with its README. `Benchmark/` is unchanged.
#### Note on the exosome optimization experiment

A malfunction of the automated liquid-handling workstation caused an incorrect sample to be dispensed at step 19. The original run had reached step 29. Because each Bayesian optimization (BO) recommendation depends on the preceding observations, we retained steps 1–18, excluded the original observations from steps 19–29, and restarted the experiment at step 19. The SHAP prior, random seeds, and BO settings remained unchanged.

The 30 observations in `Exosome/observations.csv` comprise the 18 retained observations and 12 observations from the restarted run (steps 19–30).


A malfunction of the automated liquid-handling workstation caused an incorrect sample to be dispensed at step 19. The original run had reached step 29. Because each Bayesian optimization (BO) recommendation depends on the preceding observations, we retained steps 1–18, excluded the original observations from steps 19–29, and restarted the experiment at step 19. The SHAP prior, random seeds, and BO settings remained unchanged.

The 30 observations in `Exosome/observations.csv` comprise the 18 retained observations and 12 observations from the restarted run (steps 19–30).

In the December 22, 2026 update, the redundant pre-simplification backup archive was removed from the repository to avoid confusion between historical and final execution records. This removal did not alter the optimization algorithm, experimental observations, or reported results. The original backup has been retained separately for traceability.

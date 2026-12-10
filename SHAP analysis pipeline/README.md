# SHAP analysis pipeline

Standalone numerical analysis used by the multi-agent Extraction stage.

```powershell
.\run.ps1 -Mode full -OutputDirectory NEW_OUTPUT
.\run.ps1 -Mode refit -OutputDirectory NEW_OUTPUT
```

`full` performs five-model nested recipe-grouped cross-validation (5 repeats × 5 outer
folds, 4 inner folds), retains training-fold grid searches and rankings, refits the
association ExtraTrees model on all 192 measurements, and separately computes held-out
SHAP using selected fold parameters. `refit` recomputes only all-data SHAP and summaries;
it does not claim a fresh model comparison or held-out analysis.

`shap_analysis/pipeline.py` is the entry. `model_selection.py`, `fit_shap.py`,
`heldout_shap.py`, `association_summary.py` and `oil_context.py` retain the existing
methods. Input and configuration copies are byte-identical to the pre-move project.
No network, LLM, manuscript text, target explanations or judging labels are needed.

Outputs include model_selection/model_ranking.csv, fold parameters/predictions/grid
searches, association_model.joblib, shap_samples.csv, shap_arrays.npz, summary.json,
four Extraction summary documents, oil context and separate heldout_validation/.
The all-data SHAP is the source for association extraction. Held-out SHAP is diagnostic.
The current full-data refit specification is preserved; it does not reuse a single
outer fold's fitted model as the final association model.

Scope: this extracts the existing model/SHAP/summary pipeline. It does not add t-SNE,
association statistics or the 500-bootstrap uncertainty/plotting scripts for every
Fig. 3 panel. Those are not silently substituted by the CV repeats above.

The adjacent Multi-agent workflow calls this CLI with its own exact input paths.
Keep both projects beside each other. Reproduction outputs and tests belong outside
the source projects. A complete fresh model comparison can take substantially longer
than a refit-only check. Cached outer fits resume only with matching input/code/settings.

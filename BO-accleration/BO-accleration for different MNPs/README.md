# 192-source SHAP BO demos

Three independent task directories: `Antibody`, `Exosome`, `DNA`.
Each contains `config.json` (frozen algorithm settings), the 192-source SHAP input
(`shap_192_real_group_values.json`), the frozen LLM
initial points (`initial_points.json`), the saved observations (`observations.csv`) and the
core code (`legacy_domain_prior.py` + `core/`).

Run with Python 3.10 and `requirements.txt`:

```
python run_demo.py --task Antibody
python run_demo.py --task Exosome
python run_demo.py --task DNA
```

Each command replays all 30 records in order. Steps 1–3 use the frozen LLM initial points;
steps 4–30 refit BO using only the preceding observations and check the recommendation
against the saved record, raising immediately on any mismatch (self-checks write no files).
LLM seeds are 2/3/4 (Antibody/Exosome/DNA); BO, BoFire and MC seeds are 1.
Acquisition is `qLogEI + (2/t**2)*log(G)`. Outputs are `results/trajectory.csv` and
`results/summary.json` only.

The SHAP JSON is checked for its schema, 192 records, feature dimensions, and valid numeric values.

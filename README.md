# A³OF: Autonomous, Apprehensible and Accelerated Optimization

A³OF combines automated nanoparticle interfacial experiments, Bayesian optimization, SHAP analysis and a six-agent explanation workflow. This repository includes the laboratory control software and hardware designs, accelerated-BO demonstrations and benchmarks, numerical-analysis pipeline, multi-agent implementation and literature resources.

![A³OF framework overview](framework-overview.jpg)

## 1. Project structure and file guide

| Directory | Purpose |
|---|---|
| `Automation/` | Automated liquid handling, compatibility pre-detection, MNP translocation, image scoring and BO feedback. |
| `BO-accleration/` | Three bioassay BO demonstrations and simulated optimization benchmarks. |
| `SHAP analysis pipeline/` | Grouped model evaluation, SHAP calculation and association summaries. |
| `Multi-agent workflow/` | Extraction, query, mining, searching, writing and judging agents. |
| `RAG literature and graphs/` | Literature DOI list and interactive knowledge graph. |

The tables below describe every file currently supplied. Paths are relative to the directory named above each table. The directory spelling `BO-accleration` is retained in commands.

### Root files

| File | Function |
|---|---|
| `LICENSE` | License terms for this repository. |
| `README.md` | Project overview, file guide, installation and running instructions. |
| `framework-overview.jpg` | Overview image of the A³OF framework. |

### Automation

Directory: `Automation/`

| File | Function |
|---|---|
| `Arduino/Gripper_ESP32/Gripper_ESP32.ino` | ESP32 firmware controlling gripper/motion actions. |
| `Arduino/MNP_transportation_ESP32/mnp_transport_esp32/mnp_transport_esp32.ino` | ESP32 firmware controlling the MNP translocation mechanism. |
| `Arduino/OT-2_ESP32/OT-2_ESP32.ino` | OT-2-side ESP32 firmware for receiving and relaying commands. |
| `Arduino/PC_ESP32/PC_ESP32.ino` | PC-side ESP32 firmware for the communication bridge. |
| `Characterization.py` | Captures the configured imaging window, applies the scoring ROI, calls cluster scoring and returns the reward. |
| `Hardware design/Characterization module.STL` | Printable geometry of the characterization module. |
| `Hardware design/Hardware connection.tif` | Hardware connection diagram. |
| `Hardware design/Pre-detection module.STL` | Printable geometry of the pre-detection module. |
| `Hardware design/Translocation module.STL` | Printable geometry of the translocation module. |
| `Main.py` | PC entry point coordinating recipe recommendation, liquid preparation, pre-detection, particle translocation, image scoring and reward feedback. |
| `OT-2_control.py` | OT-2 liquid-handling controller: receives commands and performs P20/P300 transfers, dilution and interface preparation. |
| `Optimizer.py` | Defines the BO domain, fits the surrogate to recorded experiments, recommends recipes and updates the experiment CSV. |
| `Pre-detection.py` | Streamlit image-processing application for oil–surfactant compatibility pre-detection; writes the result for the main controller. |
| `aqueous_config.py` | Aqueous stock concentrations, densities and preparation settings; target composition is defined before MNP suspension addition. |
| `aqueous_preparation.py` | Mass-balance planning for aqueous surfactant/NaCl and oil-phase surfactant preparation; converts stock masses to transfer volumes using densities. |
| `cluster_scoring.py` | Image preprocessing, cluster/residual-region identification and morphology-based reward calculation. |
| `communication_config.py` | Shared signal-file locations used by the controller and image-processing processes. |
| `liquid_handling_config.py` | Pipette, dispensing-volume and flow-rate settings, including viscosity-dependent oil transfer rates. |
| `oil_config.py` | Oil and oil-surfactant stock properties, including density, stock concentration and carrier oil. |
| `stopping.py` | Convergence monitoring using reward changes and Hamming distances between recipes. |
| `stopping_config.py` | User-set convergence thresholds and stopping settings. |

### BO acceleration

Directory: `BO-accleration/`

| File | Function |
|---|---|
| `BO-accleration for different MNPs/Antibody/config.json` | Antibody search domain, algorithm settings, seeds and task-specific fixed conditions. |
| `BO-accleration for different MNPs/Antibody/core/bo_engine.py` | Candidate generation, GP fitting, prior-weighted acquisition scoring, tie handling and next-recipe recommendation. |
| `BO-accleration for different MNPs/Antibody/core/corrected_prior_core.py` | Feature-name alignment and prior/acquisition combination utilities. |
| `BO-accleration for different MNPs/Antibody/core/prior192.py` | Validates the 192-record SHAP JSON and builds feature/category prior factors. |
| `BO-accleration for different MNPs/Antibody/initial_points.json` | Frozen LLM initial recipes for the first three steps. |
| `BO-accleration for different MNPs/Antibody/legacy_domain_prior.py` | Domain definitions, feature encoding and prior-building utilities. |
| `BO-accleration for different MNPs/Antibody/observations.csv` | Saved experimental recipes and rewards for the 30-step trajectory. |
| `BO-accleration for different MNPs/Antibody/shap_192_real_group_values.json` | 192-record grouped SHAP input used to construct the BO prior. |
| `BO-accleration for different MNPs/DNA/config.json` | DNA search domain, algorithm settings, seeds and task-specific fixed conditions. |
| `BO-accleration for different MNPs/DNA/core/bo_engine.py` | Candidate generation, GP fitting, prior-weighted acquisition scoring, tie handling and next-recipe recommendation. |
| `BO-accleration for different MNPs/DNA/core/corrected_prior_core.py` | Feature-name alignment and prior/acquisition combination utilities. |
| `BO-accleration for different MNPs/DNA/core/prior192.py` | Validates the 192-record SHAP JSON and builds feature/category prior factors. |
| `BO-accleration for different MNPs/DNA/initial_points.json` | Frozen LLM initial recipes for the first three steps. |
| `BO-accleration for different MNPs/DNA/legacy_domain_prior.py` | Domain definitions, feature encoding and prior-building utilities. |
| `BO-accleration for different MNPs/DNA/observations.csv` | Saved experimental recipes and rewards for the 30-step trajectory. |
| `BO-accleration for different MNPs/DNA/shap_192_real_group_values.json` | 192-record grouped SHAP input used to construct the BO prior. |
| `BO-accleration for different MNPs/Exosome/config.json` | Exosome search domain, algorithm settings, seeds and task-specific fixed conditions. |
| `BO-accleration for different MNPs/Exosome/core/bo_engine.py` | Candidate generation, GP fitting, prior-weighted acquisition scoring, tie handling and next-recipe recommendation. |
| `BO-accleration for different MNPs/Exosome/core/corrected_prior_core.py` | Feature-name alignment and prior/acquisition combination utilities. |
| `BO-accleration for different MNPs/Exosome/core/prior192.py` | Validates the 192-record SHAP JSON and builds feature/category prior factors. |
| `BO-accleration for different MNPs/Exosome/initial_points.json` | Frozen LLM initial recipes for the first three steps. |
| `BO-accleration for different MNPs/Exosome/legacy_domain_prior.py` | Domain definitions, feature encoding and prior-building utilities. |
| `BO-accleration for different MNPs/Exosome/observations.csv` | Saved experimental recipes and rewards for the 30-step trajectory. |
| `BO-accleration for different MNPs/Exosome/shap_192_real_group_values.json` | 192-record grouped SHAP input used to construct the BO prior. |
| `BO-accleration for different MNPs/README.md` | Three-assay replay instructions, seed settings and acquisition formula. |
| `BO-accleration for different MNPs/requirements.txt` | Pinned dependencies for the three-assay replay environment. |
| `BO-accleration for different MNPs/run_demo.py` | Replays each task sequentially, checks each recommendation against its saved observation and writes trajectory/summary outputs. |
| `BO-accleration for different MNPs_backup_before_simplify.zip` | Archived version before code simplification; not a runtime input. |
| `Benchmark/G(x) method/Chemical-LLM-BO-G.py` | LLM initialization and prior-informed BO benchmark for the simulated chemical-yield problem. |
| `Benchmark/G(x) method/Test function-LLM-BO-G.py` | LLM initialization and prior-informed BO benchmark for the test-function problem. |
| `Benchmark/G(x) method/benchmark_prior_core.py` | Shared prior construction, named-feature alignment and acquisition helpers for the G(x) benchmarks. |
| `Benchmark/LLM-warm start/Warm-start chemical.py` | Compares random, Latin-hypercube and Sobol initial sampling on the simulated chemical-yield problem. |
| `Benchmark/LLM-warm start/Warm-start testfunction.py` | Compares random, Latin-hypercube and Sobol initial sampling on the Hartmann-6 test function. |
| `README.md` | BO acceleration module overview. |

### SHAP analysis

Directory: `SHAP analysis pipeline/`

| File | Function |
|---|---|
| `README.md` | Model-comparison and SHAP workflow instructions. |
| `SHA256.json` | File fingerprint manifest. |
| `config/association_refit.json` | Settings for refitting the association model and computing SHAP. |
| `config/model_selection.json` | Candidate models, parameter search and grouped cross-validation settings. |
| `inputs/observations_192.csv` | 192 experimental observations used for model fitting and SHAP analysis. |
| `inputs/oil_properties.csv` | Oil descriptors used to contextualize extracted associations. |
| `requirements.txt` | Dependencies for model fitting and SHAP analysis. |
| `run.ps1` | PowerShell launcher for full analysis or association refitting. |
| `shap_analysis/__init__.py` | Python package initializer. |
| `shap_analysis/association_summary.py` | Summarizes feature values, rewards and SHAP contributions for association extraction. |
| `shap_analysis/fit_shap.py` | Fits the full-data association model and calculates sample-level SHAP values. |
| `shap_analysis/heldout_shap.py` | Calculates held-out SHAP diagnostics using outer-fold models. |
| `shap_analysis/model_selection.py` | Nested grouped cross-validation and candidate-model performance comparison. |
| `shap_analysis/oil_context.py` | Builds oil-property context for interpreting oil-type associations. |
| `shap_analysis/pipeline.py` | Coordinates model comparison, refitting, SHAP calculation and summary generation. |

### Multi-agent workflow

Directory: `Multi-agent workflow/`

| File | Function |
|---|---|
| `.env.example` | Template for API credentials and service settings. |
| `.gitignore` | Excludes local credentials and generated files from version control. |
| `README.md` | Detailed multi-agent setup and workflow instructions. |
| `Run quick demo.cmd` | Windows launcher for the quick demonstration. |
| `config.json` | Agent, model, input, service and workflow configuration. |
| `inputs/experiments/observations_192.csv` | Experimental recipe/reward input for the explanation workflow. |
| `inputs/literature/corpus_manifest.json` | Literature-corpus inventory and metadata. |
| `inputs/materials/materials.json` | Material definitions and contextual information. |
| `inputs/materials/oil_properties.csv` | Oil-property descriptors. |
| `inputs/study.json` | Study background and variable definitions. |
| `requirements.txt` | Multi-agent Python dependencies. |
| `src/agents/__init__.py` | Python package initializer. |
| `src/agents/extraction.py` | Extraction-agent orchestration: derives experimental associations. |
| `src/agents/judging.py` | Judging-agent orchestration: evaluates evidence support and relevance. |
| `src/agents/mining.py` | Mining-agent orchestration: gathers candidate literature. |
| `src/agents/query.py` | Query-agent orchestration: generates the query plan. |
| `src/agents/searching.py` | Searching-agent orchestration: retrieves supporting evidence. |
| `src/agents/writing.py` | Writing-agent orchestration: generates scientific explanations. |
| `src/common/__init__.py` | Python package initializer. |
| `src/common/artifacts.py` | Structured agent handoffs and artifact saving/validation. |
| `src/common/audit_log.py` | Sanitized workflow event and error logging. |
| `src/common/llm_client.py` | Model API calls, structured responses and recorded-request handling. |
| `src/common/recorded.py` | Loading and validation of saved workflow handoffs. |
| `src/common/settings.py` | Configuration loading and local runtime settings. |
| `src/components/__init__.py` | Python package initializer. |
| `src/components/extraction/__init__.py` | Python package initializer. |
| `src/components/extraction/association_retrieval.py` | Retrieves association-summary context for extraction. |
| `src/components/extraction/prompts.py` | Association-extraction prompt templates. |
| `src/components/judging/__init__.py` | Python package initializer. |
| `src/components/judging/assessment.py` | Combines claim-support and relevance assessments into evaluation outputs. |
| `src/components/judging/claim_assessment.py` | Assesses individual explanatory claims against supporting evidence. |
| `src/components/judging/engine.py` | Judging requests, evaluation packets and model configuration. |
| `src/components/judging/evidence_selection.py` | Selects source passages for claim assessment. |
| `src/components/judging/literal_spans.py` | Handles literal source spans and passage chunks. |
| `src/components/judging/relevance_core.py` | Evaluates explanations against the extracted experimental associations. |
| `src/components/mining/__init__.py` | Python package initializer. |
| `src/components/mining/acquisition.py` | Literature acquisition, DOI normalization and deduplication. |
| `src/components/mining/download_worker.py` | Paper-download worker using the configured download environment. |
| `src/components/query/__init__.py` | Python package initializer. |
| `src/components/query/prompts.py` | Query-generation prompt templates. |
| `src/components/query/query_v4.py` | Builds and refines variable-specific query plans and intermediate-factor questions. |
| `src/components/searching/__init__.py` | Python package initializer. |
| `src/components/searching/answer_contract.py` | Checks the structure of retrieved evidence outputs. |
| `src/components/searching/client.py` | Retrieval/model service client and passage access. |
| `src/components/searching/engine.py` | Evidence-retrieval orchestration and question routing. |
| `src/components/searching/indexing.py` | Prepares the LightRAG workspace and imports literature. |
| `src/components/searching/prompts.py` | Evidence-search and reading prompt templates. |
| `src/components/searching/quote_repair.py` | Checks and repairs source-quotation alignment. |
| `src/components/searching/runner.py` | Runs the searching stage and manages workspace snapshots. |
| `src/components/writing/__init__.py` | Python package initializer. |
| `src/components/writing/citation_repair.py` | Repairs citation identifiers in generated explanations. |
| `src/components/writing/common.py` | Shared writing-stage I/O and utility functions. |
| `src/components/writing/evidence_branches.py` | Organizes evidence facts, explanatory branches and coverage. |
| `src/components/writing/historical_controller_prompt.py` | Prompt definition used by the supplementary-research controller. |
| `src/components/writing/prompts.py` | Explanation-writing prompt templates. |
| `src/components/writing/reference_facts.py` | Extracts and registers facts from retrieved source pages. |
| `src/components/writing/report_contract.py` | Validates explanation-report structure. |
| `src/components/writing/research_check.py` | Checks whether supplementary evidence gathering is complete. |
| `src/components/writing/runner.py` | Runs writing and supplementary-research stages, with resume support. |
| `src/components/writing/serpapi_ai_mode.py` | Supplementary search through the configured SerpAPI AI Mode service. |
| `src/components/writing/sources.py` | Loads evidence sources and supporting passages. |
| `src/components/writing/supplement_v4.py` | Controls supplementary research to address evidence gaps. |
| `src/components/writing/synthesis.py` | Prepares source-grounded synthesis inputs. |
| `src/components/writing/thinking.py` | Model-call streaming, caching and usage handling. |
| `src/components/writing/web.py` | Fetches web pages and PDF content for supplementary evidence. |
| `src/components/writing/workflow.py` | Coordinates evidence preparation, supplementary research and explanation generation. |
| `src/pipeline.py` | LangGraph entry point connecting the six agents. |
| `src/runtime.py` | Runtime directory and process-lock handling. |
| `tests/data/associations.json` | Saved association-extraction output for the quick demonstration. |
| `tests/data/literature.json` | Saved literature-stage handoff for the quick demonstration. |
| `tests/data/query_plan.json` | Saved query plan for the quick demonstration. |
| `tests/data/rag/ion_concentration_in_water.json` | Saved retrieved evidence for ion concentration in water. |
| `tests/data/rag/oil_type.json` | Saved retrieved evidence for oil type. |
| `tests/data/rag/ratio_of_surfactant_in_water.json` | Saved retrieved evidence for ratio of surfactant in water. |
| `tests/data/rag/surfactant_in_water.json` | Saved retrieved evidence for surfactant in water. |
| `tests/data/writing/ion_concentration_in_water.json` | Saved writing-stage preparation for ion concentration in water, used by the quick demonstration. |
| `tests/data/writing/oil_type.json` | Saved writing-stage preparation for oil type, used by the quick demonstration. |
| `tests/data/writing/ratio_of_surfactant_in_water.json` | Saved writing-stage preparation for ratio of surfactant in water, used by the quick demonstration. |
| `tests/data/writing/surfactant_in_water.json` | Saved writing-stage preparation for surfactant in water, used by the quick demonstration. |
| `tests/run_quick_validation.py` | Quick demonstration using saved intermediate inputs, SHAP refitting and new writing/judging calls. |

### Literature resources

Directory: `RAG literature and graphs/`

| File | Function |
|---|---|
| `Knowledge_Graph.html` | Interactive knowledge-graph viewer for exploring entities and relationships. |
| `Papers_DOI_296.txt` | DOI list of the 296-paper literature corpus. |

## 2. Installation guide

### Configuration

The project configuration is:

- Operating system: Windows 11, 64-bit
- Main Python environment: Python 3.11, managed with Conda
- CPU: Intel(R) Core(TM) Ultra 5 225H (1.70 GHz)
- Memory: 16 GB RAM or greater recommended
- GPU: NVIDIA RTX 5050
- Storage: At least 10 GB of free disk space recommended

Use a separate **Python 3.10** environment for the three bioassay BO demonstrations, as specified in their README. Install each module's own `requirements.txt` in its environment; the repository does not use a single shared dependency file.

For the multi-agent environment:

```powershell
conda create -n a3of-agents python=3.11
conda activate a3of-agents
cd "Multi-agent workflow"
pip install -r requirements.txt
Copy-Item .env.example .env
```

Write your own API keys to `.env`. Set the service endpoints in the module configuration. A new literature-processing run also requires the configured paper-download, MinerU and LightRAG services.

## 3. Running instructions

### Automation

Configure the stocks and measured densities in `aqueous_config.py` and `oil_config.py`, pipettes and flow rates in `liquid_handling_config.py`, and convergence settings in `stopping_config.py`. Match serial ports, wells and imaging-window settings to the apparatus. Upload the corresponding ESP32 firmware and deploy `OT-2_control.py` on the OT-2 controller.

The main controller reads `Automation/BO-test.csv`. Supply the experiment-history CSV at that path before starting; this file is not included in the current directory. Use the schema expected by `Optimizer.py`.

From `Automation/`, start the pre-detection and characterization services in separate terminals, then start the main controller:

```powershell
python -m streamlit run Pre-detection.py
python Characterization.py
python Main.py
```

These are hardware-control entry points. Their environment requires the imported computer-vision, serial, Windows capture and BO packages; the OT-2 controller additionally uses the Opentrons environment.

### Three bioassay BO demonstrations

From `BO-accleration/BO-accleration for different MNPs/`, use Python 3.10:

```powershell
pip install -r requirements.txt
python run_demo.py --task Antibody
python run_demo.py --task Exosome
python run_demo.py --task DNA
```

Each task replays 30 observations. Steps 1–3 use the frozen initial recipes; steps 4–30 refit BO using preceding observations and check each recommendation against the saved trajectory. The acquisition score is `qLogEI + (2/t**2) * log(G)`. LLM initialization seeds are 2, 3 and 4 for Antibody, Exosome and DNA; BO, BoFire and Monte Carlo seeds are 1. Results are saved to each task's `results/trajectory.csv` and `results/summary.json`.

The separate `Benchmark/` scripts implement simulated sampling and G(x)-guided optimization experiments. Run the selected script from its own directory after configuring its dependencies and, where used, model credentials. The two `LLM-warm start/` scripts compute random/LHS/Sobol sampling baselines; their directory name does not mean that those scripts call an LLM.

### Model evaluation and SHAP analysis

From `SHAP analysis pipeline/`, install `requirements.txt` in the scientific environment and run:

```powershell
.\run.ps1 -Mode full -OutputDirectory runs/analysis_new
```

`full` performs nested grouped model evaluation, association-model refitting and SHAP analysis. To run only the association refit and summaries:

```powershell
.\run.ps1 -Mode refit -OutputDirectory runs/refit_new
```

Use `-Python "path/to/python.exe"` to select a specific scientific environment. Outputs include model-comparison tables, SHAP values and association summaries in the requested directory.

### Multi-agent explanations

From `Multi-agent workflow/`, run the quick demonstration:

```powershell
python -B -X utf8 tests/run_quick_validation.py
```

Alternatively, double-click `Run quick demo.cmd`. The demonstration refits SHAP, uses saved associations, queries and evidence, and makes new writing and judging calls. Results are written under `runs/`.

To run the configured six-agent pipeline with literature processing:

```powershell
python -B -X utf8 src/pipeline.py --config config.json --output runs/new_experiment
```

### Literature and knowledge graph

Open `RAG literature and graphs/Knowledge_Graph.html` in a browser to explore the graph. `Papers_DOI_296.txt` provides the literature identifiers; the HTML viewer is separate from the LightRAG retrieval service.

## License

See [LICENSE](LICENSE).

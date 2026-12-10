# A³OF multi-agent workflow

A³OF combines experimental data and SHAP analysis with literature retrieval to generate mechanistic explanations of nanoparticle interfacial translocation. Built with LangGraph, the workflow connects six agents: Extraction, Query, Mining, Searching, Writing, and Judging.

# 1. Project structure and contents

| Path | Contents |
|---|---|
| `src/pipeline.py` | Entry point for the six-agent workflow. |
| `src/agents/` | Extraction, Query, Mining, Searching, Writing, and Judging agents. |
| `src/components/` | Agent implementations and prompt templates. |
| `src/common/` | Shared settings, API requests, and workflow utilities. |
| `inputs/` | The 192 experimental observations, oil properties, study context, and literature metadata. |
| `tests/run_quick_validation.py` | Quick demonstration using supplied intermediate inputs. |
| `tests/data/` | Saved associations, query plans, literature passages, and Writing preparation for the demonstration. |
| `config.json` | Model, API endpoint, and workflow settings. |
| `.env.example` | API credential template. |
| `requirements.txt` | Python dependencies. |
| `Run quick demo.cmd` | Windows launcher for the quick demonstration. |

The adjacent `SHAP analysis pipeline/` directory provides numerical analysis. The adjacent `RAG literature and graphs/` directory contains the literature DOI list and interactive knowledge graph.

# 2. Installation guide

## Tested configuration

The framework has been tested with the following configuration:

- Operating system: Windows 11, 64-bit
- Python: 3.11
- Environment manager: Conda
- CPU: Intel(R) Core(TM) Ultra 5 225H (1.70 GHz)
- Memory: 16 GB RAM or greater recommended
- GPU: NVIDIA GeForce RTX 5050
- Storage: At least 10 GB of free disk space recommended

## Install dependencies

Open a terminal in this directory and run:

```powershell
conda create -n a3of-multiagent python=3.11 -y
conda activate a3of-multiagent
python -m pip install -r requirements.txt
```

## Configure API credentials

Copy `.env.example` to `.env` if `.env` does not already exist. Enter your own API keys in `.env`.

# 3. Run the workflow

## Quick demonstration

With the environment activated, double-click `Run quick demo.cmd`, or run:

```powershell
python -B -X utf8 tests/run_quick_validation.py
```

The demonstration recomputes SHAP from the supplied experimental data, loads saved associations and literature evidence, and generates new explanations and Judging assessments through API calls.

Results are saved under `runs/quick_demo_<timestamp>/`. Open `explanations.html` to view the explanations; assessment results are saved under `06_judging/`.

## Full workflow

Keep the adjacent `SHAP analysis pipeline/` directory. Configure the literature download environment, LightRAG/MinerU backend, and prepared crossing-mechanism library in `config.json`, then run:

```powershell
python -B -X utf8 src/pipeline.py --config config.json --output runs/new_experiment
```

The full workflow executes all six agents and saves results in the specified output directory. Its literature services require separate installation and configuration.
# Global or Local Dispersion? Rule-Specific Radius Updates in an Evolving UnimNeuron Classifier

**NOVA IMS · Data Stream Mining · Research Project T07 · 2026/2027**

This repository investigates whether using rule-specific (local) dispersion instead of a global stream dispersion estimate improves the predictive performance of the evolving UnimNeuron Safe neuro-fuzzy classifier.

The original classifier is preserved in `src/baseline/`. The proposed extension is isolated in `src/proposed/`. Both variants are evaluated on the same observations under a prequential (test-then-train) protocol. The IEEE-style paper is in [`paper/IEEE_Paper/`](paper/IEEE_Paper/).

## Method

- **Baseline (`ENF_Unim_Safe`)**: each updated rule's Gaussian radius is smoothed towards a dispersion estimate calculated over the whole stream.
- **Proposed (`ENF_Unim_Safe_Local`)**: each rule additionally maintains a running mean of squared feature-vector norms. Once the rule has incorporated at least `n_min` observations, its radius is smoothed towards its local dispersion instead. Other shared model settings are kept identical.
- **Preprocessing**: online min–max scaling uses only feature extrema from *previous* observations; the extrema are updated after the current observation is transformed. The transformed values are clipped to `[0, 1]`.

The main comparison evaluates cumulative prequential accuracy, macro-F1, rule counts, per-rule radius evolution, processing time, and prediction fallbacks. The reported mean ± standard deviation values describe cumulative metric histories **within a single run**, not variability across repeated runs.

## Setup

**Reference environment:** `Python 3.12.3` on Windows 10. Dependencies are pinned in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/LouisSilva/Data-Stream-Mining-Group-Project-T07.git
cd Data-Stream-Mining-Group-Project-T07
python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The experiments use datasets and synthetic generators supplied by [River](https://github.com/online-ml/river).

## Run the experiments

**Main comparison (produces the results for the paper):**

```bash
python -m experiments.exp_sota_comparison
```

**Optional UnimNeuron component ablation:**

```bash
python -m experiments.exp_ablation
```

The comparison runs the baseline and local variants on the streams listed below. For a shorter trial, change `experiment_mode: complete` to `experiment_mode: prelim` under `experiments.sota_comparison` in [`experiments/experiment_config.yaml`](experiments/experiment_config.yaml). **Use `complete` to reproduce the paper's sample counts.**

## Datasets and configuration

The default *complete* comparison uses:

| Stream | River source | Observations | Features | Classes |
| --- | --- | ---: | ---: | ---: |
| Sine | `datasets.synth.Sine` | 40,000 | 2 | 2 |
| Bananas | `datasets.Bananas` | 5,000 | 2 | 2 |
| Elec2 | `datasets.Elec2` | 10,000 | 8 | 2 |
| Agrawal with concept drift | `datasets.synth.ConceptDriftStream` with Agrawal generators | 20,000 | 9 | 2 |

Synthetic-stream settings in the YAML configuration:

- **Sine:** generator seed `42`.
- **Agrawal drift:** initial classification function `0` (seed `1`), subsequent function `1` (seed `2`), drift-generator seed `42`, position `10,000`, transition width `1,000`.

The compared models share `max_rules = 500`, `tau_merge = 0.62`, `act_min_update = 0.3`, `dist_safe_factor = 3.0`, and `forget_counts = 0.99`. The proposed model additionally uses `n_min = 5`. Their definitions, stream lengths, selected metrics, plotting settings, and output directories are controlled by [`experiments/experiment_config.yaml`](experiments/experiment_config.yaml).

## Generated outputs

The main command generates results under `results/sota/`:

```text
results/sota/
├── predictive_performance.tex
├── hyperparameters.tex
├── selected_data_streams.tex
└── <dataset_name>/
    ├── <dataset_name>_acc_all_models.pdf
    ├── <dataset_name>_macro_f1_all_models.pdf
    ├── <dataset_name>_rules_all_models.pdf
    ├── <dataset_name>_sigma_heatmap.pdf
    └── rules_<model_name>.tex
```

The program also prints per-model metrics, total runtime, final rule counts, and prediction-fallback counts to the terminal. To preserve an execution log, redirect the command's output to a text file. Processing times depend on the machine and other running processes.

The ablation command writes its figures and `exp_ablation_summary.tex` under `results/ablation/`.

## Paper and repository structure

```text
src/baseline/                 Preserved UnimNeuron baseline models
src/proposed/                 Rule-specific dispersion extension
experiments/                  Comparison and ablation entry points
experiments/utils/            Data loading, evaluation, metrics, plotting, LaTeX export
experiments/experiment_config.yaml
paper/IEEE_Paper/main.tex     IEEE manuscript source
paper/IEEE_Paper/main.pdf     Compiled manuscript snapshot
paper/IEEE_Paper/tables/      LaTeX tables included by main.tex
paper/IEEE_Paper/figures/     Figures included by main.tex
requirements.txt             Pinned Python dependencies
```

The manuscript uses the IEEE conference LaTeX class. Compile `paper/IEEE_Paper/main.tex` in Overleaf or a local LaTeX environment with `IEEEtran`, the required packages, and BibTeX support. The bibliography is `paper/IEEE_Paper/references.bib`.

## Original implementation and acknowledgment

The preserved baseline originates from the [UnimNeuron-EvolvingNF repository](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF), accompanying *UnimNeuron: Automatic Connective Selection for Interpretable Neuro-Fuzzy Rules* (FUZZ-IEEE 2026). See the [paper bibliography](paper/IEEE_Paper/references.bib) for the corresponding citation.

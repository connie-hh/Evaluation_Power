# Evaluation Power of Demonstrations vs. Comparisons

This repository contains the code and example data for the paper *Evaluation Power for Generative Models: Demonstrations versus Comparisons*.

Namely, we compares two ways of deciding evaluation between two models:

1. **Demonstrations** (`Scripts/Demonstrative/`): score human-written demonstrations under each model, then pick the model with the higher average likelihood.
2. **Comparisons** (`Scripts/Comparative/`): ask a judge to compare a model 1 output against a model 2 output, then pick the model with the higher win rate.

Both evaluators are bootstrapped over a grid of sample sizes `m`. `Data_Analysis.ipynb` plots how each evaluator's score changes as `m` grows.

The scripts that produce the demonstrative and comparative data, as well as their evaluation algorithms, are documented in [Scripts/Demonstrative/README.md](Scripts/Demonstrative/README.md) and [Scripts/Comparative/README.md](Scripts/Comparative/README.md). This README covers the outputs of the final step of each evaluation experiment, and how they can be analyzed in [Data_Analysis.ipynb](Data_Analysis.ipynb).

```
.
├── Data_Analysis.ipynb
├── Example_Data/example_outputs/            # example comparative data (model responses, judge requests)
└── Scripts/
    ├── Demonstrative/
    │   ├── score_model_responses.py         # human demonstrations -> per-model log probs
    │   └── run_model_likelihood_evaluator.py
    └── Comparative/
        ├── Data_Generation/
        │   ├── p1_generate_tested_model_responses.py
        │   ├── p2_format_comparative_data.py
        │   └── p3_decode_comparative_data.py
        └── run_winrate_evaluator.py
```

## General Repository Requirements

- Python 3 with `numpy`, `pandas`, and `matplotlib`. These are enough to run both evaluators and the notebook.
- The upstream generation and scoring scripts also need `torch` and `transformers`.

```bash
pip install numpy pandas matplotlib          # evaluators + notebook
pip install torch transformers               # upstream scoring / generation
```

## Data Generation and Evaluator Experiments.

Refer to [Scripts/Demonstrative/README.md](Scripts/Demonstrative/README.md) and [Scripts/Comparative/README.md](Scripts/Comparative/README.md).

To compare the two evaluators directly (i.e. `Scripts/Demonstrative/run_model_likelihood_evaluator.py` and `Scripts/Comparative/run_winrate_evaluator.py`), use the same `R`, `M`, `m_grid`, and `--random_seed` for both runs.

## Analysis (`Data_Analysis.ipynb`)

The final analysis notebook plots each evaluator's respective output metrics against `m` (i.e. log-avg-likelihood for demonstrative data evaluation, and win-rate for comparative data evaluatiotn). The x-axis is log-scaled. Each plot shows the median across the `R` trials, with a 2.5–97.5 percentile band. 

| Notebook section | Function | Reads columns | Input file |
|---|---|---|---|
| 1. Model score | `plot_log_avg_likelihood_vs_m(df, ...)` | `m`, `log_avg_likelihood_model_1`, `log_avg_likelihood_model_2` | Output of `Scripts/Demonstrative/run_model_likelihood_evaluator.py` |
| 2a. One judge | `plot_win_rate_vs_m(df, ...)` | `m`, `win_rate_model_1` | Output of `Scripts/Comparative/run_winrate_evaluator.py` |
| 2b. Several judges | `plot_win_rate_vs_m_multi([paths or dfs], labels=...)` | `m`, `win_rate_model_1` | Several `Scripts/Comparative/run_winrate_evaluator.py` outputs, e.g. one per judge model |

Minimal usage, assuming the evaluators were run from the repository root with the output paths used in the two sub-READMEs (`results/demonstrative/likelihood_results.csv` and `results/comparative/winrate_results.csv`):

```python
# Section 1: demonstrations
result_bootstrap_like = pd.read_csv("results/demonstrative/likelihood_results.csv")
summary = plot_log_avg_likelihood_vs_m(
    result_bootstrap_like,
    model_names=("Model 1", "Model 2"),
    title="Log average likelihood vs m",
    save_path="results/figures/log_lik.png",
)
summary["separation_m"]   # smallest m after which the two bands never overlap, or None

# Section 2a: one judge
results_comparative = pd.read_csv("results/comparative/winrate_results.csv")
q = plot_win_rate_vs_m(results_comparative, model_name="Model 1",
                       save_path="results/figures/winrate.png")

# Section 2b: several judges (legend labels default to the file names)
plot_win_rate_vs_m_multi(
    {"Judge A": "results/comparative/winrate_judgeA.csv",
     "Judge B": "results/comparative/winrate_judgeB.csv"},
)
```

### Output Figures

- **Demonstrative Evaluation: Likelihood plot (Section 1)**:
  - For each `m`, it takes the 2.5th, 50th, and 97.5th percentiles of `log_avg_likelihood_model_j` across trials.
  - The dashed vertical line marks `separation_m`: the smallest `m` from which the two models' percentile bands are disjoint for every larger `m` in the grid.
  - If no such `m` exists, the notebook prints a message and draws no line.
  - The function returns a dict mapping each model name to its percentile table, plus `separation_m`.
- **Comparative Evaluation: Win-rate plots (Sections 2a and 2b)**:
  - They show the same percentile summary of `win_rate_model_1`, plus the **mean** across trials as a dashed line and the 0.5 decision threshold as a dotted line.
  - They return the per-`m` summary table, with columns `lo`, `median`, `hi`, and `mean`. Section 2b returns one such table per label.


### Saving figures

All three plot functions create the `save_path` directory if it is missing and never overwrite an existing file: if `name.png` exists they save `name_1.png`, `name_2.png`, and so on. Pass `save_path=None` to only display the figure.

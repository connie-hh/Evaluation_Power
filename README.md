# Evaluation Power of Demonstrations vs. Comparisons

This repository contains the code and example data for the paper *Evaluation Power for Generative Models: Demonstrations versus Comparisons*.

It compares two ways of deciding which of two models (model 1 or model 2) is "correct":

1. **Demonstrations** (`Scripts/Demonstrative/`): score human-written demonstrations under each model, then pick the model with the higher average likelihood.
2. **Comparisons** (`Scripts/Comparative/`): ask a judge to compare a model 1 output against a model 2 output, then pick the model with the higher win rate.

Both evaluators are bootstrapped over a grid of sample sizes `m`. `Data_Analysis.ipynb` plots how each evaluator's score changes as `m` grows.

The scripts that produce the evaluators' inputs (scoring, generation, formatting, decoding) are documented in [Scripts/Demonstrative/README.md](Scripts/Demonstrative/README.md) and [Scripts/Comparative/README.md](Scripts/Comparative/README.md). This README covers the final step of each pipeline and how its output feeds the notebook.

## Repository layout

```
.
├── Data_Analysis.ipynb                         # plots evaluator outputs vs. m
├── Example_Data/                               # (currently empty)
└── Scripts/
    ├── Demonstrative/
    │   ├── p2_score_model_responses.py         # human responses -> per-model log probs
    │   ├── p3_run_model_likelihood_evaluator.py
    │   └── example_outputs/
    │       ├── s2_human_responses.csv          # example input to p2
    │       └── s2_probabilities_with_responses.csv   # example output of p2 / input to p3
    └── Comparative/
        ├── p1_generate_tested_model_responses.py
        ├── p2_format_comparative_data.py       # builds judge requests + response_order.csv
        ├── p3_decode_comparative_data.py       # judge's 1/2 choice -> model_1_won
        ├── p3_run_winrate_evaluator.py
        └── example_outputs/
```

## Requirements

- Python 3 with `numpy`, `pandas`, and `matplotlib`. These are enough to run both evaluators and the notebook.
- The upstream generation and scoring scripts also need `torch` and `transformers`.

```bash
pip install numpy pandas matplotlib          # evaluators + notebook
pip install torch transformers               # upstream scoring / generation
```

All commands below are run from the repository root.

---

## 1. Demonstrative evaluator

### Input

A CSV with one row per human demonstration and two columns of **summed sequence log probabilities**: `model_1_logprob` and `model_2_logprob`. This file is the output of `p2_score_model_responses.py`. Any other columns are ignored, and NaN values cause an error.

Example input: [Scripts/Demonstrative/example_outputs/s2_probabilities_with_responses.csv](Scripts/Demonstrative/example_outputs/s2_probabilities_with_responses.csv) (10,000 rows).

### Run

```bash
python Scripts/Demonstrative/p3_run_model_likelihood_evaluator.py \
  --generative_data Scripts/Demonstrative/example_outputs/s2_probabilities_with_responses.csv \
  --correct_model 1 \
  --R 1000 \
  --M 1000 \
  --m_grid 5 10 100 200 500 750 1000 \
  --output_path results/demonstrative/likelihood_results.csv \
  --random_seed 42
```

| Argument | Meaning |
|---|---|
| `--correct_model` | The ground-truth correct model (`1` or `2`); used to compute `is_correct`. |
| `--R` | Number of bootstrap trials. |
| `--M` | Rows drawn (with replacement) per trial. |
| `--m_grid` | Sample sizes to evaluate. Each must satisfy `0 < m ≤ M`. |
| `--random_seed` | Optional. Set it if you need the results to be reproducible. |

The output directory is created automatically.

### What it computes

For each trial `r`, the script draws `M` rows once and evaluates every `m` on the first `m` of them, so each trial's results are nested prefixes. For each `m`:

```
log_avg_likelihood_model_j = logsumexp(model_j_logprob[:m]) - log(m)
                           = log( (1/m) Σ p_j(t_i) )
```

The selected model is `1` if `log_avg_likelihood_model_1 >= log_avg_likelihood_model_2`, and `2` otherwise, so ties go to model 1.

### Output: one row per `(r, m)`, so `R × len(m_grid)` rows

| Column | Description |
|---|---|
| `r` | Bootstrap trial index (`0 … R-1`) |
| `m` | Sample size |
| `selected_model` | `1` or `2` |
| `is_correct` | `1` if `selected_model == correct_model` |
| `log_avg_likelihood_model_1` | Log of model 1's average likelihood over the `m` samples |
| `log_avg_likelihood_model_2` | Same for model 2 |
| `log_avg_likelihood_difference` | `model_1 − model_2`. Positive means model 1 is selected. |

---

## 2. Comparative evaluator

### Input

A CSV with a 0/1 preference column, where `1` means model 1's output was preferred. This is the output of `p3_decode_comparative_data.py`, which names the column **`model_1_won`**. Rows with a missing preference are dropped, and values other than 0/1 cause an error.

> **Important:** the evaluator's default `--preference_col` is `human_judgement`, which the decode script does **not** produce. When you use the decoded file, pass `--preference_col model_1_won`.

### Run

This script takes **positional** arguments in the order `dataset correct_model R M m_grid… output_csv`. Unlike the demonstrative script, it does **not** create the output directory, so create it first:

```bash
mkdir -p results/comparative

python Scripts/Comparative/p3_run_winrate_evaluator.py \
  path/to/decoded_comparisons.csv \
  1 \
  1000 \
  1000 \
  5 10 100 200 500 750 1000 \
  results/comparative/winrate_results.csv \
  --preference_col model_1_won \
  --random_seed 42
```

### What it computes

As in the demonstrative evaluator, each trial draws `M` preferences with replacement and evaluates each `m` on the first `m` of them:

```
win_rate_model_1 = (1/m) Σ model_1_won_i
```

The selected model is `1` if `win_rate_model_1 >= 0.5`, and `2` otherwise, so ties go to model 1.

### Output: one row per `(r, m)`

| Column | Description |
|---|---|
| `r` | Bootstrap trial index |
| `m` | Sample size |
| `selected_model` | `1` or `2` |
| `is_correct` | `1` if `selected_model == correct_model` |
| `win_rate_model_1` | Fraction of the `m` comparisons won by model 1 |
| `win_rate_model_2` | `1 − win_rate_model_1` |

To compare the two evaluators directly, use the same `R`, `M`, `m_grid`, and `--random_seed` for both runs.

---

## 3. Analysis (`Data_Analysis.ipynb`)

The notebook plots each evaluator's output against `m`. The x-axis is log-scaled. Each plot shows the median across the `R` trials, with a 2.5–97.5 percentile band. The notebook has no top-level `main`; run its cells in order and replace each `"INSERT_PATH"` with the CSV paths you produced above.

| Notebook section | Function | Reads columns | Input file |
|---|---|---|---|
| 1. Model score | `plot_log_avg_likelihood_vs_m(df, ...)` | `m`, `log_avg_likelihood_model_1`, `log_avg_likelihood_model_2` | Output of `p3_run_model_likelihood_evaluator.py` |
| 2a. One judge | `plot_win_rate_vs_m(df, ...)` | `m`, `win_rate_model_1` | Output of `p3_run_winrate_evaluator.py` |
| 2b. Several judges | `plot_win_rate_vs_m_multi([paths or dfs], labels=...)` | `m`, `win_rate_model_1` | Several `p3_run_winrate_evaluator.py` outputs, e.g. one per judge model |

Minimal usage, assuming the output paths from the commands above:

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

### How the plots read the CSVs

- **Likelihood plot (Section 1)**:
  - For each `m`, it takes the 2.5th, 50th, and 97.5th percentiles of `log_avg_likelihood_model_j` across trials.
  - The dashed vertical line marks `separation_m`: the smallest `m` from which the two models' percentile bands are disjoint for every larger `m` in the grid.
  - If no such `m` exists, the notebook prints a message and draws no line.
  - The function returns a dict mapping each model name to its percentile table, plus `separation_m`.
- **Win-rate plots (Sections 2a and 2b)**:
  - They show the same percentile summary of `win_rate_model_1`, plus the **mean** across trials as a dashed line and the 0.5 decision threshold as a dotted line.
  - They return the per-`m` summary table, with columns `lo`, `median`, `hi`, and `mean`. Section 2b returns one such table per label.
- **Accuracy (not plotted)**: the notebook does not plot accuracy. To get the evaluator's accuracy at each `m`, which you can compare across the two methods, run:
  ```python
  df.groupby("m")["is_correct"].mean()
  ```

### Saving figures

- `plot_win_rate_vs_m` and `plot_win_rate_vs_m_multi` create the `save_path` directory if it is missing. They never overwrite an existing file: they save `name_1.png`, `name_2.png`, and so on instead.
- `plot_log_avg_likelihood_vs_m` does **neither**. It overwrites an existing file, and it raises an error if the target directory does not exist. Create the directory first, or pass `save_path=None`.

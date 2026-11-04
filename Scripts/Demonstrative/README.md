

### Demonstrative Data

#### A. Demonstrative Data Generation.

1. First, we require a .csv of human_responses to the specified prompt. This can be easily done via the batch-API of enterprise LLM models. 
2. Once you acquire a .csv of human_responses, with the column to responses labeled as "human_responses", use `p2_score_model_responses.py' to obtain the model-likelihoods over the specified human-responses. 

It can be run as follows:

```bash
python p2_score_model_responses.py \
  --human_responses_path ./human_responses.csv \
  --model_1_name Qwen/Qwen2.5-1.5B-Instruct \
  --model_2_name Qwen/Qwen2.5-1.5B-Instruct \
  --model_1_prompt "Write a short story." \
  --model_2_prompt "Write an imaginative short story." \
  --output_csv_path ./scored_responses.csv
```

The input CSV must contain `r`, `m`, and `Response` columns. The output CSV contains `human_response`, `model_1_logprob`, and `model_2_logprob`; the two score columns are raw summed log probabilities. Set `HF_TOKEN` in the script if either model requires authentication.

The final demonstrative data is hence stored in the output of `p2_scores_model_responses.py', where each row specifies a:
[Text, Model 1's (log) Probability over the Text, and Model 2's (log) Probability over the Text]
where the text is a demonstrative text from the specified LLM feedback model. 

#### B. Demonstrative Data Evaluator
##### B.1. Input

The input to the demonstrative data evaluator is the CSV output of `p2_score_model_responses.py`, namely a CSV with one row per human demonstration and two columns of **summed sequence log probabilities**: `model_1_logprob` and `model_2_logprob`. This file is the output of `p2_score_model_responses.py`. Any other columns are ignored, and NaN values cause an error.

Example input: [Scripts/Demonstrative/example_outputs/s2_probabilities_with_responses.csv](Scripts/Demonstrative/example_outputs/s2_probabilities_with_responses.csv) (10,000 rows).

### B.2. Run Evaluator.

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

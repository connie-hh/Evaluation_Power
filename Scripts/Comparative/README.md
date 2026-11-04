# Comparative Evaluation

## A. Comparative data generation

### Step 1: Generate responses from each tested model

[Data_Generation/p1_generate_tested_model_responses.py](Data_Generation/p1_generate_tested_model_responses.py) samples `N_samples` responses from a Hugging Face model and writes them to a CSV with a single `response` column.

**Before running, edit the two constants at the top of the script:**

| Constant | Meaning |
|---|---|
| `PROMPT` | The prompt given to the tested model, e.g. `"Write a creative story of 10 words long."` |
| `HF_TOKEN` | Your Hugging Face token. Needed for gated models; for public models you can set it to `None`. |

Run the script once per tested model. "Model 1" and "model 2" can be two different checkpoints, or the same checkpoint with a different `PROMPT`; edit `PROMPT` between the two runs in the second case.

```bash
mkdir -p data/comparative

# Model 1  (PROMPT set for model 1)
python Scripts/Comparative/Data_Generation/p1_generate_tested_model_responses.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --N_samples 10000 \
  --output_path data/comparative/model1_responses.csv

```

| Argument | Meaning |
|---|---|
| `--model` | Hugging Face model ID to pass to vllm(required). |
| `--N_samples` | Number of responses to generate (default `15`). Generate at least as many as the `--num_comparisons` you plan to use in Step 2 (default `10000`). |
| `--output_path` | Output CSV path (required). The script does **not** create the folder, so create it first. |

Sampling settings are fixed in the script: `temperature=1.0`, `top_p=1.0`, `top_k=0` (pure ancestral sampling), `max_new_tokens=20`, and batch size 64. No random seed is set, so each run produces different responses.

### Step 2: Build the judge requests.

[Data_Generation/p2_format_comparative_data.py](Data_Generation/p2_format_comparative_data.py) pairs row *i* of model 1 with row *i* of model 2 and writes one judge request per pair, in OpenAI Batch API format. It does not compare every model 1 response with every model 2 response. For each pair, the script randomly chooses which model's response is shown first, so the judge's position bias doesn't favour one model.

**Before running, check the `QUERY` constant** at the top of the script. It is the task description the judge sees, and it is currently set to `"Write a creative story of 10 words long."`. The full judge prompt is the `JUDGE_PROMPT` constant in the same script.

```bash
python Scripts/Comparative/Data_Generation/p2_format_comparative_data.py \
  --model_1_responses path_to_model_1_responses.csv \
  --model_2_responses path_to_model_2_responses.csv\ \
  --judge_model gpt-4o-mini \
  --num_comparisons 10000 \
  --batch_requests_path data/comparative/batch_requests.jsonl \
  --response_order_path data/comparative/response_order.csv \
  --random_seed 42
```

| Argument | Meaning |
|---|---|
| `--judge_model` | OpenAI model written into each request's `body.model`. |
| `--num_comparisons` | Uses the first N rows of each file (default `10000`). Both files need at least N rows. |
| `--response_col` | Name of the response text column (default `response`). |
| `--random_seed` | Seed for the order shuffle. Set it if you need the same order on every run. |

The script writes two files and creates their folders if needed:

- **`batch_requests.jsonl`**: one `/v1/chat/completions` request per pair, with `custom_id` = `query_000000`, `query_000001`, and so on.
- **`response_order.csv`**: records which model was shown as Response 1 and which as Response 2 for each request. **Keep this file**, because Step 4 needs it to decode the judge's answers.

  | query_id | response_1_model | response_2_model | model_1_source_row | model_2_source_row |
  |---|---|---|---|---|
  | query_000000 | model_1 | model_2 | 0 | 0 |
  | query_000002 | model_2 | model_1 | 2 | 2 |

### Step 3: Submit the batch to the judge (not included in this repo)

Upload `batch_requests.jsonl` to the [OpenAI Batch API](https://platform.openai.com/docs/guides/batch). Then add the judge's answer to `response_order.csv` as a new column, **`feedback_model_preference`**, with the value `1` or `2` (the response position the judge preferred). Match each answer to its row by `custom_id` = `query_id`. Batch output is not guaranteed to come back in the same order as the requests.

Step 4 stops with an error if any row's value is not `1` or `2`. Before continuing, drop or re-query any request that failed or that the judge didn't answer with a clear 1 or 2.

### Step 4: Decode the judge's preferences

[Data_Generation/p3_decode_comparative_data.py](Data_Generation/p3_decode_comparative_data.py) uses `response_order.csv` to convert each position choice (1 or 2) into whether **model 1** won.

```bash
python Scripts/Comparative/Data_Generation/p3_decode_comparative_data.py \
  --response_order_path data/comparative/response_order_with_preferences.csv \
  --model_1_responses data/comparative/model1_responses.csv \
  --model_2_responses data/comparative/model2_responses.csv \
  --output_path data/comparative/decoded_comparisons.csv
```

| Argument | Meaning |
|---|---|
| `--preference_col` | Column holding the judge's 1/2 answer (default `feedback_model_preference`). |
| `--response_col` | Response text column in the model CSVs (default `response`). |

Pass the same model 1 and model 2 CSVs that you used in Step 2. The script prints the overall model 1 win rate and writes:

| model_1_output | model_2_output | model_1_won |
|---|---|---|
| Lost in the vast forest, she grew curious; ... | The wise old owl told the little squirrel a secret. | 0 |
| In the enchanted forest, moonbeams whispered ... | A young girl found her lost pet in the park. | 1 |

---

## B. Win-rate evaluator

[run_winrate_evaluator.py](run_winrate_evaluator.py) bootstraps model 1's win rate over a grid of sample sizes `m`. Its arguments are **positional**, in the order `dataset correct_model R M m_grid… output_csv`:

```bash
python Scripts/Comparative/run_winrate_evaluator.py \
  data/comparative/decoded_comparisons.csv \
  1 \
  1000 \
  1000 \
  5 10 100 200 500 750 1000 \
  results/comparative/winrate_results.csv \
  --random_seed 42
```

| Position / flag | Meaning |
|---|---|
| `comparative_dataset` | Output of Step 4. |
| `correct_model` | Ground-truth better model (`1` or `2`), used to compute `is_correct`. |
| `R` | Number of bootstrap trials. |
| `M` | Preferences drawn with replacement per trial. |
| `m_grid` | Sample sizes to evaluate. Each must satisfy `0 < m ≤ M`. |
| `output_csv_path` | Output CSV path. The folder is created if needed. |
| `--preference_col` | 0/1 column to read (default `model_1_won`). |
| `--random_seed` | Optional. Set it if you need the results to be reproducible. |

**Input:** any CSV that has a 0/1 preference column, where `1` means model 1 was preferred. Rows with a missing value are dropped, and other columns are ignored.

**Output:** one row per `(r, m)`, with columns `r`, `m`, `selected_model`, `is_correct`, `win_rate_model_1`, and `win_rate_model_2`. Model 1 is selected when `win_rate_model_1 >= 0.5`, so ties go to model 1. Load this file in Section 2 of `Data_Analysis.ipynb`: one file for Section 2a, or one file per judge model for Section 2b.

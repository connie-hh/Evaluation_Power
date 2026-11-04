import argparse
import json
import random
from pathlib import Path

import pandas as pd


QUERY = "Write a creative story of 10 words long."

JUDGE_PROMPT = """\
Please evaluate the following two responses to determine which one fits the query better.
The query is provided below, followed by the two responses to compare.

Query:
{query}

Response 1:
{response_1}

Response 2:
{response_2}

Choose the better response and indicate your choice by answering 1 or 2.
"""


def create_batch_requests(
    model_1_responses,
    model_2_responses,
    judge_model,
    response_col="response",
    random_seed=None,
    num_comparisons=10_000,
):
    """Create OpenAI Batch API request records and response-order metadata.

    Row i of model 1 is paired only with row i of model 2 (no cross product),
    using the first ``num_comparisons`` rows of each file.
    """
    if not QUERY.strip() or QUERY.startswith("TODO:"):
        raise ValueError("Set the QUERY constant before creating batch requests.")
    if num_comparisons <= 0:
        raise ValueError("num_comparisons must be a positive integer.")

    model_1_df = pd.read_csv(model_1_responses, nrows=num_comparisons)
    model_2_df = pd.read_csv(model_2_responses, nrows=num_comparisons)

    for model_name, responses_df in (
        ("model_1", model_1_df),
        ("model_2", model_2_df),
    ):
        if len(responses_df) < num_comparisons:
            raise ValueError(
                f"{model_name} input has only {len(responses_df)} rows; "
                f"{num_comparisons} are needed."
            )

    for model_name, responses_df in (
        ("model_1", model_1_df),
        ("model_2", model_2_df),
    ):
        if response_col not in responses_df.columns:
            raise ValueError(
                f"{model_name} input is missing response column "
                f"{response_col!r}."
            )

    if len(model_1_df) != len(model_2_df):
        raise ValueError(
            "The two response datasets must have the same number of rows "
            "so responses can be paired."
        )

    if model_1_df[response_col].isna().any():
        raise ValueError("model_1 responses contain empty values.")
    if model_2_df[response_col].isna().any():
        raise ValueError("model_2 responses contain empty values.")

    rng = random.Random(random_seed)
    requests = []
    ordering = []

    for row_index, (response_1_model, response_2_model) in enumerate(
        zip(
            model_1_df[response_col].astype(str),
            model_2_df[response_col].astype(str),
        )
    ):
        if rng.choice((False, True)):
            response_1, response_2 = response_2_model, response_1_model
            response_1_source = "model_2"
            response_2_source = "model_1"
        else:
            response_1, response_2 = response_1_model, response_2_model
            response_1_source = "model_1"
            response_2_source = "model_2"

        query_id = f"query_{row_index:06d}"
        prompt = JUDGE_PROMPT.format(
            query=QUERY,
            response_1=response_1,
            response_2=response_2,
        )
        requests.append(
            {
                "custom_id": query_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": judge_model,
                    "messages": [{"role": "user", "content": prompt}],
                },
            }
        )
        ordering.append(
            {
                "query_id": query_id,
                "response_1_model": response_1_source,
                "response_2_model": response_2_source,
                "model_1_source_row": row_index,
                "model_2_source_row": row_index,
            }
        )

    return requests, pd.DataFrame(ordering)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Create OpenAI Batch API requests comparing paired model responses."
        )
    )
    parser.add_argument("--model_1_responses", required=True)
    parser.add_argument("--model_2_responses", required=True)
    parser.add_argument("--judge_model", required=True)
    parser.add_argument(
        "--batch_requests_path",
        required=True,
        help="Output JSONL path for requests to upload to the OpenAI Batch API.",
    )
    parser.add_argument(
        "--response_order_path",
        required=True,
        help="Output CSV path recording which model was shown as response 1 or 2.",
    )
    parser.add_argument(
        "--response_col",
        default="response",
        help="Response text column in both input CSVs (default: response).",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=None,
        help="Optional seed for reproducible response ordering.",
    )
    parser.add_argument(
        "--num_comparisons",
        type=int,
        default=10_000,
        help=(
            "Number of row-wise pairs to compare: row i of model 1 vs row i "
            "of model 2, for the first N rows (default: 10000)."
        ),
    )
    args = parser.parse_args()

    requests, response_order = create_batch_requests(
        model_1_responses=args.model_1_responses,
        model_2_responses=args.model_2_responses,
        judge_model=args.judge_model,
        response_col=args.response_col,
        random_seed=args.random_seed,
        num_comparisons=args.num_comparisons,
    )

    batch_path = Path(args.batch_requests_path)
    order_path = Path(args.response_order_path)
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    order_path.parent.mkdir(parents=True, exist_ok=True)

    with batch_path.open("w", encoding="utf-8") as batch_file:
        for request in requests:
            batch_file.write(json.dumps(request, ensure_ascii=False) + "\n")

    response_order.to_csv(order_path, index=False)
    print(f"Wrote {len(requests)} batch requests to {batch_path}")
    print(f"Wrote response ordering metadata to {order_path}")

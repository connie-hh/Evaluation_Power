import argparse
from pathlib import Path

import pandas as pd


REQUIRED_ORDER_COLS = [
    "query_id",
    "response_1_model",
    "response_2_model",
    "model_1_source_row",
    "model_2_source_row",
]


def decode_comparative_data(
    response_order,
    model_1_responses,
    model_2_responses,
    preference_col="feedback_model_preference",
    response_col="response",
):
    """Map 1/2 position preferences back to model 1 / model 2.

    Returns a DataFrame with columns model_1_output, model_2_output and
    model_1_won (1 if model 1's response was preferred, else 0).
    """
    order_df = pd.read_csv(response_order)

    missing = [c for c in REQUIRED_ORDER_COLS + [preference_col] if c not in order_df.columns]
    if missing:
        raise ValueError(f"response_order input is missing columns: {missing}")

    preferences = pd.to_numeric(order_df[preference_col], errors="coerce")
    invalid = ~preferences.isin([1, 2])
    if invalid.any():
        bad = order_df.loc[invalid, ["query_id", preference_col]].head()
        raise ValueError(
            f"{invalid.sum()} rows have a {preference_col!r} value that is not 1 or 2, "
            f"e.g.:\n{bad.to_string(index=False)}"
        )
    preferences = preferences.astype(int)

    for col in ("response_1_model", "response_2_model"):
        bad = ~order_df[col].isin(["model_1", "model_2"])
        if bad.any():
            raise ValueError(f"{col} contains values other than model_1/model_2.")
    if (order_df["response_1_model"] == order_df["response_2_model"]).any():
        raise ValueError("Some rows show the same model as both response 1 and 2.")

    # Only read as many rows as the ordering file references.
    n_rows = int(max(order_df["model_1_source_row"].max(), order_df["model_2_source_row"].max())) + 1
    model_1_df = pd.read_csv(model_1_responses, nrows=n_rows)
    model_2_df = pd.read_csv(model_2_responses, nrows=n_rows)
    for name, df in (("model_1", model_1_df), ("model_2", model_2_df)):
        if response_col not in df.columns:
            raise ValueError(f"{name} input is missing response column {response_col!r}.")
        if len(df) < n_rows:
            raise ValueError(f"{name} input has only {len(df)} rows; {n_rows} are needed.")

    # Which model sat in the preferred position?
    preferred_model = order_df["response_1_model"].where(
        preferences == 1, order_df["response_2_model"]
    )

    return pd.DataFrame(
        {
            "model_1_output": model_1_df[response_col]
            .iloc[order_df["model_1_source_row"]]
            .to_numpy(),
            "model_2_output": model_2_df[response_col]
            .iloc[order_df["model_2_source_row"]]
            .to_numpy(),
            "model_1_won": (preferred_model == "model_1").astype(int).to_numpy(),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Decode position-based judge preferences (1/2) into whether model 1 won."
        )
    )
    parser.add_argument(
        "--response_order_path",
        required=True,
        help="response_order.csv from p2, with an added preference column.",
    )
    parser.add_argument("--model_1_responses", required=True)
    parser.add_argument("--model_2_responses", required=True)
    parser.add_argument("--output_path", required=True, help="Output CSV path.")
    parser.add_argument(
        "--preference_col",
        default="feedback_model_preference",
        help="Column holding 1/2 for the preferred response position.",
    )
    parser.add_argument(
        "--response_col",
        default="response",
        help="Response text column in both model CSVs (default: response).",
    )
    args = parser.parse_args()

    decoded = decode_comparative_data(
        response_order=args.response_order_path,
        model_1_responses=args.model_1_responses,
        model_2_responses=args.model_2_responses,
        preference_col=args.preference_col,
        response_col=args.response_col,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    decoded.to_csv(output_path, index=False)
    print(f"Wrote {len(decoded)} decoded comparisons to {output_path}")
    print(f"Model 1 win rate: {decoded['model_1_won'].mean():.3f}")

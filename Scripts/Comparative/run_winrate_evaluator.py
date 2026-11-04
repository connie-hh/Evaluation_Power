
import os
import pandas as pd
import numpy as np
import argparse

def run_winrate_grid_experiment_bootstrap(
    comparative_dataset,
    correct_model,
    R,
    M,
    m_grid,
    preference_col="model_1_won",
    random_seed=None,
):
    """Evaluate win rates using bootstrap samples drawn with replacement."""

    if correct_model not in [1, 2]:
        raise ValueError("correct_model must be either 1 or 2.")
    if R <= 0 or M <= 0:
        raise ValueError("R and M must be positive.")

    if isinstance(comparative_dataset, str):
        df = pd.read_csv(comparative_dataset)
    elif isinstance(comparative_dataset, pd.DataFrame):
        df = comparative_dataset.copy()
    else:
        raise TypeError(
            "comparative_dataset must be a CSV path or pandas DataFrame."
        )

    if preference_col not in df.columns:
        raise ValueError(f"Missing preference column: {preference_col}")

    preferences = pd.to_numeric(df[preference_col], errors="coerce")
    preferences = preferences.dropna().to_numpy(dtype=float)

    if len(preferences) == 0:
        raise ValueError("No valid preferences found.")
    if not np.isin(preferences, [0, 1]).all():
        raise ValueError(f"{preference_col} must contain only 0/1 values.")

    m_grid = sorted(m_grid)
    if not m_grid or any(n <= 0 or n > M for n in m_grid):
        raise ValueError("m_grid values must be positive and <= M.")

    rng = np.random.default_rng(random_seed)
    results = []

    for r in range(R):
        # Draw M preferences with replacement; use prefixes for each sample size.
        draw = rng.choice(preferences, size=M, replace=True)
        cumulative_model1_wins = np.cumsum(draw)

        for n in m_grid:
            win_rate_model_1 = cumulative_model1_wins[n - 1] / n
            selected_model = 1 if win_rate_model_1 >= 0.5 else 2

            results.append(
                {
                    "r": r,
                    "m": n,
                    "selected_model": selected_model,
                    "is_correct": int(selected_model == correct_model),
                    "win_rate_model_1": win_rate_model_1,
                    "win_rate_model_2": 1 - win_rate_model_1,
                }
            )

    result_df = pd.DataFrame(results)

    return result_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("comparative_dataset", type=str, help="Path to the comparative dataset CSV file.")
    parser.add_argument("correct_model", type=int, choices=[1, 2], help="The correct model (1 or 2).")
    parser.add_argument("R", type=int, help="Number of bootstrap repetitions.")
    parser.add_argument("M", type=int, help="Number of preferences to draw in each repetition.")
    parser.add_argument("m_grid", type=int, nargs="+", help="Grid of sample sizes to evaluate.")
    parser.add_argument("output_csv_path", type=str, help="Path to save the output CSV file.")
    parser.add_argument("--preference_col", type=str, default="model_1_won", help="0/1 preference column (1 = model 1 preferred). Defaults to the column written by p3_decode_comparative_data.py.")
    parser.add_argument("--random_seed", type=int, default=None, help="Random seed for reproducibility.")

    args = parser.parse_args()

    result_df = run_winrate_grid_experiment_bootstrap(
        comparative_dataset=args.comparative_dataset,
        correct_model=args.correct_model,
        R=args.R,
        M=args.M,
        m_grid=args.m_grid,
        preference_col=args.preference_col,
        random_seed=args.random_seed,
    )

    output_dir = os.path.dirname(os.path.abspath(args.output_csv_path))
    os.makedirs(output_dir, exist_ok=True)
    result_df.to_csv(args.output_csv_path, index=False)
    print(f"Saved evaluator results to:\n{args.output_csv_path}")

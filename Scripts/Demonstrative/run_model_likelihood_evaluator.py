import os
import numpy as np
import pandas as pd


def run_average_likelihood_grid_experiment_bootstrap(
    generative_data,
    correct_model,
    R,
    M,
    m_grid,
    random_seed=None,
):
    """
    Numerically stable bootstrap version of the
    empirical average-likelihood evaluator.

    The theoretical evaluator we consider is:

        B_hat_m(model)
            = (1/m) * sum_i model(t_i).

    Expected columns:
        model_1_logprob
        model_2_logprob

    Assumption:
        model_j_logprob is the SEQUENCE log probability

            log m_j(t)

        for the entire response t, i.e. normally the SUM of
        token-level log probabilities, not their mean.
    """

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    if correct_model not in [1, 2]:
        raise ValueError(
            "correct_model must be either 1 or 2."
        )

    if isinstance(generative_data, str):
        df = pd.read_csv(generative_data)

    elif isinstance(generative_data, pd.DataFrame):
        df = generative_data.copy()

    else:
        raise TypeError(
            "generative_data must be either a CSV path "
            "or a pandas DataFrame."
        )

    required = {
        "model_1_logprob",
        "model_2_logprob",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"generative_data is missing columns: {missing}"
        )

    # --------------------------------------------------------
    # Validate m grid
    # --------------------------------------------------------

    m_grid = sorted(m_grid)

    if any(m <= 0 for m in m_grid):
        raise ValueError(
            "Every value in m_grid must be positive."
        )

    if any(m > M for m in m_grid):
        raise ValueError(
            f"Every value in m_grid must be <= M={M}."
        )

    # --------------------------------------------------------
    # Extract raw sequence log probabilities
    # --------------------------------------------------------

    logp1_pool = (
        df["model_1_logprob"]
        .to_numpy(dtype=np.float64)
    )

    logp2_pool = (
        df["model_2_logprob"]
        .to_numpy(dtype=np.float64)
    )

    n_pool = len(df)

    if n_pool == 0:
        raise ValueError(
            "generative_data contains no rows."
        )

    # NaNs would make the evaluation invalid.
    if np.isnan(logp1_pool).any():
        raise ValueError(
            "model_1_logprob contains NaN values."
        )

    if np.isnan(logp2_pool).any():
        raise ValueError(
            "model_2_logprob contains NaN values."
        )

    rng = np.random.default_rng(
        random_seed
    )

    results = []

    # --------------------------------------------------------
    # Bootstrap trials
    # --------------------------------------------------------

    for r in range(R):

        # Draw ONE bootstrap sample of size M.
        # All smaller m values use nested prefixes.
        idx = rng.integers(
            0,
            n_pool,
            size=M,
        )

        logp1_draw = logp1_pool[idx]
        logp2_draw = logp2_pool[idx]

        # ----------------------------------------------------
        # Cumulative log-sum-exp
        #
        # cumulative_logsumexp_1[k]
        #
        #   = log(
        #       exp(logp1_draw[0])
        #       + ...
        #       + exp(logp1_draw[k])
        #     )
        #
        # This avoids ever explicitly computing tiny
        # probabilities.
        # ----------------------------------------------------

        cumulative_logsumexp_1 = (
            np.logaddexp.accumulate(
                logp1_draw
            )
        )

        cumulative_logsumexp_2 = (
            np.logaddexp.accumulate(
                logp2_draw
            )
        )

        # ----------------------------------------------------
        # Evaluate every sample size
        # ----------------------------------------------------

        for m in m_grid:

            # log of average likelihood:
            #
            # log(
            #   (1/m) * sum_i m_j(t_i)
            # )
            #
            # = logsumexp(log probs) - log(m)

            log_avg_likelihood_model_1 = (
                cumulative_logsumexp_1[m - 1]
                - np.log(m)
            )

            log_avg_likelihood_model_2 = (
                cumulative_logsumexp_2[m - 1]
                - np.log(m)
            )

            # Because log is monotone, this produces
            # exactly the same ordering as comparing
            # average likelihoods themselves.
            if (
                log_avg_likelihood_model_1
                >= log_avg_likelihood_model_2
            ):
                selected_model = 1

            else:
                selected_model = 2

            is_correct = int(
                selected_model
                == correct_model
            )

            results.append(
                {
                    "r": r,
                    "m": m,
                    "selected_model": selected_model,
                    "is_correct": is_correct,

                    # Stable scores used for selection
                    "log_avg_likelihood_model_1":
                        log_avg_likelihood_model_1,

                    "log_avg_likelihood_model_2":
                        log_avg_likelihood_model_2,

                    # Useful diagnostic:
                    # positive means model 1 wins
                    "log_avg_likelihood_difference":
                        (
                            log_avg_likelihood_model_1
                            - log_avg_likelihood_model_2
                        ),
                }
            )

    return pd.DataFrame(results)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--generative_data",
        type=str,
        required=True,
        help="Path to a CSV containing model_1_logprob and model_2_logprob.",
    )
    parser.add_argument(
        "--correct_model",
        type=str,
        required=True,
        choices=["1", "2"],
    )
    parser.add_argument(
        "--R",
        type=int,
        required=True,
        help="Number of bootstrap trials.",
    )
    parser.add_argument(
        "--M",
        type=int,
        required=True,
        help="Bootstrap sample size.",
    )
    parser.add_argument(
        "--m_grid",
        type=int,
        nargs="+",
        required=True,
        help="One or more sample sizes to evaluate, each no greater than M.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Filepath for the output CSV.",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=None,
        help="Optional seed for reproducible bootstrap sampling.",
    )
    args = parser.parse_args()

    result_df = run_average_likelihood_grid_experiment_bootstrap(
        generative_data=args.generative_data,
        correct_model=int(args.correct_model),
        R=args.R,
        M=args.M,
        m_grid=args.m_grid,
        random_seed=args.random_seed,
    )
    output_dir = os.path.dirname(os.path.abspath(args.output_path))
    os.makedirs(output_dir, exist_ok=True)
    result_df.to_csv(args.output_path, index=False)
    print(f"Saved evaluator results to:\n{args.output_path}")
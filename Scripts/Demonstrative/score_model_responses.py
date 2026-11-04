import torch
import numpy as np
import pandas as pd
import gc
import torch

import argparse
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModelForCausalLM

HF_TOKEN=""

@torch.inference_mode()
def score_dataframe_under_model(
    responses_df,
    model,
    tokenizer,
    prompt,
    model_label="model_1",
    batch_size=64,
):
    """
    Score all observed responses under one model.

    Input columns:
        r, m, response

    Returns:
        r
        m
        <model_label>_logprob
    """

    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    device = model.get_input_embeddings().weight.device

    prompt_messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    rows = []

    all_responses = (
        responses_df
        .sort_values(["r", "m"])
        .reset_index(drop=True)
    )

    N = len(all_responses)

    for start in range(0, N, batch_size):
        print(f'b.{start}', flush=True)
        end = min(
            start + batch_size,
            N,
        )

        batch_df = all_responses.iloc[start:end]

        batch_responses = (
            batch_df["Response"]
            .astype(str)
            .tolist()
        )

        # ----------------------------------------------------
        # Build prompt-only text once
        # ----------------------------------------------------

        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]

        prompt_len = len(prompt_ids)

        # ----------------------------------------------------
        # Build full prompt + response strings
        # ----------------------------------------------------

        full_texts = []

        for response in batch_responses:

            full_messages = prompt_messages + [
                {
                    "role": "assistant",
                    "content": response,
                }
            ]

            full_text = tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            full_texts.append(full_text)

        # ----------------------------------------------------
        # Tokenize as one batch
        # ----------------------------------------------------

        encoded = tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        )

        input_ids = encoded[
            "input_ids"
        ].to(device)

        attention_mask = encoded[
            "attention_mask"
        ].to(device)

        # ----------------------------------------------------
        # ONE forward pass for entire batch
        # ----------------------------------------------------

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        logits = outputs.logits

        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]

        log_probs = F.log_softmax(
            shift_logits.float(),
            dim=-1,
        )

        observed_logprobs = log_probs.gather(
            dim=-1,
            index=shift_labels.unsqueeze(-1),
        ).squeeze(-1)

        # ----------------------------------------------------
        # Pull out likelihood for each response
        # ----------------------------------------------------


        for b in range(len(batch_df)):

            row = batch_df.iloc[b]

            full_len = int(
                attention_mask[b]
                .sum()
                .item()
            )

            response_logprobs = observed_logprobs[
                b,
                prompt_len - 1:
                full_len - 1,
            ]

            total_logprob = float(
                response_logprobs
                .sum()
                .item()
            )

            rows.append(
                {
                    "r": int(row["r"]),
                    "m": int(row["m"]),
                    f"{model_label}_logprob":
                        total_logprob,
                }
            )

        if start % (batch_size * 100) == 0:
            print(
                f"Scored {end}/{N} ."
            )

    return pd.DataFrame(rows)

if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--human_responses_path", 
        type=str, 
        required=True)

    parser.add_argument(
        "--model_1_name", 
        type=str, 
        required=True)
    parser.add_argument(
        "--model_2_name", 
        type=str, 
        required=True)

    parser.add_argument(
            "--model_1_prompt", 
            type=str, 
            required=True)
    parser.add_argument(
            "--model_2_prompt", 
            type=str, 
            required=True)

    parser.add_argument(
        "--output_csv_path", 
        type=str, 
        required=True)
    
    args = parser.parse_args()

    model_1_prompt, model_2_prompt = args.model_1_prompt, args.model_2_prompt
    human_responses = pd.read_csv(args.human_responses_path)


    print('Loading Model 1', flush=True)
    model_1_name = args.model_1_name
    tokenizer_1 = AutoTokenizer.from_pretrained(model_1_name, token=HF_TOKEN)
    model_1 = AutoModelForCausalLM.from_pretrained(
            model_1_name,
            torch_dtype="auto",
            device_map="auto",
            token=HF_TOKEN
        )

    model_1.eval()

    print("Loaded first model.")

    # Score the model
    print('Scoring model_1')
    scored_df_model_1 = score_dataframe_under_model(
        human_responses,
        model_1,
        tokenizer_1,
        model_1_prompt,
        model_label="model_1",
    )

    model_2_name = args.model_2_name

    if model_2_name == model_1_name:
        print('Loading Model 2', flush=True)
        
        tokenizer_2 = tokenizer_1
        model_2 = model_1
    else:
        del model_1
        del tokenizer_1

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print('Loading Model 2', flush=True)
        tokenizer_2 = AutoTokenizer.from_pretrained(model_2_name, token=HF_TOKEN)
        model_2 = AutoModelForCausalLM.from_pretrained(
                model_2_name,
                torch_dtype="auto",
                device_map="auto",
                token=HF_TOKEN
            )

    model_2.eval()

    scored_df_model_2 = score_dataframe_under_model(
            human_responses,
            model_2,
            tokenizer_2,
            model_2_prompt,
            model_label="model_2",
        )

    sorted_responses = (
        human_responses
        .sort_values(["r", "m"])
        .reset_index(drop=True)
    )
    combined_df = pd.DataFrame(
        {
            "human_response": sorted_responses["Response"],
            "model_1_logprob": scored_df_model_1[
                "model_1_logprob"
            ].to_numpy(),
            "model_2_logprob": scored_df_model_2[
                "model_2_logprob"
            ].to_numpy(),
        }
    )
    combined_df.to_csv(args.output_csv_path, index=False)

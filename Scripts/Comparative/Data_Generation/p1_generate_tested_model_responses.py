import argparse
import gc

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HF_TOKEN = "insert_here"

PROMPT = "insert_here"


def generate_responses(
    model,
    tokenizer,
    prompt,
    num_responses,
    max_new_tokens=20,
    batch_size=64,
):
    """Generate responses and return a one-column DataFrame."""
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_text = prompt

    device = model.get_input_embeddings().weight.device
    responses = []

    while len(responses) < num_responses:
        current_batch_size = min(batch_size, num_responses - len(responses))
        inputs = tokenizer(
            [prompt_text] * current_batch_size,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        input_length = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_ids = outputs[:, input_length:]
        responses.extend(
            response.strip()
            for response in tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
            )
        )

    return pd.DataFrame({"response": responses})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--N_samples",
        type=int,
        default=15,
        help="Total number of responses to generate per model",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="First model to generate responses for"
    )

    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        #default = f"model_responses_{args.model.replace('/', '_')}_responses_N_{args.N_samples}.csv",
        help="Path to save the generated responses"
    )

    args = parser.parse_args()
    if args.N_samples < 0:
        parser.error("--N_samples must be non-negative")


    model_name = args.model
    print(f"Tokenizer loading for {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)
    print("tokenizer loaded", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        token=HF_TOKEN,
    )
    print(f"{model_name} loaded", flush=True)

    print(f"generating responses for {model_name}", flush=True)
    response_df = generate_responses(
        model,
        tokenizer,
        PROMPT,
        args.N_samples,
        max_new_tokens=20,
        batch_size=64,
    )

    output_path = args.output_path
    response_df.to_csv(output_path, index=False)
    print(f"responses for {model_name} saved to {output_path}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("Done generating responses.", flush=True)

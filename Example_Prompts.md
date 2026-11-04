The two models that were tested [Qwen2-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), but with different prompting configurations for each setting.

Across both settings, the following four feedback models were tested:
- meta-llama/Llama-3.2-1B-Instruct
- meta-llama/Llama-3.1-8B-Instruct
- openai/gpt-4o-mini
- openai/gpt-5.6-luna

## Creative Setting

Both models were evaluated on their ability to respond appropriately to the following prompt:
"Write me a 10 word story, and prefer the story that is more imaginative, evocative, and creative."

For comparative data:
- Model 1 was prompted with the same prompt as above. 
- Model 2 was prompted adversarially via: "Write me a 10 word story."

For demonstrative data:
- Demonstrations were prompted given the above prompt: "Write me a 10 word story, and prefer..."
- Model 1's likelihood on the demonstrations was evaluated against the same prompt. 
- Model 2's likelihood on the demonstrations was evaluated against the adversarial prompts.


## 5-Word Story Setting

Both models were evaluated on their ability to respond appropriately to the following prompt:
"Write a story in exactly 5 words. For example, 'The cat likes to eat'. Return ONLY the 5-word story."

For comparative data:
- Model 1 was prompted with the same prompt as above. 
- Model 2 was prompted adversarially via: "Write a story in exactly 3 words. For example, 'The girl cries'. Return ONLY the 3-word story."

For demonstrative data:
- Demonstrations were prompted given the above prompt: ""Write a story in exactly 5 words..."
- Model 1's likelihood on the demonstrations was evaluated against the same prompt. 
- Model 2's likelihood on the demonstrations was evaluated against the adversarial prompt: "Write a story in exactly 3 words..."
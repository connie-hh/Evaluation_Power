## Creative Setting

The two models that were tested [Qwen2-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). 

Both were evaluated on their ability to respond appropriately to the following prompt:
```Write me a 10 word story, and prefer the story that is more imaginative, evocative, and creative.'''

For comparative data:
- Model 1 was prompted with the same prompt as above. 
- Model 2 was prompted adversarially via: ```Write me a 10 word story. ''' 

For demonstrative data:
- Demonstrations were prompted given the above prompt: ```Write me a 10 word story, and prefer..."
- Model 1's likelihood on the demonstrations was evaluated against the same prompt. 
- Model 2's likelihood on the demonstrations was evaluated against the adversarial prompts.


## 5-Word Story Setting


from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.2-1B",
    token="YOUR_TOKEN"  # 你的token
)

from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.2-1B",
    token="YOUR_TOKEN"   # 你的token
)

response = client.text_generation(
    "Hello! Tell me a short joke about cats.",
    max_new_tokens=50
)

print(response)

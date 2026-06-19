from huggingface_hub import snapshot_download


MODELS = (
    "Hello-SimpleAI/chatgpt-detector-roberta",
    "openai-community/roberta-base-openai-detector",
)


for model_name in MODELS:
    print(f"Downloading {model_name}...")
    snapshot_download(model_name)

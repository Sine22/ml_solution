from huggingface_hub import snapshot_download


MODELS = (
    "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
)


for model_name in MODELS:
    print(f"Downloading {model_name}...")
    snapshot_download(
        model_name,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    )

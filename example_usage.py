from micro_gpt import train, generate, WordTokenizer

# 1️⃣ Load your custom text (can be from a file or list)
texts = [
    "The stock market is recovering today.",
    "Apple shares rose after strong quarterly earnings.",
    "Investors are watching inflation data closely.",
    "The Federal Reserve is expected to maintain interest rates.",
    "Energy stocks led the market higher on Monday."
]

# 2️⃣ Train model
trained_model, tokenizer = train(
    texts,
    epochs=50,          # fewer for testing
    d_model=256,        # model size
    n_heads=8,
    n_layers=2,
    d_ff=512,
    block_size=20
)

# 3️⃣ Generate sample text
print("\n--- Generated Text ---\n")
print(generate(trained_model, tokenizer, start_str="the stock market", max_new_tokens=50))

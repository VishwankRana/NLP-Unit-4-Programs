# PROGRAM 4: RoBERTa - Sentiment Analysis using Hugging Face


from transformers import pipeline

print("Loading RoBERTa model...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

test_sentences = [
    "I love this product, it works great!",
    "The service was terrible and I am very disappointed.",
    "The weather is nice today.",
    "I cannot believe how bad this is!"
]

label_map = {"positive": "POSITIVE", "neutral": "NEUTRAL", "negative": "NEGATIVE"}

print("\n--- RoBERTa Predictions ---")
print(f"{'Input':<50} {'Label':<12} {'Score':<8}")
print("-" * 75)
for sentence in test_sentences:
    result = sentiment_pipeline(sentence)[0]
    label = label_map.get(result['label'].lower(), result['label'].upper())
    print(f"{sentence[:48]:<50} {label:<12} {result['score']:.4f}")
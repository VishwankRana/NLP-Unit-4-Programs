# PROGRAM 3: BERT - Text Classification using Hugging Face

from transformers import pipeline

print("Loading BERT model (bert-base-uncased fine-tuned)...")
classifier = pipeline(
    "text-classification",
    model="textattack/bert-base-uncased-imdb",
    tokenizer="textattack/bert-base-uncased-imdb"
)

test_sentences = [
    "I love this product, it works great!",
    "This is the worst experience I have ever had.",
    "The food was okay, nothing special.",
    "Absolutely brilliant performance by the entire cast!"
]

print("\n--- BERT Predictions ---")
print(f"{'Input':<50} {'Label':<12} {'Score':<8}")
print("-" * 75)
for sentence in test_sentences:
    result = classifier(sentence)[0]
    label = "POSITIVE" if result['label'] == 'LABEL_1' else "NEGATIVE"
    print(f"{sentence[:48]:<50} {label:<12} {result['score']:.4f}")
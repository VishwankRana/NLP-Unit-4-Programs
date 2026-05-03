# PROGRAM 2: LSTM - Sentiment Analysis

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

sentences = [
    "This movie was absolutely fantastic", "I loved every moment of it",
    "Great film highly recommend", "Amazing acting and storyline",
    "The best movie I have ever seen", "Brilliant and entertaining",
    "This was a terrible movie", "I hated it completely boring",
    "Worst film ever waste of time", "Awful acting bad storyline",
    "I did not enjoy this at all", "Disappointing and dull"
]
labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

tokenizer = Tokenizer(num_words=500, oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)
sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, maxlen=10, padding='post', truncating='post')

X = np.array(padded)
y = np.array(labels)

model = Sequential([
    Embedding(500, 16, input_length=10),
    LSTM(32),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

history = model.fit(X, y, epochs=50, verbose=0)
print(f"\nFinal Training Accuracy: {history.history['accuracy'][-1]:.4f}")

def predict_sentiment(text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=10, padding='post')
    score = model.predict(pad, verbose=0)[0][0]
    label = "Positive" if score >= 0.5 else "Negative"
    return label, score

test_sentences = [
    "This movie was absolutely fantastic",
    "Worst film ever waste of time"
]
print("\n--- Predictions ---")
for s in test_sentences:
    label, score = predict_sentiment(s)
    print(f"Input   : '{s}'")
    print(f"Output  : {label} ({score:.4f})\n")
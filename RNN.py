# PROGRAM 1 : RNN - Word-level Text Generation

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Embedding
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.text import Tokenizer

# --- Corpus ---
text = """
the weather today is sunny and warm
the weather tomorrow will be cloudy
it is raining heavily outside today
the sun is shining bright in the sky
cold winds are blowing from the north
the temperature is rising in summer
winter brings snow and cold weather
spring flowers bloom in warm weather
the sky is clear and blue today
storms bring thunder in the evening
warm sunny days are good for activities
the clouds are moving fast in the sky
today the wind is blowing very strongly
the morning is cold and the evening is warm
rain is falling softly in the garden
the sun rises early in the summer morning
clouds cover the sky in the afternoon
the weather is pleasant in the spring
snow falls gently during winter nights
the breeze is cool and refreshing today
""".lower().strip()

# --- Tokenization ---
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
sequences = tokenizer.texts_to_sequences([text])[0]

vocab_size = len(tokenizer.word_index) + 1
word2idx = tokenizer.word_index
idx2word = {v: k for k, v in word2idx.items()}

print(f"Vocabulary size  : {vocab_size}")
print(f"Total tokens     : {len(sequences)}")

# --- Prepare Training Data ---
seq_len = 5
X, y = [], []

for i in range(len(sequences) - seq_len):
    X.append(sequences[i:i+seq_len])
    y.append(sequences[i+seq_len])

X = np.array(X)
y = to_categorical(np.array(y), num_classes=vocab_size)

print(f"Training samples : {len(X)}\n")

# --- Build Model ---
model = Sequential([
    Embedding(vocab_size, 32, input_length=seq_len),
    SimpleRNN(64, activation='tanh'),
    Dense(64, activation='relu'),
    Dense(vocab_size, activation='softmax')
])

model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.summary()

# --- Train ---
history = model.fit(X, y, epochs=300, batch_size=16, verbose=0)

print("\nTraining Progress:")
for ep in [100, 200, 300]:
    print(f"Epoch {ep} — Loss: {history.history['loss'][ep-1]:.4f} | Accuracy: {history.history['accuracy'][ep-1]:.4f}")

print(f"\nFinal Accuracy: {history.history['accuracy'][-1]:.4f}")

# --- Text Generator ---
def generate_text(seed_words, num_words=8, temperature=0.5):
    result = seed_words.lower().split()

    for _ in range(num_words):
        chunk = result[-seq_len:]

        while len(chunk) < seq_len:
            chunk = ['the'] + chunk

        x = np.array([[word2idx.get(w, 1) for w in chunk]])

        pred = model.predict(x, verbose=0)[0]

        # Temperature sampling
        pred = np.log(pred + 1e-10) / temperature
        pred = np.exp(pred) / np.sum(np.exp(pred))

        next_idx = np.random.choice(len(pred), p=pred)
        next_word = idx2word.get(next_idx, 'the')

        result.append(next_word)

    return ' '.join(result)

# TEST CASES

test_cases = [
    ("the weather is", 0.3),
    ("today the weather", 0.5),
    ("the sky is", 0.4),
    ("it is very", 0.6),
    ("the sun rises", 0.3),
    ("rain is falling", 0.5),
    ("cold winds are blowing", 0.3),
    ("the temperature is", 0.4),
    ("snow falls", 0.3),
    ("the morning is", 0.5),
]

print("        RNN WORD-LEVEL TEXT GENERATION RESULTS")

for seed, temp in test_cases:
    out = generate_text(seed, num_words=7, temperature=temp)
    print(f"\nTemp : {temp}")
    print(f"Input : '{seed}'")
    print(f"Output: '{out}'")

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re

# -----------------------------
# Load and preprocess dataset
# -----------------------------
with open("shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

text = text.lower()
text = re.sub(r'[^a-zA-Z\s]', '', text)

# -----------------------------
# Recreate tokenizer
# -----------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1

# -----------------------------
# Calculate max sequence length
# -----------------------------
input_sequences = []

for line in text.split("\n"):
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        input_sequences.append(token_list[:i + 1])

max_sequence_len = max(
    [len(seq) for seq in input_sequences]
)

# -----------------------------
# Load trained model
# -----------------------------
model = load_model("model.h5")

print("Model loaded successfully!")

# -----------------------------
# Text generation function
# -----------------------------
def generate_text(seed_text, next_words=20):

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences(
            [seed_text]
        )[0]

        token_list = pad_sequences(
            [token_list],
            maxlen=max_sequence_len - 1,
            padding='pre'
        )

        preds = model.predict(token_list, verbose=0)[0]

        temperature = 0.8

        preds = np.log(preds + 1e-10) / temperature
        exp_preds = np.exp(preds)
        preds = exp_preds / np.sum(exp_preds)

        predicted = np.random.choice(
            len(preds),
            p=preds
        )

        output_word = ""

        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break

        seed_text += " " + output_word

    return seed_text

# -----------------------------
# Test examples
# -----------------------------
print("\nGenerated Text:\n")

print(generate_text("the king", 20))
print()

print(generate_text("to be", 20))
print()

print(generate_text("love is", 20))
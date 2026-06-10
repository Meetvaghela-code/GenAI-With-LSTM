#Step 1: Import Libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
import re

#Step 2: Load Dataset (i downloaded the dataset from https://www.gutenberg.org/ebooks/100 and saved it as shakespeare.txt)
with open("shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()
# print(text[:500])

#Step 3: Preprocessing
# Convert all text to lowercase.
# Remove punctuation, numbers and special characters.

text = text.lower()
text = re.sub(r'[^a-zA-Z\s]', '', text)
# print(text[:500])

#Step 4: Tokenization and Sequence Creation
# Convert words into numerical IDs.
#
# Example:
# king -> 25
# queen -> 102
tokenizer = Tokenizer()

tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1
# print("Vocabulary Size:", total_words)

#Step 5: Create Sequences

# Create n-gram sequences for next-word prediction.
#
# Example:
# "to be or not to be"
#
# Generated sequences:
# [to, be]
# [to, be, or]
# [to, be, or, not]
# ...

input_sequences = []

for line in text.split("\n"):

    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# print("Total sequences:", len(input_sequences))

#Step 6: Padding

# Use first 200,000 sequences to reduce training time.
#
# Pad sequences so that all have the same length.

input_sequences = input_sequences[:200000]
max_sequence_len = max(
    [len(seq) for seq in input_sequences]
)

input_sequences = np.array(
    pad_sequences(
        input_sequences,
        maxlen=max_sequence_len,
        padding='pre'
    )
)

#Step 7: Create X and y
# X = Input sequence
# y = Next word to predict
#
# Example:
# Input : [to, be, or]
# Output: not

X = input_sequences[:, :-1]
y = input_sequences[:, -1]
y = y.astype(np.int32)

# print(X.shape)
# print(y.shape)



#Step 8: Train Validation Split
# Split data into:
# 80% Training Data
# 20% Validation Data

from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# print("Training set size:", X_train.shape[0])
# print("Validation set size:", X_val.shape[0])

print(y_train.shape, y_train.dtype)

#Step 9: Build LSTM Model

from tensorflow.keras import Input

model = Sequential([
    Input(shape=(max_sequence_len - 1,)),
    
    Embedding(
        input_dim=total_words,
        output_dim=100
    ),

    LSTM(
        150,
        return_sequences=True
    ),

    Dropout(0.2),

    LSTM(100),

    Dense(
        total_words,
        activation='softmax'
    )
])

# Using sparse_categorical_crossentropy because
# labels are integer encoded instead of one-hot encoded.

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# Verify shapes before training
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("Sample labels:", y_train[:10])
print("Label dtype:", y_train.dtype)

#Step 10: Early Stopping
# Stop training if validation loss does not improve
# for 3 consecutive epochs.
#
# Best model weights will be restored automatically.
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

#Step 11: Train Model
# Train the model and evaluate on validation data.
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=128,
    callbacks=[early_stop]
)
print(model.loss)

#Step 12: Save Model
# Save the trained model for later use in text generation.
model.save("model.h5")



import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# LOAD FEATURES
# =====================================================

print("="*60)
print("LSTM MODEL")
print("="*60)

X_train = np.load("features/X_train.npy")
y_train = np.load("features/y_train.npy")

X_valid = np.load("features/X_valid.npy")
y_valid = np.load("features/y_valid.npy")

# Reshape for LSTM
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_valid = X_valid.reshape((X_valid.shape[0], 1, X_valid.shape[1]))

NUM_CLASSES = len(np.unique(y_train))

print("Train Shape :", X_train.shape)
print("Valid Shape :", X_valid.shape)

# =====================================================
# BUILD MODEL
# =====================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(1, X_train.shape[2])),

    tf.keras.layers.LSTM(128),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")

])

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# =====================================================
# TRAIN
# =====================================================

print("\nTraining LSTM...\n")

start = time.time()

history = model.fit(

    X_train,

    y_train,

    validation_data=(X_valid, y_valid),

    epochs=20,

    batch_size=32,

    verbose=1

)

training_time = time.time() - start

# =====================================================
# PREDICTIONS
# =====================================================

print("\nPredicting...\n")

pred = model.predict(X_valid)

y_pred = np.argmax(pred, axis=1)

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(y_valid, y_pred)

precision = precision_score(
    y_valid,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_valid,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_valid,
    y_pred,
    average="weighted"
)

print("\nClassification Report\n")

print(classification_report(y_valid, y_pred))

cm = confusion_matrix(y_valid, y_pred)

# =====================================================
# SAVE
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

model.save("models/lstm_model.keras")

np.save(
    "results/lstm_confusion_matrix.npy",
    cm
)

results = pd.DataFrame({

    "Model":["LSTM"],

    "Accuracy":[accuracy],

    "Precision":[precision],

    "Recall":[recall],

    "F1 Score":[f1],

    "Training Time (s)":[training_time]

})

results.to_csv(

    "results/lstm_results.csv",

    index=False

)

print("\n===================================")
print("LSTM RESULTS")
print("===================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nLSTM Completed Successfully!")
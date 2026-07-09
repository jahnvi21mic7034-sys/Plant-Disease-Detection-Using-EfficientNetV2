import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("="*60)
print("Random Forest Model")
print("="*60)

X_train = np.load("features/X_train.npy")
y_train = np.load("features/y_train.npy")

X_valid = np.load("features/X_valid.npy")
y_valid = np.load("features/y_valid.npy")

print("Training Shape :", X_train.shape)
print("Validation Shape :", X_valid.shape)

print("\nTraining Random Forest...")

start = time.time()

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

training_time = time.time() - start

print("Training Completed!")

print("\nPredicting...")

y_pred = model.predict(X_valid)

accuracy = accuracy_score(y_valid, y_pred)
precision = precision_score(y_valid, y_pred, average="weighted")
recall = recall_score(y_valid, y_pred, average="weighted")
f1 = f1_score(y_valid, y_pred, average="weighted")

print("\nClassification Report\n")
print(classification_report(y_valid, y_pred))

cm = confusion_matrix(y_valid, y_pred)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(model, "models/random_forest.pkl")

np.save("results/random_forest_confusion_matrix.npy", cm)

results = pd.DataFrame({

    "Model":["Random Forest"],

    "Accuracy":[accuracy],

    "Precision":[precision],

    "Recall":[recall],

    "F1 Score":[f1],

    "Training Time (s)":[training_time]

})

results.to_csv(
    "results/random_forest_results.csv",
    index=False
)

print("\n====================================")
print("Random Forest Results")
print("====================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nRandom Forest Completed Successfully!")
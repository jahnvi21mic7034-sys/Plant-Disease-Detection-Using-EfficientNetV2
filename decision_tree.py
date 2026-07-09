import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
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
print("Decision Tree Model")
print("="*60)

X_train = np.load("features/X_train.npy")
y_train = np.load("features/y_train.npy")

X_valid = np.load("features/X_valid.npy")
y_valid = np.load("features/y_valid.npy")

print("Training Shape :", X_train.shape)
print("Validation Shape :", X_valid.shape)

# =====================================================
# TRAIN MODEL
# =====================================================

print("\nTraining Decision Tree...")

start = time.time()

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=25,
    min_samples_split=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

training_time = time.time() - start

print(f"\nTraining Time : {training_time:.2f} seconds")

# =====================================================
# PREDICTIONS
# =====================================================

y_pred = dt_model.predict(X_valid)

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(y_valid, y_pred)
precision = precision_score(y_valid, y_pred, average="weighted")
recall = recall_score(y_valid, y_pred, average="weighted")
f1 = f1_score(y_valid, y_pred, average="weighted")

print("\n==============================")
print("Decision Tree Results")
print("==============================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

report = classification_report(
    y_valid,
    y_pred,
    digits=4
)

print("\nClassification Report\n")
print(report)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_valid, y_pred)

os.makedirs("results", exist_ok=True)

np.save("results/dt_confusion_matrix.npy", cm)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(
    dt_model,
    "models/decision_tree.pkl"
)

# =====================================================
# SAVE RESULTS
# =====================================================

results = pd.DataFrame({

    "Model":["Decision Tree"],

    "Accuracy":[accuracy],

    "Precision":[precision],

    "Recall":[recall],

    "F1 Score":[f1],

    "Training Time (s)":[training_time]

})

results.to_csv(
    "results/decision_tree_results.csv",
    index=False
)

print("\nDecision Tree Model Saved Successfully!")

print("\nResults Saved Successfully!")
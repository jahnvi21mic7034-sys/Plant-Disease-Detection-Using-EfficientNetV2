import os
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# LOAD ALL RESULTS
# =====================================================

files = [
    "results/decision_tree_results.csv",
    "results/random_forest_results.csv",
    "results/lstm_results.csv",
    "results/gru_results.csv"
]

all_results = []

for file in files:
    if os.path.exists(file):
        all_results.append(pd.read_csv(file))
    else:
        print(f"{file} not found.")

results = pd.concat(all_results, ignore_index=True)

# =====================================================
# SAVE COMPARISON TABLE
# =====================================================

os.makedirs("reports", exist_ok=True)

results.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nModel Comparison\n")
print(results)

# =====================================================
# ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.bar(results["Model"], results["Accuracy"])
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.grid(axis="y")
plt.savefig("reports/accuracy_comparison.png")
plt.close()

# =====================================================
# PRECISION GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.bar(results["Model"], results["Precision"])
plt.title("Precision Comparison")
plt.ylabel("Precision")
plt.grid(axis="y")
plt.savefig("reports/precision_comparison.png")
plt.close()

# =====================================================
# RECALL GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.bar(results["Model"], results["Recall"])
plt.title("Recall Comparison")
plt.ylabel("Recall")
plt.grid(axis="y")
plt.savefig("reports/recall_comparison.png")
plt.close()

# =====================================================
# F1 GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.bar(results["Model"], results["F1 Score"])
plt.title("F1 Score Comparison")
plt.ylabel("F1 Score")
plt.grid(axis="y")
plt.savefig("reports/f1_comparison.png")
plt.close()

# =====================================================
# TRAINING TIME GRAPH
# =====================================================

plt.figure(figsize=(8,5))
plt.bar(results["Model"], results["Training Time (s)"])
plt.title("Training Time Comparison")
plt.ylabel("Seconds")
plt.grid(axis="y")
plt.savefig("reports/training_time.png")
plt.close()

print("\nEvaluation Completed Successfully!")
print("\nReports saved in 'reports' folder.")
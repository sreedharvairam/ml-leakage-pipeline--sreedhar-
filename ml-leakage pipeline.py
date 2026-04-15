import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline


X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# --- Task 1: Reproduce and Identify Leakage ---
print("--- Task 1: Flawed Approach (Scaling before Splitting) ---")
scaler_bad = StandardScaler()
X_scaled_bad = scaler_bad.fit_transform(X)

X_train_bad, X_test_bad, y_train_bad, y_test_bad = train_test_split(
    X_scaled_bad, y, test_size=0.2, random_state=42
)

model_bad = LogisticRegression()
model_bad.fit(X_train_bad, y_train_bad)

print(f"Train Accuracy: {model_bad.score(X_train_bad, y_train_bad):.4f}")
print(f"Test Accuracy: {model_bad.score(X_test_bad, y_test_bad):.4f}")
print("Problem: The test set statistics leaked into the training process via the global scaler.\n")


# --- Task 2: Fix the Workflow Using a Pipeline ---
print("--- Task 2: Correct Approach (Pipeline + CV) ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

scores = cross_val_score(pipeline, X_train, y_train, cv=5)
print(f"5-Fold CV Mean Accuracy: {scores.mean():.4f}")
print(f"CV Standard Deviation: {scores.std():.4f}\n")


# --- Task 3: Experiment with Decision Tree Depth ---
print("--- Task 3: Decision Tree Depth Comparison ---")
depths = [1, 5, 20]
results = []

for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    
    train_acc = dt.score(X_train, y_train)
    test_acc = dt.score(X_test, y_test)
    
    results.append({
        'Max Depth': d,
        'Train Acc': f"{train_acc:.4f}",
        'Test Acc': f"{test_acc:.4f}"
    })


df_results = pd.DataFrame(results)
print(df_results)
print("\nExplanation: depth=1 underfits (low acc on both). depth=20 overfits (high train, lower test).")
print("Depth=5 typically provides the best balance for generalization.")
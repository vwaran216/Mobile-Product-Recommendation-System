# ==========================================
# MOBILE PRODUCT RECOMMENDATION PROJECT
# STEP 24: LOAD PREPARED MACHINE LEARNING DATA
# ==========================================

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load prepared data

data = joblib.load("models/prepared_data.pkl")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("\nPREPARED DATA LOADED SUCCESSFULLY!")

print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nSTEP 24 COMPLETED SUCCESSFULLY!")

# ==========================================
# STEP 25: TRAIN MACHINE LEARNING MODELS
# ==========================================

print("\nSTEP 25: MODEL TRAINING STARTED")

# MODEL 1: LOGISTIC REGRESSION

print("\nTraining Logistic Regression...")

logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

logistic_model.fit(X_train, y_train)

print("Logistic Regression trained successfully!")


# MODEL 2: DECISION TREE

print("\nTraining Decision Tree...")

decision_tree_model = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
)

decision_tree_model.fit(X_train, y_train)

print("Decision Tree trained successfully!")


# MODEL 3: RANDOM FOREST

print("\nTraining Random Forest...")

random_forest_model = RandomForestClassifier(
    n_estimators=150,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

print("Random Forest trained successfully!")


# SAVE TRAINED MODELS

os.makedirs("models", exist_ok=True)

joblib.dump(
    logistic_model,
    "models/logistic_regression.pkl"
)

joblib.dump(
    decision_tree_model,
    "models/decision_tree.pkl"
)

joblib.dump(
    random_forest_model,
    "models/random_forest.pkl"
)

print("\nALL THREE MODELS SAVED SUCCESSFULLY!")

print("\nSTEP 25 COMPLETED SUCCESSFULLY!")

# ==========================================
# STEP 26: MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\nSTEP 26: MODEL EVALUATION")

models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model
}

model_results = {}

for name, model in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    model_results[name] = accuracy

    print("ACCURACY:", round(accuracy * 100, 2), "%")

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred))

    print("\nCONFUSION MATRIX:")
    print(confusion_matrix(y_test, y_pred))


print("\nMODEL PERFORMANCE COMPARISON")

for name, accuracy in model_results.items():
    print(name, ":", round(accuracy * 100, 2), "%")

best_model = max(model_results, key=model_results.get)

print("\nBEST PERFORMING MODEL:", best_model)

print("\nSTEP 26 COMPLETED SUCCESSFULLY!")
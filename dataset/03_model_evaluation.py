# ==========================================
# MOBILE PRODUCT RECOMMENDATION PROJECT
# STEP 27: MODEL EVALUATION
# ==========================================

import joblib
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project folder locations
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

print("\nSTEP 27: LOADING TRAINED MODELS")

# Load prepared dataset
prepared_data = joblib.load(
    MODEL_DIR / "prepared_data.pkl"
)

X_test = prepared_data["X_test"]
y_test = prepared_data["y_test"]

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.pkl"
    ),
    "Decision Tree": joblib.load(
        MODEL_DIR / "decision_tree.pkl"
    ),
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.pkl"
    )
}

print("\nALL MODELS LOADED SUCCESSFULLY!")

# Evaluate models
results = []

for name, model in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("ACCURACY:", round(accuracy * 100, 2), "%")

    print("\nCLASSIFICATION REPORT:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })

# Compare all models
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

# Identify best model
best_model_name = results_df.loc[
    results_df["Accuracy"].idxmax(),
    "Model"
]

print("\nBEST MODEL:", best_model_name)

# Save evaluation results
reports_dir = BASE_DIR / "reports"
reports_dir.mkdir(exist_ok=True)

results_df.to_csv(
    reports_dir / "model_evaluation.csv",
    index=False
)

print("\nSTEP 27 COMPLETED SUCCESSFULLY!")
print("Evaluation results saved in reports folder.")
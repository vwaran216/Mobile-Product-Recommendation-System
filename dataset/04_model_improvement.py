# ==========================================
# MOBILE PRODUCT RECOMMENDATION PROJECT
# STEP 28: RANDOM FOREST IMPROVEMENT
# ==========================================

import joblib
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

print("\nSTEP 28: LOADING PREPARED DATA")

# Load prepared dataset
prepared_data = joblib.load(
    MODEL_DIR / "prepared_data.pkl"
)

X_train = prepared_data["X_train"]
X_test = prepared_data["X_test"]
y_train = prepared_data["y_train"]
y_test = prepared_data["y_test"]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Load existing Random Forest
old_model = joblib.load(
    MODEL_DIR / "random_forest.pkl"
)

old_predictions = old_model.predict(X_test)

old_accuracy = accuracy_score(
    y_test, old_predictions
)

print("\nOLD RANDOM FOREST ACCURACY:",
      round(old_accuracy * 100, 2), "%")

# Hyperparameter tuning
print("\nSTARTING RANDOM FOREST TUNING...")

parameter_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5]
}

new_model = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

grid_search = GridSearchCV(
    estimator=new_model,
    param_grid=parameter_grid,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

# Best model
best_model = grid_search.best_estimator_

print("\nBEST PARAMETERS:")
print(grid_search.best_params_)

# Evaluate improved model
new_predictions = best_model.predict(X_test)

new_accuracy = accuracy_score(
    y_test, new_predictions
)

print("\nNEW RANDOM FOREST ACCURACY:",
      round(new_accuracy * 100, 2), "%")

print("\nNEW CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    new_predictions,
    zero_division=0
))

# Compare results
print("\nMODEL IMPROVEMENT COMPARISON")
print("Old Accuracy:", round(old_accuracy * 100, 2), "%")
print("New Accuracy:", round(new_accuracy * 100, 2), "%")

# Save improved model
joblib.dump(
    best_model,
    MODEL_DIR / "improved_random_forest.pkl"
)

# Save tuning results
results_df = pd.DataFrame(grid_search.cv_results_)
results_df.to_csv(
    REPORT_DIR / "random_forest_tuning_results.csv",
    index=False
)

print("\nIMPROVED MODEL SAVED SUCCESSFULLY!")
print("\nSTEP 28 COMPLETED SUCCESSFULLY!")
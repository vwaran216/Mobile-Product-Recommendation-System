# ==========================================
# MOBILE PRODUCT RECOMMENDATION SYSTEM
# STEP 29: LOAD MODELS AND PREPARED DATA
# ==========================================

import os
import joblib
import pandas as pd

print("\nSTEP 29: LOADING RECOMMENDATION DATA")

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load cleaned dataset
df = pd.read_csv(
    os.path.join(BASE_DIR, "mobile_reviews_cleaned.csv")
)

# Load improved Random Forest model
model = joblib.load(
    os.path.join(BASE_DIR, "models", "improved_random_forest.pkl")
)

# Load prepared data
prepared_data = joblib.load(
    os.path.join(BASE_DIR, "models", "prepared_data.pkl")
)
# Verify loaded model and prepared data

print("\nMODEL AND DATA VERIFICATION")

print("Model:", type(model))
print("Prepared data keys:", prepared_data.keys())

print("Training shape:", prepared_data["X_train"].shape)
print("Testing shape:", prepared_data["X_test"].shape)

print("\nMODEL FEATURES:", model.n_features_in_)

print("\nVERIFICATION COMPLETED!")
print("\nDATASET LOADED SUCCESSFULLY!")
print("Dataset shape:", df.shape)

print("\nAVAILABLE PRODUCT BRANDS:")
print(df["brand"].value_counts().head(10))

print("\nSTEP 29 COMPLETED SUCCESSFULLY!")
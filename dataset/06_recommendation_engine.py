# ==========================================
# MOBILE PRODUCT RECOMMENDATION SYSTEM
# STEP 30: BUILDING RECOMMENDATION ENGINE
# ==========================================

import os
import pandas as pd
import joblib

print("\nSTEP 30: INITIALIZING RECOMMENDATION ENGINE")

# Project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Load cleaned dataset
df = pd.read_csv(
    os.path.join(BASE_DIR, "mobile_reviews_cleaned.csv")
)

print("\nDATASET LOADED SUCCESSFULLY!")

# Display dataset information
print("\nDATASET SHAPE:")
print(df.shape)

print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())

print("\nFIRST FIVE RECORDS:")
print(df.head())

print("\nSTEP 30.1 COMPLETED SUCCESSFULLY!")

# ==========================================
# STEP 30.2: BRAND RECOMMENDATION ANALYSIS
# ==========================================

print("\nBRAND RECOMMENDATION ANALYSIS")

# Prepare rating and sentiment columns
df["rating_numeric"] = pd.to_numeric(
    df["rating"], errors="coerce"
)

df["sentiment_clean"] = (
    df["sentiment"].astype(str).str.strip().str.lower()
)

# Calculate brand performance
brand_summary = df.groupby("brand").agg(
    total_reviews=("review_id", "count"),
    average_rating=("rating_numeric", "mean"),
    positive_reviews=(
        "sentiment_clean",
        lambda x: (x == "positive").sum()
    ),
    negative_reviews=(
        "sentiment_clean",
        lambda x: (x == "negative").sum()
    )
).reset_index()

# Calculate positive review percentage
brand_summary["positive_percentage"] = (
    brand_summary["positive_reviews"]
    / brand_summary["total_reviews"] * 100
)

# Sort brands by positive percentage
brand_summary = brand_summary.sort_values(
    by="positive_percentage",
    ascending=False
)

print("\nBRAND PERFORMANCE:")
print(brand_summary.round(2))

print("\nSTEP 30.2 COMPLETED SUCCESSFULLY!")

# ==========================================
# STEP 30.3: COMBINED MOBILE RECOMMENDATION
# ==========================================

print("\nCOMBINED MOBILE RECOMMENDATION ENGINE")

# Prepare data
work = df.copy()

work["price_local"] = pd.to_numeric(
    work["price_local"], errors="coerce"
)

work["rating_numeric"] = pd.to_numeric(
    work["rating"], errors="coerce"
)

work["sentiment_clean"] = (
    work["sentiment"].astype(str).str.strip().str.lower()
)

work["currency_clean"] = (
    work["currency"].astype(str).str.strip().str.upper()
)
print("\nPRICE DATA CHECK")

print("Currency counts:")
print(work["currency_clean"].value_counts())

print("\nINR PRICE DETAILS:")
# FIX MISSING INR PRICES

inr_mask = work["currency"].astype(str).str.upper() == "INR"

work.loc[inr_mask, "price_local"] = (
    pd.to_numeric(work.loc[inr_mask, "price_usd"], errors="coerce")
    *
    pd.to_numeric(work.loc[inr_mask, "exchange_rate_to_usd"], errors="coerce")
)

print("\nINR PRICE CONVERSION COMPLETED!")
print("Missing INR prices:",
      work.loc[inr_mask, "price_local"].isna().sum())

inr_data = work[work["currency_clean"] == "INR"]

print("Number of INR records:", len(inr_data))
print("Minimum price:", inr_data["price_local"].min())
print("Maximum price:", inr_data["price_local"].max())
print("Missing prices:", inr_data["price_local"].isna().sum())
print("\nCHECKING ORIGINAL PRICE DATA")

print(work[
    work["currency"].astype(str).str.upper() == "INR"
][[
    "brand",
    "model",
    "price_usd",
    "price_local",
    "currency",
    "exchange_rate_to_usd"
]].head(10).to_string(index=False))

print("\nCOLUMN DATA TYPES:")
print(work[[
    "price_usd",
    "price_local",
    "exchange_rate_to_usd"
]].dtypes)

# Show available currencies
currencies = sorted(
    work["currency"].dropna().astype(str).str.upper().unique()
)

print("\nAVAILABLE CURRENCIES:")
print(currencies)

# Get customer preferences
currency_choice = input(
    "\nEnter your currency code from the list: "
).strip().upper()

if currency_choice not in currencies:
    print("Currency not available. Please check the list.")

else:
    budget = float(input("Enter your maximum budget: "))

    preferred_brand = input(
        "Enter preferred brand (or ALL): "
    ).strip()

    # Filter by currency and budget
    filtered = work[
        (work["currency_clean"] == currency_choice)
        & (work["price_local"] <= budget)
    ].copy()

    # Apply brand preference
    if preferred_brand.upper() != "ALL":
        filtered = filtered[
            filtered["brand"].str.lower()
            == preferred_brand.lower()
        ]

    if filtered.empty:
        print("\nNo matching mobiles found.")

    else:
        # Calculate model performance
        recommendations = filtered.groupby(
            ["brand", "model", "currency_clean"]
        ).agg(
            price=("price_local", "median"),
            average_rating=("rating_numeric", "mean"),
            total_reviews=("review_id", "count"),
            positive_reviews=(
                "sentiment_clean",
                lambda x: (x == "positive").sum()
            )
        ).reset_index()

        # Calculate positive percentage
        recommendations["positive_percentage"] = (
            recommendations["positive_reviews"]
            / recommendations["total_reviews"] * 100
        )

        # Calculate recommendation score
        recommendations["rating_score"] = (
            recommendations["average_rating"] / 5 * 100
        ).clip(0, 100)

        recommendations["recommendation_score"] = (
            recommendations["positive_percentage"] * 0.5
            + recommendations["rating_score"] * 0.5
        )

        # Rank recommendations
        recommendations = recommendations.sort_values(
            by="recommendation_score",
            ascending=False
        )

        print("\nTOP MOBILE RECOMMENDATIONS")

        print(
            recommendations[
                [
                    "brand",
                    "model",
                    "price",
                    "currency_clean",
                    "average_rating",
                    "positive_percentage",
                    "recommendation_score"
                ]
            ].head(10).round(2).to_string(index=False)
        )

print("\nSTEP 30.3 COMPLETED!")
# ==========================================
# MOBILE PRODUCT RECOMMENDATION PROJECT
# STEP 1: LOAD DATASET
# ==========================================

import pandas as pd

print("Starting Mobile Product Project...")

# Load CSV dataset
import pandas as pd

df = pd.read_csv(r"C:\Mobile_Product_Recommendation\dataset\mobile_reviews.csv")

# Display successful loading message
print("\nDataset loaded successfully!")

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display first five records
print("\nFirst Five Records:")
print(df.head())

# Display all column names
print("\nDataset Columns:")
print(df.columns.tolist())

# Display dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nSTEP 1 COMPLETED SUCCESSFULLY!")

# STEP 2: DATA CLEANING

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# Dataset statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# Check data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\nSTEP 2 COMPLETED SUCCESSFULLY!")

# STEP 3: DATA CLEANING

# Check missing values
missing = df.isnull().sum()

print("\nMISSING VALUES:")
print(missing[missing > 0])

# Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

print("\nDataset shape after removing duplicates:")
print(df.shape)

print("\nSTEP 3 COMPLETED SUCCESSFULLY!")

# STEP 4: HANDLE MISSING VALUES

# Check missing values before cleaning
print("\nMISSING VALUES BEFORE CLEANING:")
print(df.isnull().sum())

# Fill missing numerical values with median
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    df[col] = df[col].fillna(df[col].median())

# Fill missing text values with Unknown
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].fillna("Unknown")

# Check missing values after cleaning
print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

print("\nSTEP 4 COMPLETED SUCCESSFULLY!")

# STEP 5: SAVE CLEANED DATASET

df.to_csv("mobile_reviews_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")

print("Final Dataset Shape:")
print(df.shape)

print("\nSTEP 5 COMPLETED SUCCESSFULLY!")

# STEP 6: MOBILE BRAND ANALYSIS

print("\nMOBILE BRAND ANALYSIS")

# Calculate average rating by brand
brand_analysis = df.groupby('brand')['rating'].agg(
    ['mean', 'count']
)

# Rename columns
brand_analysis.columns = [
    'Average Rating',
    'Total Reviews'
]

# Sort by average rating
brand_analysis = brand_analysis.sort_values(
    by='Average Rating',
    ascending=False
)

# Display results
print("\nBRAND-WISE CUSTOMER RATINGS:")
print(brand_analysis)

print("\nSTEP 6 COMPLETED SUCCESSFULLY!")

# STEP 7: PROFESSIONAL BRAND RATING GRAPH

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

bars = plt.bar(
    brand_analysis.index,
    brand_analysis['Average Rating']
)

plt.title("Average Customer Rating by Mobile Brand",
          fontsize=14)

plt.xlabel("Mobile Brand")
plt.ylabel("Average Rating")

# Display values above bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f'{height:.2f}',
        ha='center',
        va='bottom'
    )

plt.ylim(0, 5)
plt.xticks(rotation=30)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig("brand_rating_analysis.png")
plt.show()

print("PROFESSIONAL GRAPH CREATED SUCCESSFULLY!")

# STEP 8: CUSTOMER SENTIMENT ANALYSIS

print("\nCUSTOMER SENTIMENT ANALYSIS")

# Count customer sentiments
sentiment_counts = df['sentiment'].value_counts()

print("\nSentiment Distribution:")
print(sentiment_counts)

# Calculate percentage
sentiment_percentage = (
    df['sentiment'].value_counts(normalize=True) * 100
)

print("\nSentiment Percentage:")
print(sentiment_percentage.round(2))

print("\nSTEP 8 COMPLETED SUCCESSFULLY!")

# STEP 9: SENTIMENT PIE CHART

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 8))

plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title("Customer Sentiment Distribution")

plt.tight_layout()

# Save chart
plt.savefig("customer_sentiment_analysis.png")

plt.show()

print("\nSTEP 9 COMPLETED SUCCESSFULLY!")

# STEP 10: BRAND-WISE POSITIVE REVIEWS

positive_reviews = df[
    df['sentiment'].str.lower() == 'positive'
]

brand_positive = positive_reviews.groupby(
    'brand'
).size().sort_values(ascending=False)

print("\nPOSITIVE REVIEWS BY MOBILE BRAND:")
print(brand_positive)

print("\nSTEP 10 COMPLETED SUCCESSFULLY!")

# STEP 11: POSITIVE REVIEWS GRAPH

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

brand_positive.sort_values().plot(
    kind='barh'
)

plt.title("Positive Customer Reviews by Mobile Brand")
plt.xlabel("Number of Positive Reviews")
plt.ylabel("Mobile Brand")

plt.tight_layout()

plt.savefig("positive_reviews_by_brand.png")

plt.show()

print("\nSTEP 11 COMPLETED SUCCESSFULLY!")

# STEP 12: POSITIVE REVIEW PERCENTAGE

total_reviews = df.groupby('brand').size()

positive_percentage = (
    brand_positive / total_reviews * 100
)

positive_percentage = positive_percentage.sort_values(
    ascending=False
)

print("\nPOSITIVE REVIEW PERCENTAGE BY BRAND:")
print(positive_percentage.round(2))

print("\nSTEP 12 COMPLETED SUCCESSFULLY!")

# STEP 13: POSITIVE REVIEW PERCENTAGE GRAPH

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

bars = plt.bar(
    positive_percentage.index,
    positive_percentage.values
)

plt.title("Positive Review Percentage by Mobile Brand")
plt.xlabel("Mobile Brand")
plt.ylabel("Positive Reviews (%)")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f'{height:.2f}%',
        ha='center',
        va='bottom'
    )

plt.ylim(0, 100)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig("positive_review_percentage.png")
plt.show()

print("\nSTEP 13 COMPLETED SUCCESSFULLY!")

# STEP 14: NEGATIVE REVIEW ANALYSIS

negative_reviews = df[
    df['sentiment'].str.lower() == 'negative'
]

brand_negative = negative_reviews.groupby(
    'brand'
).size().sort_values(ascending=False)

print("\nNEGATIVE REVIEWS BY MOBILE BRAND:")
print(brand_negative)

print("\nSTEP 14 COMPLETED SUCCESSFULLY!")

# STEP 15: NEGATIVE REVIEW PERCENTAGE

brand_negative_percentage = (
    brand_negative.reindex(
        total_reviews.index,
        fill_value=0
    ) / total_reviews * 100
)

brand_negative_percentage = (
    brand_negative_percentage.sort_values(
        ascending=False
    )
)

print("\nNEGATIVE REVIEW PERCENTAGE BY BRAND:")
print(brand_negative_percentage.round(2))

print("\nSTEP 15 COMPLETED SUCCESSFULLY!")

# STEP 16: NEGATIVE REVIEW GRAPH

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

bars = plt.bar(
    brand_negative_percentage.index,
    brand_negative_percentage.values
)

plt.title("Negative Review Percentage by Mobile Brand")
plt.xlabel("Mobile Brand")
plt.ylabel("Negative Reviews (%)")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f'{height:.2f}%',
        ha='center',
        va='bottom'
    )

plt.tight_layout()

plt.savefig("negative_review_percentage.png")

plt.show()

print("\nSTEP 16 COMPLETED SUCCESSFULLY!")

# STEP 17: OVERALL BRAND PERFORMANCE

brand_performance = pd.DataFrame({
    'Positive Reviews (%)': positive_percentage,
    'Negative Reviews (%)': brand_negative_percentage
})

brand_performance['Net Sentiment (%)'] = (
    brand_performance['Positive Reviews (%)']
    - brand_performance['Negative Reviews (%)']
)

brand_performance = brand_performance.sort_values(
    by='Net Sentiment (%)',
    ascending=False
)

print("\nOVERALL MOBILE BRAND PERFORMANCE:")
print(brand_performance.round(2))

print("\nSTEP 17 COMPLETED SUCCESSFULLY!")

# STEP 18: PREPARE DATA FOR MACHINE LEARNING

print("\nMACHINE LEARNING DATA PREPARATION")

# Check all dataset columns
print("\nDATASET COLUMNS:")
print(df.columns.tolist())

# Check sentiment distribution
print("\nSENTIMENT DISTRIBUTION:")
print(df['sentiment'].value_counts())

# Remove Unknown sentiment records for training
ml_df = df[
    df['sentiment'].str.lower() != 'unknown'
].copy()

print("\nDATASET SHAPE FOR MACHINE LEARNING:")
print(ml_df.shape)

print("\nFINAL SENTIMENT COUNTS:")
print(ml_df['sentiment'].value_counts())

print("\nSTEP 18 COMPLETED SUCCESSFULLY!")

# STEP 19: FEATURE INSPECTION

print("\nMACHINE LEARNING FEATURE INSPECTION")

# Display available columns
print("\nAVAILABLE COLUMNS:")
print(ml_df.columns.tolist())

# Display first five records
print("\nSAMPLE DATA:")
print(ml_df.head())

# Check data types
print("\nDATA TYPES:")
print(ml_df.dtypes)

# Check relationship between rating and sentiment
print("\nRATING VS SENTIMENT:")
print(pd.crosstab(
    ml_df['rating'],
    ml_df['sentiment'],
    normalize='index'
).round(2))

print("\nSTEP 19 COMPLETED SUCCESSFULLY!")
print("\nAVAILABLE COLUMNS FOR MACHINE LEARNING:")
print(ml_df.columns.tolist())

# STEP 20: MACHINE LEARNING DATA PREPARATION

print("\nSTEP 20: MACHINE LEARNING DATA PREPARATION")

# Check target distribution
print("\nSENTIMENT DISTRIBUTION:")
print(ml_df['sentiment'].value_counts())

# Check missing values
print("\nMISSING VALUES:")
print(ml_df.isnull().sum())

# Check available data types
print("\nDATA TYPES:")
print(ml_df.dtypes)

print("\nSTEP 20 COMPLETED SUCCESSFULLY!")

# STEP 21: SELECT FEATURES AND SPLIT DATA

from sklearn.model_selection import train_test_split

print("\nSTEP 21: PREPARING TRAINING AND TESTING DATA")

# Select input features
feature_columns = [
    'age',
    'brand',
    'model',
    'price_usd',
    'country',
    'language',
    'verified_purchase',
    'helpful_votes',
    'source'
]

# Keep only available columns
feature_columns = [
    col for col in feature_columns if col in ml_df.columns
]

# Input and target
X = ml_df[feature_columns].copy()
y = ml_df['sentiment'].copy()

print("\nSELECTED FEATURES:")
print(feature_columns)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)

print("\nSTEP 21 COMPLETED SUCCESSFULLY!")

# STEP 22: ENCODE CATEGORICAL FEATURES

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

print("\nSTEP 22: ENCODING FEATURES")

# Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=['object', 'bool']
).columns.tolist()

# Prepare numerical data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

# Prepare categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine both transformations
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nPROCESSED TRAINING SHAPE:")
print(X_train_processed.shape)

print("\nPROCESSED TESTING SHAPE:")
print(X_test_processed.shape)

print("\nSTEP 22 COMPLETED SUCCESSFULLY!")

# STEP 23: SAVE PREPARED DATA FOR MODEL TRAINING

import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump({
    "X_train": X_train_processed,
    "X_test": X_test_processed,
    "y_train": y_train,
    "y_test": y_test,
    "preprocessor": preprocessor
}, "models/prepared_data.pkl")

print("\nSTEP 23 COMPLETED SUCCESSFULLY!")
print("Prepared data saved for model training.")
# MOBILE PRODUCT SEGMENTATION AND RECOMMENDATION SYSTEM

import os
import pandas as pd
import streamlit as st

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Mobile Product Recommendation System",
    page_icon="📱",
    layout="wide"
)

# APPLICATION TITLE
st.title("📱 Mobile Product Segmentation and Recommendation System")
st.write(
    "Explore mobile phones, compare prices, "
    "and discover recommendations based on product features."
)

# PROJECT PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "mobile_reviews.csv")
CLUSTER_PATH = os.path.join(BASE_DIR, "reports", "kmeans_clustered_products.csv")


# LOAD DATASET
@st.cache_data
def load_data(path):
    return pd.read_csv(path)


if not os.path.exists(DATASET_PATH):
    st.error(f"Dataset not found: {DATASET_PATH}")
    st.stop()

try:
    df = load_data(DATASET_PATH)
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

required_columns = [
    "price_usd", "exchange_rate_to_usd", "currency",
    "brand", "model", "rating"
]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error("The dataset is missing required columns: " + ", ".join(missing_columns))
    st.stop()

st.success("Dataset loaded successfully!")
st.write("Total review records:", len(df))
with st.expander("Preview dataset"):
    st.dataframe(df.head())


# PREPARE FILTER DATA
st.sidebar.header("🔎 Find Your Mobile")

df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
df["exchange_rate_to_usd"] = pd.to_numeric(
    df["exchange_rate_to_usd"], errors="coerce"
)
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["currency"] = df["currency"].astype(str).str.strip().str.upper()

df = df.dropna(
    subset=["price_usd", "exchange_rate_to_usd", "currency", "brand", "model"]
).copy()

df = df[
    (df["price_usd"] >= 0) &
    (df["exchange_rate_to_usd"] > 0) &
    (df["currency"] != "") &
    (df["currency"] != "NAN")
].copy()

if df.empty:
    st.error("No rows have usable price and currency information.")
    st.stop()

currencies = sorted(df["currency"].unique().tolist())
default_currency = "INR" if "INR" in currencies else currencies[0]

currency = st.sidebar.selectbox(
    "Select Currency",
    currencies,
    index=currencies.index(default_currency)
)

currency_data = df[df["currency"] == currency].copy()

# This preserves the conversion formula from your original app.
# Confirm that exchange_rate_to_usd actually means local-currency units per USD.
currency_data["display_price"] = (
    currency_data["price_usd"] * currency_data["exchange_rate_to_usd"]
)
currency_data = currency_data.dropna(subset=["display_price"]).copy()

if currency_data.empty:
    st.warning("There are no mobile records for the selected currency.")
    st.stop()

max_price = max(1, int(currency_data["display_price"].max()))

budget = st.sidebar.slider(
    "Your Maximum Budget",
    min_value=0,
    max_value=max_price,
    value=max_price
)

brands = ["ALL"] + sorted(currency_data["brand"].dropna().astype(str).unique().tolist())
brand = st.sidebar.selectbox("Select Brand", brands)

# FILTER MOBILE PRODUCTS
results = currency_data[currency_data["display_price"] <= budget].copy()

if brand != "ALL":
    results = results[results["brand"].astype(str) == brand].copy()


# LOAD PRODUCT CLUSTER INFORMATION
if not os.path.exists(CLUSTER_PATH):
    st.error(f"Product clustering file not found: {CLUSTER_PATH}")
    st.stop()

try:
    cluster_data = pd.read_csv(CLUSTER_PATH)
except Exception as error:
    st.error(f"Could not load the product clustering file: {error}")
    st.stop()

cluster_required = ["brand", "model", "cluster"]
missing_cluster_columns = [
    column for column in cluster_required if column not in cluster_data.columns
]
if missing_cluster_columns:
    st.error(
        "The clustering CSV is missing required columns: "
        + ", ".join(missing_cluster_columns)
    )
    st.stop()

cluster_data = cluster_data[cluster_required].drop_duplicates(
    subset=["brand", "model"]
)


# RECOMMENDED MOBILES
st.subheader("⭐ Recommended Mobiles")

if results.empty:
    st.warning(
        "No matching mobiles found. "
        "Try increasing your budget or selecting ALL brands."
    )
else:
    summary = results.groupby(
        ["brand", "model"], as_index=False
    ).agg(
        price=("display_price", "median"),
        average_rating=("rating", "mean")
    )

    summary = summary.merge(
        cluster_data,
        on=["brand", "model"],
        how="left"
    )

    summary = summary.sort_values(
        by="average_rating",
        ascending=False,
        na_position="last"
    ).head(10)

    st.write(f"Found {len(summary)} recommended mobile models.")

    for _, mobile in summary.iterrows():
        with st.container(border=True):
            st.subheader(f"📱 {mobile['brand']} {mobile['model']}")

            col1, col2 = st.columns(2)
            col1.metric(
                "Estimated Price",
                f"{currency} {mobile['price']:,.2f}"
            )

            if pd.notna(mobile["average_rating"]):
                rating_text = f"{mobile['average_rating']:.2f} / 5"
            else:
                rating_text = "Not available"

            col2.metric("Average Rating", rating_text)

            if pd.notna(mobile["cluster"]):
                st.write(f"Product Segment: Cluster {int(mobile['cluster'])}")
            else:
                st.write("Product Segment: Cluster information unavailable")


# FIND SIMILAR MOBILES
st.divider()
st.subheader("🔍 Find Similar Mobiles")

st.write(
    "Explore mobile phones similar to Apple iPhone 13 "
    "using Cosine Similarity."
)

SIMILARITY_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "cosine_similarity_recommendations.csv"
)

try:
    similar_data = pd.read_csv(SIMILARITY_PATH)

    st.success("Similarity recommendations loaded successfully!")

    st.dataframe(
        similar_data[
            [
                "brand",
                "model",
                "price_usd",
                "rating",
                "cluster",
                "similarity_score"
            ]
        ],
        use_container_width=True
    )

except FileNotFoundError:
    st.warning("Cosine similarity recommendations file not found.")
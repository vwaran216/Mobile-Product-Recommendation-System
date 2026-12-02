import os
import pandas as pd
import streamlit as st

# PROJECT DIRECTORY
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "mobile_reviews_cleaned.csv")
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Mobile Recommendation System",
    page_icon="📱",
    layout="wide"
)

# LOAD DATA
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["price_usd"] = pd.to_numeric(
        df["price_usd"], errors="coerce"
    )

    df["exchange_rate_to_usd"] = pd.to_numeric(
        df["exchange_rate_to_usd"], errors="coerce"
    )

    df["price_local"] = (
        df["price_usd"] * df["exchange_rate_to_usd"]
    )

    return df

# HEADER
st.title("📱 Mobile Product Recommendation System")
st.write(
    "Find the best mobile phone based on your budget "
    "and preferred brand."
)

st.divider()

# LOAD DATA
try:
    df = load_data()

    st.success("Mobile dataset loaded successfully!")

    # SIDEBAR
    st.sidebar.header("Your Preferences")

    currency = st.sidebar.selectbox(
        "Select Currency",
        ["INR"]
    )

    budget = st.sidebar.number_input(
        "Maximum Budget",
        min_value=1000,
        max_value=1000000,
        value=20000,
        step=1000
    )

    brands = ["ALL"] + sorted(
        df["brand"].dropna().unique().tolist()
    )

    brand = st.sidebar.selectbox(
        "Preferred Brand",
        brands
    )

    # FILTER DATA
    results = df[
        (df["currency"].astype(str).str.upper() == currency)
        & (df["price_local"] <= budget)
    ].copy()

    if brand != "ALL":
        results = results[
            results["brand"] == brand
        ]

    # RECOMMENDATIONS
    st.subheader("⭐ Recommended Mobiles")

    if not results.empty:

        summary = results.groupby(
            ["brand", "model"], as_index=False
        ).agg(
            price=("price_local", "median"),
            average_rating=("rating", "mean")
        )

        summary = summary.sort_values(
            by="average_rating",
            ascending=False
        ).head(10)

        st.write(
            f"Found {len(summary)} recommended mobile models."
        )

        for _, mobile in summary.iterrows():

            with st.container(border=True):
                st.subheader(
                    f"📱 {mobile['brand']} {mobile['model']}"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Estimated Price",
                    f"₹{mobile['price']:,.2f}"
                )

                col2.metric(
                    "Average Rating",
                    f"{mobile['average_rating']:.2f} / 5"
                )

    else:
        st.warning(
            "No matching mobiles found. "
            "Try increasing your budget or selecting ALL brands."
        )

except FileNotFoundError:
    st.error(
        "Dataset file not found. "
        "Please check mobile_reviews_cleaned.csv."
    )

except Exception as e:
    st.error(f"Application error: {e}")
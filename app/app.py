import streamlit as st # pyright: ignore[reportMissingImports]
import pandas as pd
import numpy as np
import plotly.express as px # pyright: ignore[reportMissingImports]
import plotly.graph_objects as go # pyright: ignore[reportMissingImports]
from plotly.subplots import make_subplots # pyright: ignore[reportMissingImports]
import joblib # pyright: ignore[reportMissingImports]
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import GradientBoostingRegressor # pyright: ignore[reportMissingModuleSource]

st.set_page_config(
    page_title="Google Play Store Analysis",
    page_icon="📱",
    layout="wide"
)

DATA_PATH = os.path.join("data", "cleaned", "EDA_googleplaystore.csv")
MODEL_PATH = os.path.join("src", "models", "rating_predictor_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Last Updated"] = pd.to_datetime(df["Last Updated"])
    df["Size_MB"] = df["Size"]
    df["Size"] = df["Size"].fillna(df["Size"].median())
    return df

@st.cache_resource
def get_or_train_model():
    """Try loading the saved model; fall back to training a fresh one."""
    try:
        model = joblib.load(MODEL_PATH)
        return model, "loaded"
    except Exception:
        pass
    df = load_data()
    cols_to_drop = ["App", "Last Updated", "Current Ver", "Android Ver", "Size_Category", "Size_MB"]
    df_ml = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df_ml["Size"] = df_ml["Size"].fillna(df_ml["Size"].median())
    cat_cols = ["Category", "Type", "Content Rating", "Genres"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))
        encoders[col] = le
    num_cols = ["Reviews", "Size", "Installs", "Price", "Updated_Year", "Updated_Month"]
    all_cols = cat_cols + num_cols
    X = df_ml[all_cols]
    y = df_ml["Rating"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    combined = {"model": model, "encoders": encoders, "scaler": scaler}
    return combined, "trained"

df = load_data()

st.sidebar.markdown(
    "<h1 style='text-align: center;'>📱 Google Play<br>Store Analytics</h1>",
    unsafe_allow_html=True
)
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["📊 Data Analysis", "🤖 Rating Predictor"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"<p style='text-align: center; color: gray; font-size: 0.85em;'>"
    f"Dataset: {len(df):,} apps<br>"
    f"Updated: 2010–2018</p>",
    unsafe_allow_html=True
)

if page == "📊 Data Analysis":
    st.title("📊 Google Play Store Analysis")
    st.markdown("Comprehensive exploratory analysis of Google Play Store apps (2010–2018).")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Apps", f"{len(df):,}")
    with col2:
        st.metric("Avg Rating", f"{df['Rating'].mean():.2f}")
    with col3:
        free_pct = (df["Type"] == "Free").mean() * 100
        st.metric("Free Apps", f"{free_pct:.1f}%")
    with col4:
        st.metric("Avg Installs", f"{df['Installs'].mean():,.0f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        top_cats = df["Category"].value_counts().head(15)
        fig = px.bar(
            x=top_cats.values, y=top_cats.index,
            labels={"x": "Count", "y": ""},
            title="Top 15 App Categories",
            color=top_cats.values, color_continuous_scale="teal"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        type_counts = df["Type"].value_counts()
        fig = px.pie(
            values=type_counts.values, names=type_counts.index,
            title="Free vs Paid Apps",
            color=type_counts.index,
            color_discrete_map={"Free": "#2ecc71", "Paid": "#e74c3c"}
        )
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        cat_price = df.groupby("Category")["Price"].mean().sort_values(ascending=False).head(15)
        fig = px.bar(
            x=cat_price.values, y=cat_price.index,
            labels={"x": "Avg Price ($)", "y": ""},
            title="Top 15 Categories by Average Price",
            color=cat_price.values, color_continuous_scale="blues"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cat_rating = df.groupby("Category")["Rating"].mean().sort_values(ascending=False)
        fig = px.bar(
            x=cat_rating.values, y=cat_rating.index,
            labels={"x": "Avg Rating", "y": ""},
            title="Average Rating by Category",
            color=cat_rating.values, color_continuous_scale="greens",
            range_color=[4.0, cat_rating.max()]
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df, x="Type", y="Rating",
            title="Rating Distribution: Free vs Paid",
            color="Type",
            color_discrete_map={"Free": "#2ecc71", "Paid": "#e74c3c"}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        size_rating = df.groupby("Size_Category")["Rating"].mean().reset_index()
        fig = px.bar(
            size_rating, x="Size_Category", y="Rating",
            title="Average Rating by Size Category",
            color="Size_Category",
            color_discrete_map={
                "Small (<10MB)": "#3498db",
                "Medium (10-50MB)": "#2ecc71",
                "Large (>50MB)": "#e67e22"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        cr_counts = df["Content Rating"].value_counts()
        fig = px.bar(
            x=cr_counts.values, y=cr_counts.index,
            labels={"x": "Count", "y": ""},
            title="Apps by Content Rating",
            color=cr_counts.values, color_continuous_scale="purples"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            df.sample(min(2000, len(df))),
            x="Size", y="Rating",
            color="Category",
            title="Size vs Rating (sampled 2,000 apps)",
            labels={"Size": "Size (MB)", "Rating": "Rating"},
            opacity=0.6
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(100), use_container_width=True)

else:
    st.title("🤖 App Rating Predictor")
    st.markdown(
        "Enter app details below to predict its rating using a "
        "**Gradient Boosting Regressor** model."
    )

    with st.spinner("Loading model..."):
        result, source = get_or_train_model()
        if source == "trained":
            st.info("Model trained on the fly (saved pickle was incompatible).")
    model = result.get("model")
    encoders = result.get("encoders")
    scaler = result.get("scaler")

    if model is not None:
        col1, col2, col3 = st.columns(3)

        with col1:
            category = st.selectbox("Category", sorted(df["Category"].unique()))
            app_type = st.selectbox("Type", ["Free", "Paid"])
            content_rating = st.selectbox("Content Rating", sorted(df["Content Rating"].unique()))
            genres = st.selectbox("Genres", sorted(df["Genres"].unique()))

        with col2:
            reviews = st.number_input("Reviews", min_value=0, value=1000, step=100)
            size_mb = st.number_input("Size (MB)", min_value=0.0, value=20.0, step=1.0)
            installs = st.number_input("Installs", min_value=0, value=100000, step=10000)

        with col3:
            price = st.number_input("Price ($)", min_value=0.0, value=0.0, step=0.99)
            updated_year = st.selectbox("Last Updated Year", sorted(df["Updated_Year"].unique()))
            updated_month = st.selectbox("Last Updated Month", list(range(1, 13)))

        if st.button("Predict Rating", type="primary", use_container_width=True):
            cat_cols = ["Category", "Type", "Content Rating", "Genres"]
            input_data = {
                "Category": category,
                "Type": app_type,
                "Content Rating": content_rating,
                "Genres": genres,
                "Reviews": reviews,
                "Size": size_mb,
                "Installs": installs,
                "Price": price,
                "Updated_Year": updated_year,
                "Updated_Month": updated_month,
            }
            X_input = pd.DataFrame([input_data])
            for col in cat_cols:
                X_input[col] = encoders[col].transform(X_input[col].astype(str))
            X_input_scaled = scaler.transform(X_input)
            prediction = model.predict(X_input_scaled)[0]
            prediction = np.clip(prediction, 1.0, 5.0)

            st.markdown("---")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(
                    f"<div style='text-align: center; padding: 2rem; "
                    f"background: linear-gradient(135deg, #667eea, #764ba2); "
                    f"border-radius: 20px;'>"
                    f"<h2 style='color: white; margin: 0;'>Predicted Rating</h2>"
                    f"<p style='font-size: 4rem; font-weight: bold; color: white; "
                    f"margin: 0.5rem 0;'>{prediction:.2f}</p>"
                    f"<p style='color: rgba(255,255,255,0.8); margin: 0;'>"
                    f"out of 5.0</p></div>",
                    unsafe_allow_html=True
                )

            feature_names = ["Category", "Type", "Content Rating", "Genres",
                             "Reviews", "Size", "Installs", "Price",
                             "Updated_Year", "Updated_Month"]
            importances = model.feature_importances_
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
            imp_df = imp_df.sort_values("Importance", ascending=True)

            fig = px.bar(
                imp_df, x="Importance", y="Feature",
                orientation="h",
                title="Feature Importance",
                color="Importance", color_continuous_scale="teal"
            )
            st.plotly_chart(fig, use_container_width=True)

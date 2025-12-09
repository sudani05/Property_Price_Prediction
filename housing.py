import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Property Price Prediction", layout="wide")

st.title("🏠 Property Price Prediction - California Housing")

# File upload
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Data_file.Data_file.csv", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("Dataset loaded successfully!")

    # Show dataset
    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # EDA
    st.subheader("📊 Exploratory Data Analysis (EDA)")

    st.markdown("#### 🔍 Null Values")
    st.write(df.isnull().sum())

    st.markdown("#### 📈 Summary Statistics")
    st.write(df.describe())

    st.markdown("#### 📉 Correlation Heatmap")
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

    st.markdown("#### 💰 Median House Value Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(df['median_house_value'], kde=True, ax=ax1)
    st.pyplot(fig1)

    st.markdown("#### 🧾 Income vs House Value")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(data=df, x='median_income', y='median_house_value', ax=ax2)
    st.pyplot(fig2)

    # Data Preprocessing
    st.subheader("🛠️ Data Preprocessing")

    df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)
    df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)

    st.success("Missing values handled and categorical variables encoded.")

    # Simple Linear Regression
    st.subheader("📌 Simple Linear Regression (median_income)")

    X_simple = df[['median_income']]
    y = df['median_house_value']

    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simple, y, test_size=0.2, random_state=42)
    model_simple = LinearRegression()
    model_simple.fit(X_train_s, y_train_s)
    y_pred_s = model_simple.predict(X_test_s)

    r2_s = r2_score(y_test_s, y_pred_s)
    rmse_s = np.sqrt(mean_squared_error(y_test_s, y_pred_s))

    st.markdown(f"**R² Score:** {r2_s:.2f}")
    st.markdown(f"**RMSE:** {rmse_s:.2f}")

    # Multiple Linear Regression
    st.subheader("📌 Multiple Linear Regression")

    features = ['median_income', 'total_rooms', 'housing_median_age',
                'total_bedrooms', 'population', 'households'] + \
               [col for col in df.columns if 'ocean_proximity_' in col]

    X_multi = df[features]
    X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y, test_size=0.2, random_state=42)
    model_multi = LinearRegression()
    model_multi.fit(X_train_m, y_train_m)
    y_pred_m = model_multi.predict(X_test_m)

    r2_m = r2_score(y_test_m, y_pred_m)
    rmse_m = np.sqrt(mean_squared_error(y_test_m, y_pred_m))

    st.markdown(f"**R² Score:** {r2_m:.2f}")
    st.markdown(f"**RMSE:** {rmse_m:.2f}")

    # Model Comparison
    st.subheader("📊 Model Comparison")
    comparison_df = pd.DataFrame({
        "Model": ["Simple Linear Regression", "Multiple Linear Regression"],
        "R2 Score": [r2_s, r2_m],
        "RMSE": [rmse_s, rmse_m]
    })

    st.dataframe(comparison_df)

else:
    st.warning("Please upload a dataset to begin.")

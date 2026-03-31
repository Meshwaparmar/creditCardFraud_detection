import streamlit as st
import numpy as np
import pandas as pd
import joblib


@st.cache_resource
def load_artifacts():
    """Load the trained scaler and model."""
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("model.pkl")
    return scaler, model


def main():
    st.set_page_config(page_title="Credit Card Fraud Detection System", layout="centered")

    st.title("Credit Card Fraud Detection System")
    st.markdown(
        "This app uses a machine learning model trained on the Kaggle credit card fraud dataset "
        "to predict whether a transaction is **fraudulent** or **legitimate**."
    )

    st.sidebar.header("Transaction Input Features")

    st.sidebar.markdown(
        "Enter transaction details below. "
        "PCA feature defaults approximate typical transaction ranges."
    )

    # Core numeric features
    time = st.sidebar.number_input("Time (seconds from first transaction)", min_value=0.0, value=100000.0, step=1000.0)
    amount = st.sidebar.number_input("Amount", min_value=0.0, value=50.0, step=1.0)

    # PCA components (V1-V28) - use conservative ranges around 0
    pca_features = {}
    for i in range(1, 29):
        pca_features[f"V{i}"] = st.sidebar.slider(
            f"V{i}", min_value=-20.0, max_value=20.0, value=0.0, step=0.1
        )

    if st.sidebar.button("Predict Fraud Risk"):
        scaler, model = load_artifacts()

        # Construct input DataFrame with expected columns
        data = {
            "Time": [time],
            "Amount": [amount],
        }
        for i in range(1, 29):
            data[f"V{i}"] = [pca_features[f"V{i}"]]

        input_df = pd.DataFrame(data)

        # Scale features
        input_scaled = scaler.transform(input_df)

        # Predict probability
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_scaled)[:, 1][0]
        else:
            # Fallback for models without predict_proba
            raw = model.decision_function(input_scaled)
            proba = 1 / (1 + np.exp(-raw))[0]

        pred_label = int(proba >= 0.5)

        st.subheader("Prediction Result")

        if pred_label == 1:
            st.error("⚠️ The transaction is predicted to be **FRAUDULENT**.")
        else:
            st.success("✅ The transaction is predicted to be **LEGITIMATE**.")

        st.markdown(f"**Fraud probability:** `{proba:.4f}`")
        st.markdown(f"**Prediction confidence:** `{proba * 100:.2f}%` towards class 1 (fraud).")

        st.info(
            "Note: This is a statistical model and should be used as a decision-support tool, "
            "not a sole arbiter. Always combine with domain expertise and additional checks."
        )


if __name__ == "__main__":
    main()


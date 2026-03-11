import streamlit as st
import numpy as np
import joblib
import pandas as pd

model = joblib.load("fraud_model.pkl")

st.title("Credit Card Fraud Detection")

st.write("Click the button to simulate a transaction")

if st.button("Generate Transaction & Predict"):

    transaction = np.random.rand(1,30)

    df = pd.DataFrame(transaction, columns=[f"Feature {i+1}" for i in range(30)])

    st.subheader("Transaction Data")
    st.dataframe(df)

    prediction = model.predict(transaction)

    if prediction[0] == 1:
        st.error("⚠️ Fraud Transaction Detected")
    else:
        st.success("✅ Normal Transaction")

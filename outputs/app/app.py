import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model
# -----------------------------

model = joblib.load("outputs\\models\\best_model.pkl")
freq_maps = joblib.load("outputs\\models\\frequency_maps.pkl")
features = joblib.load("outputs\\models\\feature_order.pkl")

st.set_page_config(
    page_title="Late Delivery Prediction",
    page_icon="🚚",
    layout="wide"
)

st.title("🚚 Supply Chain Late Delivery Prediction")

st.write("Predict whether an order will be delivered late.")

# -----------------------------
# User Inputs
# -----------------------------

order_type = st.selectbox(
    "Order Type",
    list(freq_maps["Type"].keys())
)

days = st.number_input(
    "Scheduled Shipment Days",
    min_value=1,
    max_value=10,
    value=4
)

category = st.selectbox(
    "Category",
    list(freq_maps["Category Name"].keys())
)

segment = st.selectbox(
    "Customer Segment",
    list(freq_maps["Customer Segment"].keys())
)

department = st.selectbox(
    "Department",
    list(freq_maps["Department Name"].keys())
)

region = st.selectbox(
    "Order Region",
    list(freq_maps["Order Region"].keys())
)

shipping = st.selectbox(
    "Shipping Mode",
    list(freq_maps["Shipping Mode"].keys())
)

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict"):

    data = pd.DataFrame({

        "Days for shipment (scheduled)": [days],

        "Type_freq": [
            freq_maps["Type"].get(order_type, 0)
        ],

        "Category Name_freq": [
            freq_maps["Category Name"].get(category, 0)
        ],

        "Customer Segment_freq": [
            freq_maps["Customer Segment"].get(segment, 0)
        ],

        "Department Name_freq": [
            freq_maps["Department Name"].get(department, 0)
        ],

        "Order Region_freq": [
            freq_maps["Order Region"].get(region, 0)
        ],

        "Shipping Mode_freq": [
            freq_maps["Shipping Mode"].get(shipping, 0)
        ]

    })

    data = data[features]

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)

    confidence = probability.max() * 100

    st.divider()

    if prediction == 1:

        st.error(
            f"⚠️ Late Delivery Expected\n\nConfidence : {confidence:.2f}%"
        )

    else:

        st.success(
            f"✅ On-Time Delivery\n\nConfidence : {confidence:.2f}%"
        )

    st.subheader("Input Summary")

    st.dataframe(data)
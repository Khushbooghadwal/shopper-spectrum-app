import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Shopper Spectrum", layout="wide")

# Load saved models
@st.cache_resource
def load_models():
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('kmeans_model.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    with open('cluster_labels.pkl', 'rb') as f:
        labels_map = pickle.load(f)
    with open('product_similarity_compact.pkl', 'rb') as f:
        similarity_dict = pickle.load(f)
    with open('product_list.pkl', 'rb') as f:
        product_list = pickle.load(f)
    return scaler, kmeans, labels_map, similarity_dict, product_list

scaler, kmeans, labels_map, similarity_dict, product_list = load_models()

# Sidebar navigation
st.sidebar.title("🛒 Shopper Spectrum")
page = st.sidebar.radio("Navigate", ["Home", "Clustering", "Recommendation"])

# ---------------- HOME PAGE ----------------
if page == "Home":
    st.title("Shopper Spectrum: Customer Segmentation & Product Recommendations")
    st.write("""
    This app has two modules:
    - **Clustering**: Enter a customer's Recency, Frequency, and Monetary values to predict their segment.
    - **Recommendation**: Enter a product name to get 5 similar product recommendations.
    """)

# ---------------- CLUSTERING PAGE ----------------
elif page == "Clustering":
    st.title("Customer Segmentation")
    st.write("Enter customer purchase behavior to predict their segment.")

    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=5)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0)

    if st.button("Predict Segment"):
        input_data = np.array([[recency, frequency, monetary]])
        input_scaled = scaler.transform(input_data)
        cluster = kmeans.predict(input_scaled)[0]
        segment = labels_map[cluster]
        st.success(f"This customer belongs to: **{segment}**")

# ---------------- RECOMMENDATION PAGE ----------------
elif page == "Recommendation":
    st.title("Product Recommender")
    st.write("Enter a product name to get 5 similar product recommendations.")

    product_input = st.text_input("Enter Product Name", "")

    if st.button("Get Recommendations"):
        if product_input.strip() == "":
            st.warning("Please enter a product name.")
        else:
            # exact match or partial match
            match = None
            if product_input.upper() in similarity_dict:
                match = product_input.upper()
            else:
                candidates = [p for p in product_list if product_input.upper() in p.upper()]
                if candidates:
                    match = candidates[0]

            if match is None:
                st.error(f"Product '{product_input}' not found in catalog.")
            else:
                st.write(f"Showing recommendations for: **{match}**")
                recommendations = similarity_dict[match][:5]
                st.subheader("Recommended Products:")
                for prod, score in recommendations:
                    st.write(f"- {prod}  (similarity: {score:.2f})")

import streamlit as st
import pandas as pd
import joblib, json

st.set_page_config(page_title="📱 iPhone Sales Clustering", page_icon="📱", layout="centered")
st.title("📱 iPhone Sales Clustering — KMeans")

@st.cache_resource
def load_artifacts(model_path="kmeans_model.joblib", schema_path="kmeans_schema.json"):
    model = joblib.load(model_path)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return model, schema

model, schema = load_artifacts()

vals = {}
for feat in schema.get("features", []):
    name = feat["name"]
    vals[name] = st.number_input(name, value=0.0)

X = pd.DataFrame([vals])

if st.button("Assign Cluster"):
    try:
        cluster = int(model.predict(X)[0])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
    else:
        st.success(f"Assigned Cluster: {cluster}")
        st.dataframe(X, use_container_width=True)

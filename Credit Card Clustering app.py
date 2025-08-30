import streamlit as st
import pandas as pd
import joblib, json

st.set_page_config(page_title="💳 Credit Card Clustering", page_icon="💳", layout="centered")
st.title("💳 Credit Card Clustering — KMeans")

@st.cache_resource
def load_artifacts(model_path="model_kmeans.joblib", schema_path="schema_kmeans.json"):
    model = joblib.load(model_path)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return model, schema

model, schema = load_artifacts()

st.subheader("Enter feature values")
vals = {}
for feat in schema.get("features", []):
    name = feat["name"]
    vals[name] = st.number_input(
        name, min_value=float(feat.get("min", 0.0)),
        max_value=float(feat.get("max", 1.0)),
        value=float(feat.get("default", 0.0))
    )

X = pd.DataFrame([vals])

if st.button("🔮 Predict Cluster"):
    cluster = int(model.predict(X)[0])
    st.success(f"Assigned Cluster: {cluster}")
    st.caption("Inputs used")
    st.dataframe(X, use_container_width=True)

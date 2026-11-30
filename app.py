import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(page_title="Iris Species Classifier", page_icon="🌸", layout="centered")

feature_cols = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
species_names = ["Setosa", "Versicolor", "Virginica"]


# Must be defined before joblib.load() so FunctionTransformer finds it
def build_features(X):
    if isinstance(X, pd.DataFrame):
        df_eng = X.copy()
    else:
        df_eng = pd.DataFrame(X, columns=feature_cols)
    df_eng["petal_area (cm2)"] = df_eng["petal length (cm)"] * df_eng["petal width (cm)"]
    df_eng["petal_aspect_ratio"] = df_eng["petal length (cm)"] / df_eng["petal width (cm)"]
    return df_eng


@st.cache_resource
def load_pipeline():
    return joblib.load("iris_rf_pipeline.joblib")


pipeline = load_pipeline()

# App Header
st.title("🌸 Iris Flower Species Predictor")
st.write("Enter the four physical flower measurements below and click **Predict Species**.")

# Input Form
with st.form("iris_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.number_input(
            "Sepal Length (cm)", min_value=1.0, max_value=10.0, value=5.8, step=0.1
        )
        petal_length = st.number_input(
            "Petal Length (cm)", min_value=0.5, max_value=10.0, value=4.3, step=0.1
        )

    with col2:
        sepal_width = st.number_input(
            "Sepal Width (cm)", min_value=1.0, max_value=10.0, value=3.0, step=0.1
        )
        petal_width = st.number_input(
            "Petal Width (cm)", min_value=0.1, max_value=5.0, value=1.3, step=0.1
        )

    submitted = st.form_submit_button("Predict Species", use_container_width=True)

# Inference & Results Display
if submitted:
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=feature_cols,
    )

    pred_id = pipeline.predict(input_data)[0]
    probs = pipeline.predict_proba(input_data)[0]
    predicted_species = species_names[pred_id]

    st.success(f"### Predicted Species: **Iris {predicted_species}**")

    # Show confidence breakdown across all 3 species
    prob_df = pd.DataFrame(
        {"Species": [f"Iris {s}" for s in species_names], "Probability": probs}
    ).set_index("Species")

    st.subheader("Prediction Confidence")
    st.bar_chart(prob_df)
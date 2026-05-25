import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f0f8ff;
    }

    h1 {
        color: #003366;
        text-align: center;
        font-size: 45px;
    }

    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 20px;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# =========================================
# LOAD MODEL AND SCALER
# =========================================

model = joblib.load("logistic_model.pkl")

scaler = joblib.load("scaler.pkl")

# =========================================
# TITLE
# =========================================

st.title("🚢 Titanic Survival Prediction App")

st.write(
    "Predict whether a passenger survived or not using Logistic Regression"
)

# =========================================
# SIDEBAR INPUTS
# =========================================

st.sidebar.header("Enter Passenger Details")

pclass = st.sidebar.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.sidebar.slider(
    "Age",
    1,
    80,
    25
)

sibsp = st.sidebar.slider(
    "Siblings / Spouse",
    0,
    8,
    0
)

parch = st.sidebar.slider(
    "Parents / Children",
    0,
    6,
    0
)

fare = st.sidebar.slider(
    "Fare",
    0.0,
    600.0,
    50.0
)

embarked = st.sidebar.selectbox(
    "Embarked",
    ["S", "C", "Q"]
)

# =========================================
# ENCODING
# =========================================

# Male = 0
# Female = 1

sex = 0 if sex == "Male" else 1

embarked_mapping = {
    "S": 0,
    "C": 1,
    "Q": 2
}

embarked = embarked_mapping[embarked]

# =========================================
# CREATE INPUT ARRAY
# =========================================

input_data = np.array([
    [
        pclass,
        sex,
        age,
        sibsp,
        parch,
        fare,
        embarked
    ]
])

# =========================================
# FEATURE SCALING
# =========================================

input_data = scaler.transform(input_data)

# =========================================
# PREDICTION BUTTON
# =========================================

if st.button("Predict Survival"):

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    # =====================================
    # DISPLAY RESULT
    # =====================================

    if prediction[0] == 1:

        st.success("✅ Passenger Survived")

    else:

        st.error("❌ Passenger Did Not Survive")

    # =====================================
    # PROBABILITY GRAPH
    # =====================================

    st.subheader("Prediction Probability")

    fig = go.Figure(data=[

        go.Bar(
            x=["Not Survived", "Survived"],
            y=probability[0]
        )

    ])

    fig.update_layout(
        title="Survival Probability",
        xaxis_title="Category",
        yaxis_title="Probability"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =========================================
# VISUALIZATION SECTION
# =========================================

st.subheader("📊 Titanic Dataset Visualizations")

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# =========================================
# PIE CHART
# =========================================

fig1 = px.pie(
    df,
    names="Survived",
    title="Survival Distribution"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# =========================================
# GENDER VS SURVIVAL
# =========================================

fig2 = px.histogram(
    df,
    x="Sex",
    color="Survived",
    barmode="group",
    title="Gender vs Survival"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# =========================================
# AGE DISTRIBUTION
# =========================================

fig3 = px.histogram(
    df,
    x="Age",
    nbins=30,
    title="Age Distribution"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# =========================================
# PASSENGER CLASS GRAPH
# =========================================

fig4 = px.histogram(
    df,
    x="Pclass",
    color="Survived",
    barmode="group",
    title="Passenger Class vs Survival"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# =========================================
# FARE DISTRIBUTION
# =========================================

fig5 = px.box(
    df,
    x="Survived",
    y="Fare",
    title="Fare Distribution"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

# =========================================
# DATASET PREVIEW
# =========================================

st.subheader("Dataset Preview")

st.dataframe(df.head())
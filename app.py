import streamlit as st
import numpy as np
import pickle


# -------------------------
# Load Model
# -------------------------

with open(
    "model.pkl",
    "rb"
) as f:

    saved = pickle.load(f)

model = saved["model"]

scaler = saved["scaler"]


# -------------------------
# Title
# -------------------------

st.title(
    "🚢 Titanic Survival Prediction"
)

st.write(
    "Enter passenger details"
)


# -------------------------
# Inputs
# -------------------------

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

age = st.number_input(
    "Age",
    min_value=0,
    max_value=100,
    value=30
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    max_value=600.0,
    value=50.0
)




# -------------------------
# Predict
# -------------------------

if st.button(
    "Predict"
):

    x = np.array([
        [
            pclass,
            age,
            fare
        ]
    ])

    x = scaler.transform(
        x
    )

    probability = (

        model.predict_proba(
            x
        )[0][1]

    )

    prediction = (

        model.predict(
            x
        )[0]

    )

    st.subheader(
        "Prediction Result"
    )

    st.write(
        "Survival Probability:",
        round(
            float(
                probability
            ),
            4
        )
    )

    if prediction == 1:

        st.success(
            "🚢 Passenger Survived"
        )

    else:

        st.error(
            "❌ Passenger Did Not Survive"
        )
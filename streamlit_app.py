import streamlit as st
import pickle


# Page configuration
st.set_page_config(
    page_title="SMS Spam Classifier",
    
    layout="centered"
)


# Load trained model
with open("model/spam_classifier.pkl", "rb") as file:
    model = pickle.load(file)


# Title
st.title("SMS Spam Classifier")

st.write(
    "Enter an SMS message below to check whether it is **Spam** or **Ham**."
)


# User input
message = st.text_area(
    "SMS Message",
    placeholder="Type or paste your SMS message here...",
    height=150
)


# Prediction button
if st.button("Check Message", use_container_width=True):

    if message.strip() == "":

        st.error("Please enter an SMS message.")

    else:

        with st.spinner("Analyzing message..."):

            # Prediction
            prediction = model.predict([message])[0]

            # Confidence
            probabilities = model.predict_proba([message])[0]

            confidence = max(probabilities) * 100


        # Display result
        if prediction == "spam":

            st.error("SPAM DETECTED")

        else:

            st.success("HAM / SAFE MESSAGE")


        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

import streamlit as st
import joblib

# Load trained model
model = joblib.load("language_model.pkl")
cv = joblib.load("vectorizer.pkl")

st.set_page_config(
    page_title="Language Detector",
    page_icon="🌍"
)

st.title("🌍 Language Detection System")
st.write("Enter text to identify its language.")

user_input = st.text_area(
    "Enter your sentence:",
    placeholder="Hello, how are you?"
)

if st.button("Detect Language"):

    if user_input.strip():

        text_vector = cv.transform([user_input])

        prediction = model.predict(text_vector)

        st.success(
            f"Detected Language: {prediction[0]}"
        )

    else:
        st.warning("Please enter some text.")
